"""Embedding wrapper.

Primary: BGE-M3 via FlagEmbedding — one model yields a dense vector and a sparse
(lexical) term->weight map. Fallback: multilingual-e5-large via
sentence-transformers (dense only); the sparse side is then served by BM25 in
the index layer, which is why losing BGE-M3's lexical weights is not fatal.

Device is auto-detected: MPS (Apple Metal) if available, else CPU. No CUDA
assumption. Every fallback is logged loudly (never silent).
"""
from __future__ import annotations

import logging
from typing import List, Dict

import numpy as np

log = logging.getLogger("rag_es.embed")


def _device() -> str:
    try:
        import torch

        if torch.backends.mps.is_available():
            return "mps"
    except Exception:  # pragma: no cover - torch always present in practice
        pass
    return "cpu"


class Embedder:
    """Encodes text to dense (always) and sparse (BGE-M3 only) representations."""

    def __init__(self, model_name: str, fallback: str | None = None) -> None:
        self.model_name = model_name
        self.device = _device()
        self.backend = None  # "bge-m3" | "sentence-transformers"
        self.has_sparse = False
        self._dim = None
        self._load(model_name, fallback)

    def _load(self, model_name: str, fallback: str | None) -> None:
        # --- Primary: BGE-M3 (dense + sparse) -------------------------------
        try:
            from FlagEmbedding import BGEM3FlagModel

            try:
                self._model = BGEM3FlagModel(model_name, use_fp16=False, devices=self.device)
            except TypeError:
                # Older FlagEmbedding uses `device=` instead of `devices=`.
                self._model = BGEM3FlagModel(model_name, use_fp16=False, device=self.device)
            self.backend = "bge-m3"
            self.has_sparse = True
            log.info("Loaded BGE-M3 (%s) on %s", model_name, self.device)
            return
        except Exception as exc:  # noqa: BLE001
            log.warning("BGE-M3 load failed (%s); falling back to %s", exc, fallback)

        # --- Fallback: multilingual-e5-large (dense only) ------------------
        from sentence_transformers import SentenceTransformer

        name = fallback or "intfloat/multilingual-e5-large"
        self._model = SentenceTransformer(name, device=self.device)
        self.backend = "sentence-transformers"
        self.model_name = name
        self.has_sparse = False
        log.warning("Using dense-only fallback embedder: %s on %s", name, self.device)

    def encode_dense(self, texts: List[str]) -> np.ndarray:
        """Return L2-normalized dense vectors as a float32 (n, dim) array."""
        if self.backend == "bge-m3":
            out = self._model.encode(texts, return_dense=True, return_sparse=False)
            vecs = np.asarray(out["dense_vecs"], dtype=np.float32)
        else:
            # e5 expects "query:"/"passage:" prefixes; "passage:" is a safe default
            # for indexing and works acceptably for queries at this scale.
            prefixed = [f"passage: {t}" for t in texts]
            vecs = np.asarray(
                self._model.encode(prefixed, normalize_embeddings=True), dtype=np.float32
            )
        # Ensure normalized (BGE-M3 already returns normalized vectors).
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        vecs = vecs / norms
        self._dim = vecs.shape[1]
        return vecs

    def encode_sparse(self, texts: List[str]) -> List[Dict[str, float]]:
        """Return BGE-M3 lexical weights (term->weight); empty if unavailable."""
        if self.backend != "bge-m3":
            return [{} for _ in texts]
        out = self._model.encode(texts, return_dense=False, return_sparse=True)
        weights = out["lexical_weights"]
        return [{str(k): float(v) for k, v in w.items()} for w in weights]

    @property
    def dim(self) -> int:
        if self._dim is None:
            self.encode_dense(["dimension check"])
        return int(self._dim)
