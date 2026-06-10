"""Hybrid retrieval: dense (BGE-M3 / e5) + sparse (BM25), fused with RRF.

Dense covers synonym / vocabulary-mismatch ("celular" -> doc that says "móvil");
sparse covers exact/rare-term fidelity. RRF needs no score normalization.

The public free functions take only ``(query, k)``, so the loaded index + embedder
live in a lazily-initialized module singleton (:func:`_runtime`).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict, Optional

import numpy as np

from . import index as index_mod
from .config import load_config
from .embed import Embedder


@dataclass
class Hit:
    doc_id: str
    score: float
    text: str


_RUNTIME: Optional[Dict] = None


def _runtime() -> Dict:
    """Load config, embedder, and index once; cache in a module singleton."""
    global _RUNTIME
    if _RUNTIME is None:
        cfg = load_config()
        embedder = Embedder(cfg["embedding_model"], cfg.get("embedding_fallback"))
        faiss_index, bm25, chunks = index_mod.load(cfg["paths"]["index_dir"])
        _RUNTIME = {
            "cfg": cfg,
            "embedder": embedder,
            "faiss": faiss_index,
            "bm25": bm25,
            "chunks": chunks,
        }
    return _RUNTIME


def reset_runtime() -> None:
    """Drop the cached runtime (call after rebuilding the index in-process)."""
    global _RUNTIME
    _RUNTIME = None


def dense_search(query: str, k: int = 50) -> List[Hit]:
    rt = _runtime()
    qv = rt["embedder"].encode_dense([query])  # (1, dim), normalized
    k = min(k, len(rt["chunks"]))
    scores, idxs = rt["faiss"].search(qv, k)
    hits = []
    for score, i in zip(scores[0], idxs[0]):
        if i < 0:
            continue
        c = rt["chunks"][int(i)]
        hits.append(Hit(doc_id=c["doc_id"], score=float(score), text=c["text"]))
    return hits


def sparse_search(query: str, k: int = 50) -> List[Hit]:
    rt = _runtime()
    tokens = index_mod.tokenize_es(query)
    scores = rt["bm25"].get_scores(tokens)
    k = min(k, len(rt["chunks"]))
    order = np.argsort(-scores, kind="stable")[:k]
    hits = []
    for i in order:
        c = rt["chunks"][int(i)]
        hits.append(Hit(doc_id=c["doc_id"], score=float(scores[int(i)]), text=c["text"]))
    return hits


def _collapse_to_docs(hits: List[Hit]) -> List[Hit]:
    """Keep the best-ranked hit per doc_id, preserving input order."""
    seen, out = set(), []
    for h in hits:
        if h.doc_id not in seen:
            seen.add(h.doc_id)
            out.append(h)
    return out


def rrf_fuse(runs: List[List[Hit]], rrf_k: int = 60, top_k: int = 10) -> List[Hit]:
    """RRF: score(d) = sum over runs of 1/(rrf_k + rank_d). Dedup by doc_id.

    Each run is first collapsed to one entry per doc (its best rank), then ranks
    are 1-based within that collapsed run.
    """
    fused: Dict[str, float] = {}
    rep: Dict[str, Hit] = {}
    for run in runs:
        for rank, hit in enumerate(_collapse_to_docs(run), start=1):
            fused[hit.doc_id] = fused.get(hit.doc_id, 0.0) + 1.0 / (rrf_k + rank)
            rep.setdefault(hit.doc_id, hit)
    ordered = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))
    return [Hit(doc_id=d, score=s, text=rep[d].text) for d, s in ordered[:top_k]]
