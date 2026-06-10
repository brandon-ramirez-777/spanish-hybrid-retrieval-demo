"""Build/load indices: FAISS (dense, inner-product on normalized vectors =
cosine) + BM25 (rank_bm25) over the Spanish corpus.

On-disk layout (``index_dir``):
  - ``dense.faiss``  : FAISS IndexFlatIP over chunk dense vectors
  - ``store.json``   : chunks (chunk_id, doc_id, text) + BM25 token lists + meta

BM25 is rebuilt from stored token lists on load (rank_bm25 objects do not pickle
portably; rebuilding is instant at this scale).
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import List, Dict, Tuple

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize_es(text: str) -> List[str]:
    """Lowercase, strip accents, split on alphanumerics. Shared by build+query."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    stripped = "".join(c for c in decomposed if not unicodedata.combining(c))
    return _TOKEN_RE.findall(stripped)


def build(chunks: List[Dict], embedder, index_dir: str) -> None:
    """Embed chunks, build FAISS + BM25, and persist to ``index_dir``."""
    import faiss

    if not chunks:
        raise ValueError("Cannot build an index from zero chunks")

    texts = [c["text"] for c in chunks]
    vecs = embedder.encode_dense(texts)  # (n, dim), normalized float32
    dim = vecs.shape[1]

    faiss_index = faiss.IndexFlatIP(dim)
    faiss_index.add(vecs)

    tokens = [tokenize_es(t) for t in texts]
    store = {
        "chunks": chunks,
        "tokens": tokens,
        "meta": {"dim": dim, "backend": embedder.backend, "model": embedder.model_name},
    }

    out = Path(index_dir)
    out.mkdir(parents=True, exist_ok=True)
    faiss.write_index(faiss_index, str(out / "dense.faiss"))
    (out / "store.json").write_text(
        json.dumps(store, ensure_ascii=False), encoding="utf-8"
    )


def load(index_dir: str) -> Tuple[object, object, List[Dict]]:
    """Return ``(faiss_index, bm25, chunk_store)`` from ``index_dir``."""
    import faiss
    from rank_bm25 import BM25Okapi

    out = Path(index_dir)
    faiss_index = faiss.read_index(str(out / "dense.faiss"))
    store = json.loads((out / "store.json").read_text(encoding="utf-8"))
    bm25 = BM25Okapi(store["tokens"])
    return faiss_index, bm25, store["chunks"]
