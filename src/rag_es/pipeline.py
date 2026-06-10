"""End-to-end search: query -> [expand] -> hybrid(dense+sparse, RRF) -> [rerank].

Modes (for eval comparison):
  - bm25_only                      : sparse only
  - dense_only                     : dense only
  - hybrid_rrf                      : RRF(dense, sparse)
  - hybrid_rrf_rerank              : RRF then cross-encoder rerank
  - hybrid_rrf_rerank_expansion    : query2doc/HyDE expansion, then the above
"""
from __future__ import annotations

from typing import List

from .config import load_config
from .expand import expand_query
from .rerank import rerank as rerank_hits
from .retrieve import Hit, dense_search, rrf_fuse, sparse_search

MODES = (
    "bm25_only",
    "dense_only",
    "hybrid_rrf",
    "hybrid_rrf_rerank",
    "hybrid_rrf_rerank_expansion",
)


def search(query: str, mode: str = "hybrid_rrf_rerank", top_k: int = 10) -> List[Hit]:
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {MODES}")

    cfg = load_config()
    r = cfg["retrieval"]
    dense_k, sparse_k, rrf_k = r["dense_k"], r["sparse_k"], r["rrf_k"]
    candidates = cfg["rerank"]["candidates"]

    effective_query = query
    if mode == "hybrid_rrf_rerank_expansion":
        exp_cfg = cfg.get("expansion", {})
        effective_query = expand_query(
            query,
            method=exp_cfg.get("method", "query2doc"),
            append_original=exp_cfg.get("append_original", True),
        )

    if mode == "bm25_only":
        return sparse_search(query, sparse_k)[:top_k]
    if mode == "dense_only":
        return dense_search(query, dense_k)[:top_k]

    # Hybrid modes: dense uses the (possibly expanded) query; sparse uses the
    # original to keep exact-term precision (expansion text can dilute BM25).
    dense = dense_search(effective_query, dense_k)
    sparse = sparse_search(query, sparse_k)

    if mode == "hybrid_rrf":
        return rrf_fuse([dense, sparse], rrf_k=rrf_k, top_k=top_k)

    # rerank modes
    fused = rrf_fuse([dense, sparse], rrf_k=rrf_k, top_k=candidates)
    return rerank_hits(effective_query, fused, top_k=top_k, model_name=cfg["reranker_model"])
