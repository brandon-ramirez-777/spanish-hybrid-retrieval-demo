"""Tests encode WHY (intent), not just WHAT.

Core intent: a synonym query (e.g. 'celular', 'automóvil', 'computadora',
'irrigación') must retrieve the gold doc that uses a *different* word ('móvil',
'coche', 'ordenador', 'riego') under hybrid retrieval — the dense side closes
the vocabulary gap that pure BM25 leaves open. If hybrid retrieval breaks, these
tests MUST fail.

Index is built once per session (module fixture). Requires the embedding model;
on a machine with no model/network the session-scoped fixture will error loudly
rather than silently passing — that is intentional.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag_es import retrieve as retrieve_mod  # noqa: E402
from rag_es.config import load_config  # noqa: E402
from rag_es.embed import Embedder  # noqa: E402
from rag_es.eval import load_golden  # noqa: E402
from rag_es.index import build  # noqa: E402
from rag_es.ingest import chunk, load_corpus  # noqa: E402
from rag_es.pipeline import search  # noqa: E402
from rag_es.retrieve import Hit, rrf_fuse  # noqa: E402

# Synonym queries: query word never appears in the gold doc.
SYNONYM_QIDS = {"q1", "q2", "q4", "q5"}


@pytest.fixture(scope="session")
def built_index():
    """Build the FAISS+BM25 index once over the corpus for the whole session."""
    cfg = load_config()
    docs = load_corpus(cfg["paths"]["corpus_dir"])
    ck = cfg["chunking"]
    chunks = chunk(docs, max_tokens=ck["max_tokens"], overlap=ck["overlap"],
                   contextual=ck.get("contextual", True))
    embedder = Embedder(cfg["embedding_model"], cfg.get("embedding_fallback"))
    build(chunks, embedder, cfg["paths"]["index_dir"])
    retrieve_mod.reset_runtime()
    return cfg


@pytest.fixture(scope="session")
def golden(built_index):
    cfg = built_index
    return load_golden(cfg["paths"]["golden"])


# --- Pure-logic tests (no model needed) ----------------------------------


def test_rrf_fuse_rewards_agreement():
    """A doc ranked highly in both runs beats one ranked high in only one."""
    run_a = [Hit("docX", 9.0, ""), Hit("docY", 1.0, "")]
    run_b = [Hit("docX", 8.0, ""), Hit("docZ", 1.0, "")]
    fused = rrf_fuse([run_a, run_b], rrf_k=60, top_k=3)
    assert fused[0].doc_id == "docX"  # appears top in both -> highest RRF


def test_rrf_dedup_by_doc():
    run = [Hit("docX", 1.0, "a"), Hit("docX", 0.5, "b")]
    fused = rrf_fuse([run], rrf_k=60, top_k=10)
    assert [h.doc_id for h in fused] == ["docX"]


# --- Intent tests (the whole point of the system) ------------------------
#
# Synonym queries use a word the gold doc never contains; a lexical false-friend
# distractor DOES contain that word (e.g. "membrana celular" for the query
# "celular"). So pure BM25 is pulled toward the distractor, and only the dense /
# semantic side recovers the true gold. These tests fail loudly if the dense
# retriever (the synonym-closing component) breaks.


def _rank_of_gold(query: str, gold: set, mode: str) -> int:
    """1-based rank of the first gold doc in `mode`'s ranking; large if absent."""
    seen, ranking = set(), []
    for h in search(query, mode=mode, top_k=20):
        if h.doc_id not in seen:
            seen.add(h.doc_id)
            ranking.append(h.doc_id)
    for i, d in enumerate(ranking, start=1):
        if d in gold:
            return i
    return 10**6


def test_synonym_gold_retrieved_under_hybrid(golden):
    """Hybrid retrieval surfaces the gold doc in the top-3 for every synonym
    query, despite a same-word distractor. Fails if dense retrieval breaks."""
    by_id = {r["qid"]: r for r in golden}
    for qid in SYNONYM_QIDS:
        row = by_id[qid]
        rank = _rank_of_gold(row["query"], set(row["gold"]), "hybrid_rrf")
        assert rank <= 3, (
            f"{qid} ({row['query']!r}): gold {row['gold']} only at rank {rank} "
            f"under hybrid_rrf (expected top-3)"
        )


def test_hybrid_outranks_bm25_on_synonyms(golden):
    """The core claim: on synonym queries hybrid ranks the gold doc at least as
    high as BM25, and STRICTLY higher on at least one — the dense side closing a
    vocabulary gap BM25 cannot. If this stops holding, the system's reason for
    existing is gone, and this test must fail."""
    by_id = {r["qid"]: r for r in golden}
    strictly_better = 0
    for qid in SYNONYM_QIDS:
        row = by_id[qid]
        gold = set(row["gold"])
        bm25_rank = _rank_of_gold(row["query"], gold, "bm25_only")
        hybrid_rank = _rank_of_gold(row["query"], gold, "hybrid_rrf")
        assert hybrid_rank <= bm25_rank, (
            f"{qid}: hybrid rank {hybrid_rank} worse than bm25 {bm25_rank}"
        )
        if hybrid_rank < bm25_rank:
            strictly_better += 1
    assert strictly_better >= 1, "hybrid never strictly out-ranked bm25 on synonyms"


def test_full_pipeline_ranks_synonym_gold_first(golden):
    """End-to-end (hybrid + cross-encoder rerank): gold doc at rank 1 for every
    synonym query. This is the headline behavior the demo relies on."""
    by_id = {r["qid"]: r for r in golden}
    for qid in SYNONYM_QIDS:
        row = by_id[qid]
        hits = search(row["query"], mode="hybrid_rrf_rerank", top_k=10)
        top = hits[0].doc_id if hits else None
        assert top in row["gold"], (
            f"{qid} ({row['query']!r}): reranked top hit {top!r} not in gold "
            f"{row['gold']}"
        )
