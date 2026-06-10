# Synonym-Robust Spanish Hybrid Retrieval

*BGE-M3 dense + BM25 → cross-encoder rerank. A small, runnable demo of Spanish retrieval that stays accurate when users paraphrase or use synonyms.*

Keyword search breaks on the **vocabulary-mismatch** problem: a user types
"automóvil" but the document only ever says "coche"; "computadora" vs "ordenador";
"fallo del riñón" vs "insuficiencia renal". This repo shows a compact pipeline that
handles it — a hybrid first stage (dense **BGE-M3** + lexical **BM25**, fused with
RRF) feeding a **cross-encoder reranker** (bge-reranker-v2-m3). Optional LLM query
expansion is wired in but off by default. Runs on CPU; uses GPU/MPS if present.

> Scope: this is a **portfolio demo** on a 9-document toy corpus, not a benchmark.
> The point is the architecture and that it runs end-to-end: index builds, demo
> returns ranked results, `pytest` is green.

---

## Why it works (the synonym story)

| Problem | What handles it |
|---|---|
| User types a **synonym/paraphrase** the document never uses | **Dense retriever (BGE-M3)** — semantic match |
| User needs an **exact / rare term, code, acronym, name** | **Lexical retriever (BM25 + BGE-M3 sparse)** — term match |
| Both at once, no tuning | **Reciprocal Rank Fusion (RRF)** of the two ranked lists |
| The last bit of precision | **Cross-encoder reranker** (bge-reranker-v2-m3) over the top candidates |
| The query itself is too short/ambiguous | **Optional LLM pseudo-document expansion** (query2doc / HyDE), appended to the query |

Pure dense retrieval silently fails on exact/rare terms; pure BM25 is blind to synonyms. The hybrid is the point.

## Architecture

```
query
  │
  ├─(optional) LLM pseudo-document expansion  (query2doc / HyDE)
  ▼
  ├──────────────┬───────────────┐
  ▼              ▼
dense (BGE-M3)   sparse (BM25 / BGE-M3 lexical)
  │              │
  └──── RRF fusion ────► top-50 candidates
                          │
                   cross-encoder rerank (bge-reranker-v2-m3)
                          │
                          ▼
                     top-k results
```

## Stack

Python · [BGE-M3](https://huggingface.co/BAAI/bge-m3) (dense + sparse in one model, MIT) · `rank-bm25` · `faiss-cpu` · [bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) · `sentence-transformers` / `FlagEmbedding`. Runs on CPU; uses GPU/MPS if available.

## Quickstart

```bash
pip install -r requirements.txt
python scripts/build_index.py            # build dense + sparse indices over data/corpus
python scripts/demo.py "duración de la batería del celular"
pytest -q                                # RRF logic + synonym intent tests
```

`demo.py` takes a query and an optional mode (`bm25_only`, `dense_only`,
`hybrid_rrf`, `hybrid_rrf_rerank`, `hybrid_rrf_rerank_expansion`); default is
`hybrid_rrf_rerank`.

## The toy golden set (illustration, not a benchmark)

`data/eval/golden_queries.jsonl` is hand-built to expose vocabulary mismatch.
Each synonym query uses a word the gold document never contains, **and** the
corpus includes a lexical *false-friend* distractor that does (e.g. for the
query "celular" → gold `doc_movil` says only "móvil", while distractor
`doc_dist_celular` is about "membrana **celular**" in biology). Pure BM25 is
lured to the distractor; the dense retriever recovers the true gold. This is
encoded as a failing-capable test in `tests/test_pipeline.py`.

Run `python scripts/run_eval.py` to regenerate the table below over the golden set:

<!-- RESULTS:START -->
### Dataset: `golden`

| Mode | nDCG@10 | Recall@10 | MRR |
| ---- | ------- | --------- | --- |
| bm25_only | 0.6016 | 1.0000 | 0.4750 |
| dense_only | 1.0000 | 1.0000 | 1.0000 |
| hybrid_rrf | 0.6786 | 1.0000 | 0.5667 |
| hybrid_rrf_rerank | 1.0000 | 1.0000 | 1.0000 |

_Toy golden set — illustration + unit test, not a benchmark claim._
<!-- RESULTS:END -->

**Reading it:** BM25 alone scores **MRR 0.48** — the same-word distractors out-rank
the synonym-only gold docs. Adding the dense retriever (`hybrid_rrf`) lifts MRR, and
the full pipeline with the cross-encoder (`hybrid_rrf_rerank`) puts every synonym
query's gold doc at rank 1. `dense_only` also hits 1.00 here because the corpus is tiny
and purely semantic. This is an illustration + unit test of the synonym behavior — not
a benchmark claim.

## Design notes

Architecture choices follow current best practice: hybrid retrieval + cross-encoder
rerank is the documented production default; thesaurus/WordNet synonym expansion and
single-vector-only dense retrieval are outdated. Query expansion uses an LLM
pseudo-document (query2doc / HyDE), not a synonym dictionary.

## License
MIT — Brandon Ramírez
