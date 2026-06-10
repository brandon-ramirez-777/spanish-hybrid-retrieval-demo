"""Evaluate retrieval modes on the toy golden synonym set.

Metrics: nDCG@10, Recall@10, MRR. Writes results/eval.json + a Markdown table.
The golden set is an illustration / unit test: it should show hybrid retrieving
gold docs that bm25_only under-ranks because of a same-word distractor.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List

from .config import load_config
from .pipeline import search

K = 10


def load_golden(path: str) -> List[Dict]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _ranked_doc_ids(query: str, mode: str, top_k: int) -> List[str]:
    seen, out = set(), []
    for h in search(query, mode=mode, top_k=top_k):
        if h.doc_id not in seen:
            seen.add(h.doc_id)
            out.append(h.doc_id)
    return out


def ndcg_at_k(ranking: List[str], gold: set, k: int) -> float:
    dcg = 0.0
    for i, d in enumerate(ranking[:k]):
        if d in gold:
            dcg += 1.0 / math.log2(i + 2)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(gold), k)))
    return dcg / ideal if ideal else 0.0


def recall_at_k(ranking: List[str], gold: set, k: int) -> float:
    if not gold:
        return 0.0
    return len(set(ranking[:k]) & gold) / len(gold)


def mrr(ranking: List[str], gold: set) -> float:
    for i, d in enumerate(ranking, start=1):
        if d in gold:
            return 1.0 / i
    return 0.0


def _eval_dataset(rows: List[Dict], modes: List[str]) -> Dict:
    """Return {mode: {metrics, per_query:{qid: rank-of-first-gold or null}}}."""
    out: Dict[str, Dict] = {}
    for mode in modes:
        ndcgs, recalls, rrs, per_query = [], [], [], {}
        for row in rows:
            gold = set(row["gold"])
            ranking = _ranked_doc_ids(row["query"], mode, top_k=K)
            ndcgs.append(ndcg_at_k(ranking, gold, K))
            recalls.append(recall_at_k(ranking, gold, K))
            rrs.append(mrr(ranking, gold))
            rank = next((i for i, d in enumerate(ranking, 1) if d in gold), None)
            per_query[row["qid"]] = rank
        n = len(rows) or 1
        out[mode] = {
            "nDCG@10": round(sum(ndcgs) / n, 4),
            "Recall@10": round(sum(recalls) / n, 4),
            "MRR": round(sum(rrs) / n, 4),
            "per_query_rank": per_query,
        }
    return out


def evaluate(modes: List[str]) -> Dict:
    cfg = load_config()
    golden = load_golden(cfg["paths"]["golden"])
    return {
        "k": K,
        "datasets": {"golden": _eval_dataset(golden, modes)},
        "notes": ["Toy golden set — illustration + unit test, not a benchmark claim."],
    }


def to_markdown(results: Dict) -> str:
    lines = []
    for ds_name, ds in results["datasets"].items():
        lines.append(f"### Dataset: `{ds_name}`\n")
        lines.append("| Mode | nDCG@10 | Recall@10 | MRR |")
        lines.append("| ---- | ------- | --------- | --- |")
        for mode, m in ds.items():
            lines.append(
                f"| {mode} | {m['nDCG@10']:.4f} | {m['Recall@10']:.4f} | {m['MRR']:.4f} |"
            )
        lines.append("")
    if results.get("notes"):
        lines.append("_" + " ".join(results["notes"]) + "_")
    return "\n".join(lines)
