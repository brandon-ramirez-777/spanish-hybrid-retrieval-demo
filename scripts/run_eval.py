"""CLI: run eval over all modes, write results/eval.json + a Markdown report,
and update the results table in README.md (between the marker comments)."""
from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_es.config import llm_available, load_config
from rag_es.eval import evaluate, to_markdown

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
START = "<!-- RESULTS:START -->"
END = "<!-- RESULTS:END -->"


def _modes() -> list:
    modes = ["bm25_only", "dense_only", "hybrid_rrf", "hybrid_rrf_rerank"]
    # Expansion mode only if an LLM key is configured.
    if llm_available():
        modes.append("hybrid_rrf_rerank_expansion")
    return modes


def _update_readme(md_table: str) -> None:
    if not README.exists():
        return
    text = README.read_text(encoding="utf-8")
    block = f"{START}\n{md_table}\n{END}"
    if START in text and END in text:
        pre = text[: text.index(START)]
        post = text[text.index(END) + len(END) :]
        README.write_text(pre + block + post, encoding="utf-8")
    else:
        README.write_text(text.rstrip() + "\n\n## Results\n\n" + block + "\n", encoding="utf-8")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg = load_config()
    modes = _modes()
    print(f"Evaluating modes: {modes}")
    results = evaluate(modes)

    out_path = Path(cfg["paths"]["results"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")

    md = to_markdown(results)
    print("\n" + md + "\n")
    _update_readme(md)
    print(f"Updated {README}")


if __name__ == "__main__":
    main()
