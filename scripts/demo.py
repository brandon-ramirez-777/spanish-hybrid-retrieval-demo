"""CLI: python scripts/demo.py "tu consulta" [mode] -> ranked top-k with scores."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_es.pipeline import MODES, search


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    if len(sys.argv) < 2:
        print('Usage: python scripts/demo.py "consulta" [mode]')
        print(f"Modes: {', '.join(MODES)}")
        sys.exit(1)
    query = sys.argv[1]
    mode = sys.argv[2] if len(sys.argv) > 2 else "hybrid_rrf_rerank"

    hits = search(query, mode=mode, top_k=10)
    print(f'\nQuery : {query}\nMode  : {mode}\n')
    if not hits:
        print("(no results)")
        return
    for rank, h in enumerate(hits, start=1):
        snippet = h.text.replace("\n", " ")[:70]
        print(f"{rank:>2}. {h.doc_id:<12} {h.score:+.4f}  {snippet}")


if __name__ == "__main__":
    main()
