"""CLI: build dense (FAISS) + sparse (BM25) indices from data/corpus."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_es.config import load_config
from rag_es.embed import Embedder
from rag_es.index import build
from rag_es.ingest import chunk, load_corpus


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg = load_config()
    docs = load_corpus(cfg["paths"]["corpus_dir"])
    ck = cfg["chunking"]
    chunks = chunk(
        docs,
        max_tokens=ck["max_tokens"],
        overlap=ck["overlap"],
        contextual=ck.get("contextual", True),
    )
    print(f"Loaded {len(docs)} docs -> {len(chunks)} chunks")

    embedder = Embedder(cfg["embedding_model"], cfg.get("embedding_fallback"))
    build(chunks, embedder, cfg["paths"]["index_dir"])
    print(
        f"Built index ({embedder.backend}, dim={embedder.dim}) -> {cfg['paths']['index_dir']}"
    )


if __name__ == "__main__":
    main()
