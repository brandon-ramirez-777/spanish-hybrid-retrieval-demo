"""Load corpus + chunking.

Contextual chunking prepends a short context string to each chunk before
indexing (modern 'contextual retrieval'). A real implementation would ask an LLM
for that context; when no LLM is configured we fall back to a cheap,
deterministic proxy: prepend the document's Markdown heading (its first
``# ...`` line). For this tiny corpus each document is a single chunk, so the
proxy simply keeps the title attached to the body.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import List, Dict

from .config import llm_available


def load_corpus(corpus_dir: str) -> List[Dict]:
    """Return ``[{doc_id, text}]`` from ``corpus_dir/*.md`` (doc_id = stem)."""
    paths = sorted(Path(corpus_dir).glob("*.md"))
    if not paths:
        raise FileNotFoundError(f"No .md documents found in {corpus_dir}")
    docs = []
    for p in paths:
        docs.append({"doc_id": p.stem, "text": p.read_text(encoding="utf-8").strip()})
    return docs


def _heading(text: str) -> str:
    """First Markdown heading, used as a lightweight context prefix."""
    for line in text.splitlines():
        if line.startswith("#"):
            return line.lstrip("# ").strip()
    return ""


def _split_words(text: str, max_tokens: int, overlap: int) -> List[str]:
    """Fixed-size word windows (whitespace tokens approximate model tokens)."""
    words = text.split()
    if len(words) <= max_tokens:
        return [" ".join(words)] if words else []
    step = max(1, max_tokens - overlap)
    windows = []
    for start in range(0, len(words), step):
        windows.append(" ".join(words[start : start + max_tokens]))
        if start + max_tokens >= len(words):
            break
    return windows


def chunk(
    docs: List[Dict],
    max_tokens: int = 256,
    overlap: int = 32,
    contextual: bool = True,
) -> List[Dict]:
    """Return ``[{chunk_id, doc_id, text}]``.

    ``contextual=True`` prepends the document heading to each chunk (LLM-free
    proxy for contextual retrieval). If an LLM were configured this is where a
    generated per-chunk summary would go.
    """
    use_context = contextual  # LLM path would gate on llm_available(); proxy is always safe
    chunks = []
    for doc in docs:
        ctx = _heading(doc["text"]) if use_context else ""
        windows = _split_words(doc["text"], max_tokens, overlap)
        for i, window in enumerate(windows):
            text = f"{ctx}. {window}" if ctx else window
            chunks.append(
                {"chunk_id": f"{doc['doc_id']}::{i}", "doc_id": doc["doc_id"], "text": text}
            )
    return chunks
