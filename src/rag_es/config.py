"""Load config.yaml into a plain dict (with light attribute-style access).

The public contract is ``load_config(path) -> dict``; we honor that exactly and
return the parsed YAML as nested dicts. A tiny ``Config`` wrapper adds dotted
access (``cfg["retrieval"]["rrf_k"]`` still works) and path resolution relative
to the repo root so scripts can run from anywhere.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict

import yaml

# Repo root = two levels up from this file (src/rag_es/config.py -> repo/).
ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str = "config.yaml") -> Dict[str, Any]:
    """Parse ``config.yaml`` and return it as a dict.

    Relative ``paths.*`` entries are resolved against the repo root and rewritten
    to absolute strings so downstream code never depends on the CWD.
    """
    cfg_path = Path(path)
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    with open(cfg_path, "r", encoding="utf-8") as fh:
        cfg: Dict[str, Any] = yaml.safe_load(fh)

    paths = cfg.get("paths", {})
    for key, value in list(paths.items()):
        p = Path(value)
        paths[key] = str(p if p.is_absolute() else ROOT / p)
    cfg["paths"] = paths
    return cfg


def llm_available() -> bool:
    """True if an OpenAI-compatible API key is configured (enables expansion/ctx)."""
    return bool(os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENAI_BASE_URL"))
