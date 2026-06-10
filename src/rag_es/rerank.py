"""Cross-encoder reranking with BAAI/bge-reranker-v2-m3 over top-N candidates.

The reranker scores (query, passage) pairs jointly, which is more precise than
the bi-encoder dense score. If the model fails to load it is disabled loudly and
the input order is returned unchanged (recorded as a fallback), so an unattended
run never crashes on a missing reranker.
"""
from __future__ import annotations

import logging
from typing import List, Optional

from .retrieve import Hit

log = logging.getLogger("rag_es.rerank")

_MODEL = None  # (tokenizer, model, device) tuple once loaded
_DISABLED = False


def _device() -> str:
    try:
        import torch

        if torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def _get_model(model_name: str = "BAAI/bge-reranker-v2-m3"):
    """Load the cross-encoder via transformers directly (fast tokenizer).

    We avoid ``FlagEmbedding.FlagReranker`` here: with current transformers it
    loads the *slow* XLMRobertaTokenizer, which lacks ``prepare_for_model`` and
    crashes at scoring time. Loading the seq-classification model + fast
    tokenizer ourselves is robust and gives the same relevance logits.
    """
    global _MODEL, _DISABLED
    if _MODEL is not None or _DISABLED:
        return _MODEL
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        device = _device()
        tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        model.to(device).eval()
        _MODEL = (tok, model, device)
        log.info("Loaded reranker %s on %s", model_name, device)
    except Exception as exc:  # noqa: BLE001
        log.warning("Reranker load failed (%s); rerank disabled (pass-through)", exc)
        _DISABLED = True
        _MODEL = None
    return _MODEL


def _score(tok, model, device, pairs: List[List[str]]) -> List[float]:
    import torch

    with torch.no_grad():
        enc = tok(
            [p[0] for p in pairs],
            [p[1] for p in pairs],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(device)
        logits = model(**enc).logits.view(-1).float()
        # Sigmoid -> [0,1] relevance, matching bge-reranker's normalized score.
        return torch.sigmoid(logits).cpu().tolist()


def rerank(
    query: str, hits: List[Hit], top_k: int = 10, model_name: str = "BAAI/bge-reranker-v2-m3"
) -> List[Hit]:
    """Re-score ``hits`` with the cross-encoder and return the top_k.

    Falls back to the input order (truncated to top_k) if the model is
    unavailable.
    """
    if not hits:
        return []
    loaded = _get_model(model_name)
    if loaded is None:
        return hits[:top_k]
    tok, model, device = loaded
    scores = _score(tok, model, device, [[query, h.text] for h in hits])
    rescored = [Hit(doc_id=h.doc_id, score=float(s), text=h.text) for h, s in zip(hits, scores)]
    rescored.sort(key=lambda h: (-h.score, h.doc_id))
    return rescored[:top_k]
