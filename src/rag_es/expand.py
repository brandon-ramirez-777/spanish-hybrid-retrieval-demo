"""Query expansion via LLM pseudo-document (query2doc / HyDE).

NOT thesaurus/WordNet (an outdated approach). The idea: ask an LLM to write a short
hypothetical answer/document for the query, then append it to the original query
so the dense retriever has more topical surface area to match.

Strictly optional. If no OpenAI-compatible key is configured, or the call fails,
``expand_query`` returns the query UNCHANGED and never blocks an unattended run.
"""
from __future__ import annotations

import logging
import os
from typing import Optional

from .config import llm_available

log = logging.getLogger("rag_es.expand")

_PROMPTS = {
    "query2doc": (
        "Escribe un pasaje breve (2-3 frases) en español que responda a la "
        "siguiente consulta, como si fuera un fragmento de un documento "
        "relevante. Consulta: {q}"
    ),
    "hyde": (
        "Redacta un documento hipotético en español que contenga la respuesta "
        "a esta consulta. Sé conciso. Consulta: {q}"
    ),
}


def _generate(query: str, method: str) -> Optional[str]:
    """Call an OpenAI-compatible chat endpoint; return the pseudo-doc or None."""
    try:
        from openai import OpenAI
    except Exception:  # SDK not installed
        log.warning("openai SDK not available; expansion skipped")
        return None

    base_url = os.environ.get("OPENAI_BASE_URL")
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    try:
        client = OpenAI(base_url=base_url) if base_url else OpenAI()
        prompt = _PROMPTS.get(method, _PROMPTS["query2doc"]).format(q=query)
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=128,
        )
        return resp.choices[0].message.content.strip()
    except Exception as exc:  # noqa: BLE001
        log.warning("Query expansion call failed (%s); using query unchanged", exc)
        return None


def expand_query(query: str, method: str = "query2doc", append_original: bool = True) -> str:
    """Return the (optionally) expanded query, or the original if unavailable."""
    if method == "none" or not llm_available():
        return query
    pseudo = _generate(query, method)
    if not pseudo:
        return query
    return f"{query} {pseudo}" if append_original else pseudo
