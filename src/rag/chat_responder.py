"""
chat_responder.py
=================
Bridge between the Dash chat callback and the full pipeline:
router → composer.

This is the single entry-point called by ``src/dashboard/callbacks/chat.py``.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

log = logging.getLogger(__name__)


def answer_question(
    question: str,
    ticker: Optional[str] = None,
    allow_pdf_fetch: bool = True,
    use_agent: Optional[bool] = None,
    session_id: str = "default",
) -> Dict[str, Any]:
    """Route the question through the Ollama agent (with deterministic fallback).

    Parameters
    ----------
    question:
        The user's raw query string.
    ticker:
        Optional ticker to scope retrieval and analytics.
    allow_pdf_fetch:
        When ``True``, the pipeline may download live PDFs/SEC filings if stored
        context is sparse.
    use_agent:
        Override ``settings.agent.enabled``. When enabled and local Ollama is
        reachable, runs the tool-calling agent + grounding verifier first and
        falls back to ``route() -> compose()`` if Ollama is unavailable.
    session_id:
        Identifier scoping stateful portfolio what-if memory across turns.

    Returns
    -------
    dict with keys:
        ``answer``    – formatted markdown string
        ``sentiment`` – ``{"label": ..., "confidence": ..., "scores": {...}}``
        ``sources``   – list of ``{"source_url": ..., "content": ...}`` dicts
    """
    if not question or not question.strip():
        return {
            "answer": "Please enter a question.",
            "sentiment": None,
            "sources": [],
        }

    clean_query = question.strip()
    clean_ticker = ticker.strip().upper() if ticker and ticker.strip() else None

    try:
        from config import settings

        agent_enabled = settings.agent.enabled if use_agent is None else bool(use_agent)
        if agent_enabled:
            from src.agents.financial_agent import run_financial_agent

            agent_result = run_financial_agent(
                query=clean_query,
                ticker=clean_ticker,
                allow_pdf_fetch=allow_pdf_fetch,
                session_id=session_id,
            )
            if agent_result is not None:
                return agent_result

        from src.chat.router import route
        from src.chat.composer import compose

        route_result = route(
            query=clean_query,
            ticker=clean_ticker,
            allow_pdf_fetch=allow_pdf_fetch,
        )
        return compose(route_result)

    except Exception as exc:
        log.exception("Pipeline error for query=%r: %s", question, exc)
        return {
            "answer": (
                f"⚠️ An error occurred while processing your query: `{exc}`\n\n"
                "Please try again or contact support."
            ),
            "sentiment": None,
            "sources": [],
        }
