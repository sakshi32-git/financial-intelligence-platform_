"""
financial_agent.py
==================
Local Ollama tool-calling Financial Agent with a multi-step reasoning loop
and Grounding Verifier post-check.

Falls back cleanly (returning ``None``) whenever Ollama is offline, no model
is pulled, or tool calling fails so ``src/rag/chat_responder.py`` can degrade
gracefully to the deterministic ``route() -> compose()`` pipeline.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

import httpx

from config import settings
from src.agents.tools import TOOL_SCHEMAS, execute_tool, extract_tickers
from src.agents.verifier import verify_and_finalize

log = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are a grounded Financial Intelligence Assistant operating on live platform tools.

Rules:
1. ALWAYS use the provided tools before answering any question about prices, returns, volatility, news, SEC filings, forecasts, or portfolio allocation.
2. Never invent prices, percentages, dates, forecast bands, or filing quotes. Only report numbers returned by your tools.
3. If the user's question assumes a direction (e.g., "why is X rising?") that contradicts actual market data or news sentiment, explicitly point out the contradiction first.
4. Keep your answer direct and reason-focused: lead with the explanation and supporting drivers rather than dumping raw probability tables or bulleted metric lists.
5. Do not print raw sentiment score breakdowns (no "BULLISH 0.72 / BEARISH 0.10" labels); use sentiment internally to calibrate tone and highlight conflicts.
6. If a tool returns an error or empty documents, state the gap transparently.
7. Do not fabricate URLs or source lists — verified sources are appended separately."""


def _resolve_ollama_model(
    base_url: str,
    preferred_model: str,
    probe_timeout: float,
) -> Tuple[bool, Optional[str]]:
    """Check if local Ollama is reachable and resolve an available model name."""
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        with httpx.Client(timeout=probe_timeout) as client:
            resp = client.get(url)
            resp.raise_for_status()
            data = resp.json()
    except Exception as exc:
        log.debug("Ollama probe failed at %s: %s", url, exc)
        return False, None

    models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
    if not models:
        log.warning("Ollama is running at %s but no models are installed.", base_url)
        return False, None

    if preferred_model in models:
        return True, preferred_model

    pref_base = preferred_model.split(":", 1)[0]
    for name in models:
        if name.split(":", 1)[0] == pref_base:
            return True, name

    log.info("Preferred Ollama model %r not found; using %r.", preferred_model, models[0])
    return True, models[0]


def is_ollama_available() -> bool:
    """Return True when Ollama is enabled, reachable, and has at least one model."""
    if not settings.agent.enabled:
        return False
    ok, _ = _resolve_ollama_model(
        settings.agent.ollama_base_url,
        settings.agent.ollama_model,
        settings.agent.probe_timeout_seconds,
    )
    return ok


def _parse_tool_arguments(raw_args: Any) -> Dict[str, Any]:
    """Parse Ollama tool call arguments whether provided as dict or JSON string."""
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str) and raw_args.strip():
        try:
            parsed = json.loads(raw_args)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def _chat_completion(
    base_url: str,
    model: str,
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]],
    timeout: float,
) -> Dict[str, Any]:
    """Send a single synchronous chat turn to Ollama ``/api/chat``."""
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0.1},
    }
    if tools:
        payload["tools"] = tools

    url = f"{base_url.rstrip('/')}/api/chat"
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(url, json=payload)
        resp.raise_for_status()
        return resp.json()


def _sanitize_for_llm(result: Any) -> Any:
    """Replace raw sentiment probability dicts with a plain tone label."""
    if isinstance(result, dict) and isinstance(result.get("sentiment"), dict):
        sanitized = dict(result)
        sanitized["evidence_tone"] = sanitized["sentiment"].get("label", "neutral")
        sanitized.pop("sentiment", None)
        return sanitized
    return result


_SESSION_TOOLS = {
    "analyze_portfolio",
    "run_stress_test_explorer",
    "run_goal_seeking_optimizer",
    "rebalance_what_if",
}


def _run_and_record(
    tool_name: str,
    args: Dict[str, Any],
    allow_pdf_fetch: bool,
    tool_trace: List[Dict[str, Any]],
    session_id: str = "default",
) -> Any:
    """Execute ``tool_name``, record into ``tool_trace``, and return LLM-safe payload."""
    clean_args = dict(args)
    if tool_name == "search_filings_and_docs" and not allow_pdf_fetch:
        clean_args["fetch_if_missing"] = False
    if tool_name in _SESSION_TOOLS and "session_id" not in clean_args:
        clean_args["session_id"] = session_id

    result = execute_tool(tool_name, clean_args)
    tool_trace.append({"tool": tool_name, "args": clean_args, "result": result})
    return _sanitize_for_llm(result)


_FORECAST_WORDS = ("forecast", "predict", "outlook", "target", "30-day", "30d", "next month")
_PORTFOLIO_WORDS = ("portfolio", "weight", "optimize", "sharpe", "allocation", "risk parity", "monte carlo", "simulate")
_STRESS_WORDS = ("shock", "stress", "sell-off", "selloff", "crash", "volatility spike", "rates shock", "macro shock", "worst-case", "worst case")
_WHAT_IF_WORDS = ("trim", "reduce", "cut", "increase", "boost", "switch to", "rebalance", "re-run", "rerun", "monthly", "quarterly")
_GOAL_WORDS = ("target", "goal", "max vol", "max drawdown", "volatility under", "volatility below", "drawdown under", "drawdown below", "at least")
_WATCHLIST_WORDS = ("watchlist", "monitor", "alert", "breach", "threshold")
_DOC_REASON_WORDS = (
    "why", "reason", "fall", "falling", "drop", "dropping", "rise", "rising",
    "surge", "move", "moving", "filing", "10-k", "10-q", "8-k", "document",
    "report", "earnings", "risk", "driver", "catalyst",
)


def _extract_inline_weights(query: str, tickers: List[str]) -> Optional[Dict[str, float]]:
    """Extract explicit percentage weights like '50% NVDA, 30% GLD' if present."""
    if not tickers:
        return None
    weights: Dict[str, float] = {}
    for sym in tickers:
        m1 = re.search(rf"(\d+(?:\.\d+)?)\s*%\s*{sym}\b", query, re.IGNORECASE)
        m2 = re.search(rf"\b{sym}\s*(?:at|to|:)?\s*(\d+(?:\.\d+)?)\s*%", query, re.IGNORECASE)
        match = m1 or m2
        if match:
            weights[sym] = float(match.group(1)) / 100.0
    return weights or None


def _parse_goal_targets(query: str) -> Dict[str, Optional[float]]:
    """Extract numeric volatility, drawdown, and Sharpe goal constraints from ``query``."""
    vol_m = re.search(r"(?:vol(?:atility)?\s*(?:under|below|<=|<|max(?:imum)?\s*of)?\s*)(\d+(?:\.\d+)?)\s*%", query, re.IGNORECASE)
    dd_m = re.search(r"(?:drawdown\s*(?:under|below|<=|<|within|max(?:imum)?\s*of)?\s*)(-?\d+(?:\.\d+)?)\s*%", query, re.IGNORECASE)
    sharpe_m = re.search(r"(?:sharpe\s*(?:above|over|>=|>|at least)?\s*)(\d+(?:\.\d+)?)", query, re.IGNORECASE)
    return {
        "target_max_vol_pct": float(vol_m.group(1)) if vol_m else None,
        "target_max_drawdown_pct": float(dd_m.group(1)) if dd_m else None,
        "target_min_sharpe": float(sharpe_m.group(1)) if sharpe_m else None,
    }


def _ensure_required_tools(
    query: str,
    detected_tickers: List[str],
    allow_pdf_fetch: bool,
    tool_trace: List[Dict[str, Any]],
    session_id: str = "default",
) -> List[Dict[str, Any]]:
    """Run essential tools if a small local model skipped them."""
    from src.agents.session_state import get_session_state

    q_lower = query.lower()
    active_state = get_session_state(session_id)
    has_session = bool(active_state and active_state.tickers)
    called = {entry.get("tool") for entry in tool_trace}
    added_evidence: List[Dict[str, Any]] = []

    def _invoke(name: str, args: Dict[str, Any]) -> None:
        payload = _run_and_record(name, args, allow_pdf_fetch, tool_trace, session_id=session_id)
        added_evidence.append({"tool": name, "output": payload})

    if not tool_trace:
        if any(w in q_lower for w in _WATCHLIST_WORDS):
            _invoke("check_watchlist_alerts", {"run_check_now": True})
            return added_evidence

        if has_session and any(w in q_lower for w in _WHAT_IF_WORDS):
            _invoke("rebalance_what_if", {"instruction": query, "session_id": session_id})
            return added_evidence

        if (detected_tickers or has_session) and any(w in q_lower for w in _STRESS_WORDS):
            args: Dict[str, Any] = {"prompt": query, "session_id": session_id}
            if detected_tickers:
                args["tickers"] = detected_tickers
                inline_w = _extract_inline_weights(query, detected_tickers)
                if inline_w:
                    args["weights"] = inline_w
            _invoke("run_stress_test_explorer", args)
            return added_evidence

        targets = _parse_goal_targets(query)
        has_goal_target = any(v is not None for v in targets.values())
        if (len(detected_tickers) >= 2 or has_session) and (has_goal_target or any(w in q_lower for w in _GOAL_WORDS)):
            goal_args: Dict[str, Any] = {k: v for k, v in targets.items() if v is not None}
            goal_args["session_id"] = session_id
            if detected_tickers:
                goal_args["tickers"] = detected_tickers
            _invoke("run_goal_seeking_optimizer", goal_args)
            return added_evidence

        if not detected_tickers:
            return []

        primary = detected_tickers[0]
        if len(detected_tickers) >= 2 or any(w in q_lower for w in _PORTFOLIO_WORDS):
            port_args: Dict[str, Any] = {"tickers": detected_tickers, "session_id": session_id}
            inline_w = _extract_inline_weights(query, detected_tickers)
            if inline_w:
                port_args["weights"] = inline_w
            if "risk parity" in q_lower:
                port_args["objective"] = "risk_parity"
            elif "min vol" in q_lower or "minimum vol" in q_lower:
                port_args["objective"] = "min_volatility"
            _invoke("analyze_portfolio", port_args)
            return added_evidence

        _invoke("get_market_analytics", {"ticker": primary})
        _invoke("get_news_and_sentiment", {"ticker": primary, "limit": 6})
        _invoke(
            "search_filings_and_docs",
            {"query": query, "ticker": primary, "fetch_if_missing": allow_pdf_fetch, "top_k": 4},
        )
        if any(w in q_lower for w in _FORECAST_WORDS):
            _invoke("get_price_forecast", {"ticker": primary, "periods": 30})
    elif detected_tickers and "search_filings_and_docs" not in called and any(w in q_lower for w in _DOC_REASON_WORDS):
        _invoke(
            "search_filings_and_docs",
            {"query": query, "ticker": detected_tickers[0], "fetch_if_missing": allow_pdf_fetch, "top_k": 4},
        )

    return added_evidence


def run_financial_agent(
    query: str,
    ticker: Optional[str] = None,
    allow_pdf_fetch: bool = True,
    session_id: str = "default",
) -> Optional[Dict[str, Any]]:
    """Run the Ollama tool-calling agent + Grounding Verifier.

    Returns ``None`` if Ollama is unavailable or fails so callers can fall back
    to the deterministic RAG/analytics pipeline.
    """
    if not settings.agent.enabled:
        return None

    base_url = settings.agent.ollama_base_url
    ok, model = _resolve_ollama_model(
        base_url,
        settings.agent.ollama_model,
        settings.agent.probe_timeout_seconds,
    )
    if not ok or not model:
        return None

    from src.agents.session_state import get_session_state

    detected_tickers = extract_tickers(query)
    if ticker and ticker.strip():
        explicit = ticker.strip().upper()
        if explicit not in detected_tickers:
            detected_tickers.insert(0, explicit)

    user_content = query.strip()
    if detected_tickers:
        user_content += f"\n\n[Detected ticker(s): {', '.join(detected_tickers)}]"

    active_state = get_session_state(session_id)
    if active_state and active_state.tickers:
        w_str = ", ".join(f"{k}: {v * 100:.1f}%" for k, v in active_state.weights.items())
        user_content += (
            f"\n[Active portfolio session: tickers={active_state.tickers}, "
            f"weights=({w_str}), lookback={active_state.lookback}, objective={active_state.objective}]"
        )

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    tool_trace: List[Dict[str, Any]] = []
    max_steps = settings.agent.max_steps
    timeout = settings.agent.timeout_seconds

    try:
        for _ in range(max_steps):
            data = _chat_completion(base_url, model, messages, TOOL_SCHEMAS, timeout)
            assistant_msg = data.get("message") or {}
            messages.append(assistant_msg)

            tool_calls = assistant_msg.get("tool_calls") or []
            if not tool_calls:
                added = _ensure_required_tools(
                    query, detected_tickers, allow_pdf_fetch, tool_trace, session_id=session_id
                )
                if added:
                    messages.pop()
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Here is the verified data retrieved from platform tools. "
                                "Answer the original question directly using ONLY these facts "
                                "(note any contradiction if price/evidence contradicts the premise):\n"
                                + json.dumps(added, default=str)
                            ),
                        }
                    )
                    break

                content = (assistant_msg.get("content") or "").strip()
                if content:
                    return verify_and_finalize(query, content, tool_trace)
                break

            for tc in tool_calls:
                fn_info = tc.get("function") or {}
                tool_name = fn_info.get("name", "")
                args = _parse_tool_arguments(fn_info.get("arguments"))
                llm_view = _run_and_record(
                    tool_name, args, allow_pdf_fetch, tool_trace, session_id=session_id
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_name": tool_name,
                        "content": json.dumps(llm_view, default=str),
                    }
                )

        if tool_trace:
            if messages[-1].get("role") != "user":
                messages.append(
                    {
                        "role": "user",
                        "content": "Synthesize a concise, grounded answer from the tool outputs gathered above.",
                    }
                )
            final_data = _chat_completion(base_url, model, messages, None, timeout)
            final_content = ((final_data.get("message") or {}).get("content") or "").strip()
            if final_content:
                return verify_and_finalize(query, final_content, tool_trace)

    except Exception as exc:
        log.warning("Ollama agent run failed (%s); falling back to deterministic router.", exc)
        return None

    return None
