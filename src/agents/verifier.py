"""
verifier.py
===========
Grounding verifier and citation builder for the Financial Agent.

Validates the LLM-synthesized answer against actual tool outputs collected
during the agent run, flags premise-vs-data contradictions if omitted, appends
verified clickable sources from tool metadata, and ensures an educational
non-advisory disclaimer is present.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

log = logging.getLogger(__name__)

_DISCLAIMER = (
    "*Note: All analytics, forecasts, and portfolio simulations are for informational "
    "and educational purposes only and do not constitute financial advice.*"
)


def _extract_evidence_from_trace(
    tool_trace: List[Dict[str, Any]],
) -> Tuple[
    Optional[Dict[str, Any]],
    List[Dict[str, str]],
    List[str],
    Optional[Dict[str, Any]],
    List[str],
]:
    """Extract sentiment, verified source citations, tool errors, and analytics."""
    sentiment: Optional[Dict[str, Any]] = None
    analytics: Optional[Dict[str, Any]] = None
    sources: List[Dict[str, str]] = []
    source_lines: List[str] = []
    seen_urls: set[str] = set()
    tool_notes: List[str] = []

    for entry in tool_trace:
        tool_name = entry.get("tool", "")
        result = entry.get("result") or {}
        if not isinstance(result, dict):
            continue

        if result.get("error"):
            tool_notes.append(f"{tool_name}: {result['error']}")
            continue

        if tool_name == "get_market_analytics" and "latest_close" in result:
            analytics = result
            ds = result.get("data_source", "Market Analytics")
            as_of = result.get("latest_date", "")
            sources.append(
                {
                    "source_url": ds,
                    "content": f"{result.get('ticker', '')} close ${result['latest_close']:,.2f} as of {as_of}",
                }
            )
            source_lines.append(f"- **Market Data ({result.get('ticker', '')}):** {ds} (as of {as_of})")

        elif tool_name == "get_news_and_sentiment":
            if result.get("sentiment") and sentiment is None:
                sentiment = result["sentiment"]
            for item in result.get("headlines", [])[:4]:
                title = (item.get("title") or "").strip()
                url = (item.get("url") or "").strip()
                pub = item.get("publisher") or "News"
                pub_date = item.get("published_at") or ""
                date_str = f", {pub_date}" if pub_date else ""
                if title and url and url not in seen_urls:
                    seen_urls.add(url)
                    source_lines.append(f"- **[{title}]({url})** (*{pub}{date_str}*)")
                    sources.append({"source_url": url, "content": title})

        elif tool_name == "search_filings_and_docs":
            if result.get("sentiment") and sentiment is None:
                sentiment = result["sentiment"]
            for doc in result.get("documents", [])[:4]:
                title = doc.get("title") or "Document"
                url = (doc.get("source_url") or "").strip()
                excerpt = (doc.get("excerpt") or "").strip().replace("\n", " ")
                if len(excerpt) > 200:
                    excerpt = excerpt[:200].rstrip() + "…"
                if url and url not in seen_urls:
                    seen_urls.add(url)
                    source_lines.append(f"- **[{title}]({url})** — {excerpt}")
                    sources.append({"source_url": url, "content": excerpt})
                elif not url and excerpt:
                    source_lines.append(f"- **{title}** — {excerpt}")
                    sources.append({"source_url": "stored document", "content": excerpt})

        elif tool_name == "get_price_forecast" and "end_p50_median" in result:
            sym = result.get("ticker", "")
            end_d = result.get("end_date", "")
            sources.append(
                {
                    "source_url": "XGBoost Quantile Forecaster",
                    "content": (
                        f"{sym} 30d median forecast ${result['end_p50_median']:,.2f} "
                        f"(P10 ${result['end_p10_lower']:,.2f} – P90 ${result['end_p90_upper']:,.2f}) by {end_d}"
                    ),
                }
            )
            source_lines.append(f"- **Price Forecast ({sym}):** XGBoost multi-quantile model (through {end_d})")

        elif tool_name in {"analyze_portfolio", "rebalance_what_if"} and "optimization" in result:
            tickers_str = ", ".join(result.get("tickers", []))
            obj = result["optimization"].get("objective", "")
            sources.append(
                {
                    "source_url": "Portfolio Simulator & Optimizer",
                    "content": f"{tickers_str} ({result.get('lookback', '1Y')}, objective={obj})",
                }
            )
            source_lines.append(
                f"- **Portfolio Engine:** Historical Simulation & SLSQP Optimizer ({tickers_str}, {result.get('lookback', '1Y')})"
            )

        elif tool_name == "run_stress_test_explorer" and "worst_case" in result:
            tickers_str = ", ".join(result.get("tickers", []))
            wc = result["worst_case"]
            sources.append(
                {
                    "source_url": "Iterative Stress Explorer",
                    "content": f"{tickers_str}: worst={wc.get('scenario')} (DD {wc.get('max_drawdown_pct')}%, CVaR {wc.get('cvar_95_pct')}%)",
                }
            )
            source_lines.append(
                f"- **Stress Explorer ({tickers_str}):** {result.get('iterations_run', 0)} shock iterations evaluated"
            )

        elif tool_name == "run_goal_seeking_optimizer" and "selected" in result:
            tickers_str = ", ".join(result.get("tickers", []))
            sel = result["selected"]
            sources.append(
                {
                    "source_url": "Goal-Seeking Optimizer",
                    "content": f"{tickers_str}: {sel.get('objective')} (vol {sel.get('expected_volatility_pct')}%, feasible={result.get('feasible')})",
                }
            )
            source_lines.append(
                f"- **Goal-Seeking Tuner ({tickers_str}):** {len(result.get('tuning_steps', []))} constraint steps evaluated"
            )

        elif tool_name == "check_watchlist_alerts" and "recent_breaches" in result:
            scan = result.get("latest_scan") or {}
            wl = ", ".join(scan.get("watchlist", [])) or "watchlist"
            sources.append(
                {
                    "source_url": "APScheduler Watchlist Monitor",
                    "content": f"Monitor active={result.get('monitor_running')}, breaches={scan.get('alert_count', 0)}",
                }
            )
            source_lines.append(f"- **Watchlist Risk Monitor ({wl}):** APScheduler threshold scan")

    # Deduplicate source_lines preserving order
    dedup_lines = list(dict.fromkeys(source_lines))
    return sentiment, sources, dedup_lines, analytics, tool_notes


_CLAIM_NUM_RE = re.compile(r"(?:\$\s*(-?\d[\d,]*(?:\.\d+)?)|(-?\d[\d,]*(?:\.\d+)?)\s*%)")


def _extract_numbers_from_text(text: str) -> List[float]:
    """Parse numeric values from text tokens (comma-tolerant)."""
    vals: List[float] = []
    for raw in re.findall(r"-?\d[\d,]*(?:\.\d+)?", text or ""):
        try:
            v = float(raw.replace(",", ""))
            vals.extend([v, abs(v)])
        except ValueError:
            continue
    return vals


def _collect_tool_numbers(tool_trace: List[Dict[str, Any]]) -> List[float]:
    """Collect all ground-truth numbers returned across ``tool_trace``."""
    return _extract_numbers_from_text(json.dumps(tool_trace, default=str))


def _find_ungrounded_claims(answer: str, tool_numbers: List[float]) -> List[str]:
    """Return currency or percentage claims in ``answer`` absent from ``tool_numbers``."""
    if not answer or not tool_numbers:
        return []
    ungrounded: List[str] = []
    for match in _CLAIM_NUM_RE.finditer(answer):
        raw_num = match.group(1) or match.group(2)
        if not raw_num:
            continue
        try:
            val = abs(float(raw_num.replace(",", "")))
        except ValueError:
            continue
        if not any(abs(val - ref) <= max(0.15, 0.002 * val) for ref in tool_numbers):
            ungrounded.append(match.group(0))
    return ungrounded


def _build_grounded_fallback(
    query: str,
    tool_trace: List[Dict[str, Any]],
    sentiment: Optional[Dict[str, Any]],
    analytics: Optional[Dict[str, Any]],
) -> str:
    """Construct a verified response directly from ``tool_trace`` when LLM hallucinates numbers."""
    from src.chat.composer import _build_drivers_paragraph, _build_lead_paragraph

    news: List[Dict[str, Any]] = []
    chunks: List[Dict[str, Any]] = []
    forecasts: List[Dict[str, Any]] = []
    portfolios: List[Dict[str, Any]] = []
    stresses: List[Dict[str, Any]] = []
    goals: List[Dict[str, Any]] = []
    monitors: List[Dict[str, Any]] = []
    ticker: Optional[str] = analytics.get("ticker") if analytics else None

    for entry in tool_trace:
        name = entry.get("tool", "")
        res = entry.get("result") or {}
        if not isinstance(res, dict) or res.get("error"):
            continue
        ticker = ticker or res.get("ticker")
        if name == "get_news_and_sentiment":
            news.extend(res.get("headlines", []))
        elif name == "search_filings_and_docs":
            for doc in res.get("documents", []):
                chunks.append(
                    {
                        "content": doc.get("excerpt", ""),
                        "source_url": doc.get("source_url", ""),
                        "metadata": {"title": doc.get("title", "Document"), "doc_type": doc.get("doc_type", "")},
                    }
                )
        elif name == "get_price_forecast" and "end_p50_median" in res:
            forecasts.append(res)
        elif name in {"analyze_portfolio", "rebalance_what_if"} and "optimization" in res:
            portfolios.append(res)
        elif name == "run_stress_test_explorer" and "worst_case" in res:
            stresses.append(res)
        elif name == "run_goal_seeking_optimizer" and "selected" in res:
            goals.append(res)
        elif name == "check_watchlist_alerts":
            monitors.append(res)

    parts: List[str] = []
    if ticker or news or chunks:
        parts.append(_build_lead_paragraph(query, ticker, sentiment, analytics))
        drivers = _build_drivers_paragraph(ticker, sentiment, news, chunks)
        if drivers:
            parts.append(drivers)
    for fc in forecasts:
        parts.append(
            f"The 30-business-day XGBoost forecast for **{fc['ticker']}** (through {fc['end_date']}) "
            f"projects a median price of **${fc['end_p50_median']:,.2f}** "
            f"(P10 **${fc['end_p10_lower']:,.2f}** to P90 **${fc['end_p90_upper']:,.2f}**)."
        )
    for pf in portfolios:
        opt = pf["optimization"]
        m = pf["simulation_metrics"]
        weights_str = ", ".join(f"{k}: {v * 100:.1f}%" for k, v in pf["current_weights"].items())
        opt_w_str = ", ".join(f"{k}: {v * 100:.1f}%" for k, v in opt["weights"].items())
        parts.append(
            f"For **{', '.join(pf.get('tickers', []))}** ({pf.get('lookback', '1Y')}, rebalance={pf.get('rebalance', 'none')}): "
            f"current weights ({weights_str}) returned **{m['annualized_return_pct']:+.2f}%** annualized "
            f"with **{m['annualized_volatility_pct']:.2f}%** volatility, Sharpe **{m['sharpe_ratio']:.3f}**, "
            f"max drawdown **{m['max_drawdown_pct']:.2f}%**, and 95% VaR/CVaR **{m['var_95_pct']:.2f}% / {m['cvar_95_pct']:.2f}%**. "
            f"Under `{opt['objective']}`, optimal weights are {opt_w_str} "
            f"(expected return **{opt['expected_return_pct']:+.2f}%**, volatility **{opt['expected_volatility_pct']:.2f}%**, Sharpe **{opt['sharpe_ratio']:.3f}**)."
        )
        if "before_after_deltas" in pf:
            deltas = pf["before_after_deltas"]
            md = deltas.get("metric_deltas", {})
            diff_bits = [
                f"{k}: {v['before']} -> {v['after']} ({v['delta']:+})"
                for k, v in md.items()
            ]
            w_bits = [
                f"{t}: {d['before_pct']:.1f}% -> {d['after_pct']:.1f}% ({d['delta_pct']:+.1f}%)"
                for t, d in deltas.get("weight_deltas", {}).items()
            ]
            parts.append(
                "**What-If Delta Summary:** Weights [" + ", ".join(w_bits) + "]"
                + ("; Metrics [" + "; ".join(diff_bits) + "]." if diff_bits else ".")
            )
    for st in stresses:
        wc = st["worst_case"]
        parts.append(
            f"**Stress-Test Explorer ({st['iterations_run']} iterations on {', '.join(st['tickers'])}):** "
            + st["worst_case_explanation"]
            + f" (Worst scenario: **{wc['scenario']}**, DD **{wc['max_drawdown_pct']:.2f}%**, "
            f"95% VaR **{wc['var_95_pct']:.2f}%**, CVaR **{wc['cvar_95_pct']:.2f}%**)."
        )
    for gl in goals:
        sel = gl["selected"]
        w_str = ", ".join(f"{k}: {v * 100:.1f}%" for k, v in sel["weights"].items())
        parts.append(
            f"**Goal-Seeking Optimization:** {gl['status_note']} Selected weights: {w_str}. "
            + gl["tradeoff_summary"]
        )
    for mn in monitors:
        scan = mn.get("latest_scan") or {}
        alerts = scan.get("alerts") or []
        if alerts:
            msgs = "; ".join(a["message"] for a in alerts[:5])
            parts.append(f"**Watchlist Risk Breaches ({scan.get('alert_count', len(alerts))}):** {msgs}")
        else:
            parts.append(
                f"**Watchlist Monitor:** All thresholds passed for {', '.join(scan.get('watchlist', [])) or 'watchlist'}."
            )
    return "\n\n".join(parts) or "Here is what I found based on your question:"


def _format_audit_and_regime_notes(tool_trace: List[Dict[str, Any]]) -> str:
    """Collect tail-risk framing and critic guardrail notes across portfolio runs."""
    notes: List[str] = []
    for entry in tool_trace:
        res = entry.get("result") or {}
        if not isinstance(res, dict):
            continue
        regime = res.get("regime_framing") or {}
        for item in regime.get("tail_risk_emphasis", [])[:3]:
            notes.append(f"- **Regime Tail-Risk:** {item}")
        critic = res.get("critic_audit") or {}
        for item in critic.get("cross_signal_contradictions", [])[:3]:
            notes.append(f"- **Cross-Signal Contradiction:** {item}")
        for item in critic.get("assumption_warnings", [])[:3]:
            notes.append(f"- **Simulation Audit:** {item}")
    dedup = list(dict.fromkeys(notes))
    return ("\n\n**Regime & Simulation Guardrails**\n" + "\n".join(dedup)) if dedup else ""


def verify_and_finalize(
    query: str,
    raw_answer: str,
    tool_trace: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Verify grounding of ``raw_answer`` against ``tool_trace`` and format output."""
    from src.chat.composer import _detect_query_premise

    sentiment, sources, source_lines, analytics, tool_notes = _extract_evidence_from_trace(tool_trace)
    answer = (raw_answer or "").strip()

    # Replace ungrounded numeric hallucinations with deterministic synthesis from tool outputs
    if tool_trace:
        tool_numbers = _collect_tool_numbers(tool_trace)
        ungrounded = _find_ungrounded_claims(answer, tool_numbers)
        if ungrounded:
            log.warning("Replaced answer containing ungrounded claims: %s", ungrounded)
            answer = _build_grounded_fallback(query, tool_trace, sentiment, analytics)

    # Check if the user's premise contradicts retrieved analytics/sentiment
    premise = _detect_query_premise(query)
    evidence_tone = sentiment.get("label") if sentiment else None
    daily = analytics.get("daily_change_pct") if analytics else None
    lower_ans = answer.lower()

    contradiction_note = ""
    if premise == "up" and ((daily is not None and daily < -0.5) or evidence_tone == "bearish"):
        if "contrary" not in lower_ans and "actually" not in lower_ans and "lower" not in lower_ans:
            contradiction_note = (
                "> **Signal Check:** Contrary to the upward premise in your question, "
                "recent price action and/or evidence sentiment point downward.\n\n"
            )
    elif premise == "down" and ((daily is not None and daily > 0.5) or evidence_tone == "bullish"):
        if "contrary" not in lower_ans and "actually" not in lower_ans and "higher" not in lower_ans:
            contradiction_note = (
                "> **Signal Check:** Contrary to the downward premise in your question, "
                "recent price action and/or evidence sentiment point upward.\n\n"
            )

    if contradiction_note:
        answer = contradiction_note + answer

    if not tool_trace:
        answer += (
            "\n\n*No live market or document tools were queried for this answer; "
            "try naming a specific company or ticker for grounded data.*"
        )
    elif tool_notes and not sources:
        answer += "\n\n**Data Gaps Noted:** " + "; ".join(tool_notes)

    guardrail_block = _format_audit_and_regime_notes(tool_trace)
    if guardrail_block and "Regime & Simulation Guardrails" not in answer:
        answer += guardrail_block

    if source_lines and "Relevant Documents & Sources" not in answer:
        answer += "\n\n---\n**Relevant Documents & Sources**\n" + "\n".join(source_lines)

    if "not constitute financial advice" not in answer.lower():
        answer += f"\n\n{_DISCLAIMER}"

    return {
        "answer": answer,
        "sentiment": sentiment,
        "sources": sources,
        "agent_used": True,
        "tools_called": [entry.get("tool") for entry in tool_trace],
    }
