"""
tools.py
========
Structured tool wrappers exposing the platform's RAG, analytics, sentiment,
XGBoost forecasting, portfolio simulator/optimizer, stress explorer,
goal-seeking optimizer, stateful what-if rebalancing, and watchlist monitor
to the Ollama tool-calling agent.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Callable, Dict, List, Optional

log = logging.getLogger(__name__)


def extract_tickers(query: str) -> List[str]:
    """Extract all recognized stock/ETF tickers or company names from ``query``."""
    from src.chat.router import _COMPANY_TO_TICKER, _KNOWN_TICKERS, _TICKER_RE

    found: List[str] = []
    for token in _TICKER_RE.findall(query.upper()):
        if token in _KNOWN_TICKERS and token not in found:
            found.append(token)
    for word in re.findall(r"[a-z]+", query.lower()):
        mapped = _COMPANY_TO_TICKER.get(word)
        if mapped and mapped not in found:
            found.append(mapped)
    return found


def get_market_analytics(ticker: str) -> Dict[str, Any]:
    """Fetch latest price, daily change, 3-month return, and 20-day volatility."""
    sym = (ticker or "").strip().upper()
    if not sym:
        return {"error": "ticker is required"}

    from src.chat.router import _run_analytics

    analytics = _run_analytics(sym)
    if analytics is None:
        return {"ticker": sym, "error": f"No market price data found for {sym}."}
    return analytics


def get_news_and_sentiment(ticker: str, limit: int = 6) -> Dict[str, Any]:
    """Fetch recent news headlines for ``ticker`` and score evidence sentiment."""
    sym = (ticker or "").strip().upper()
    if not sym:
        return {"error": "ticker is required"}

    from src.chat.router import _fetch_ticker_news, _run_sentiment_on_texts

    safe_limit = max(1, min(int(limit or 6), 10))
    news = _fetch_ticker_news(sym, limit=safe_limit)

    evidence_texts = [
        " ".join(p for p in [item.get("title", ""), item.get("summary", "")] if p).strip()
        for item in news
    ]
    evidence_texts = [t for t in evidence_texts if t]
    sentiment = _run_sentiment_on_texts(evidence_texts) if evidence_texts else None

    compact_news = [
        {
            "title": item.get("title", ""),
            "publisher": item.get("publisher", ""),
            "published_at": item.get("published_at", ""),
            "url": item.get("url", ""),
            "summary": (item.get("summary") or "")[:240],
        }
        for item in news
    ]
    return {
        "ticker": sym,
        "news_count": len(compact_news),
        "sentiment": sentiment,
        "headlines": compact_news,
    }


def search_filings_and_docs(
    query: str,
    ticker: Optional[str] = None,
    fetch_if_missing: bool = True,
    top_k: int = 4,
) -> Dict[str, Any]:
    """Search stored SEC filings/PDFs and fetch recent SEC filings if sparse/stale."""
    from src.chat.router import (
        _needs_fresh_docs,
        _run_pdf_fetch,
        _run_rag,
        _run_sentiment_on_texts,
    )

    sym = ticker.strip().upper() if ticker and ticker.strip() else None
    filters = {"ticker": sym} if sym else None
    k = max(1, min(int(top_k or 4), 8))

    rag_chunks = _run_rag(query, top_k=k, filters=filters)
    pdf_chunks: List[Dict[str, Any]] = []
    if fetch_if_missing and sym and _needs_fresh_docs(rag_chunks):
        pdf_chunks = _run_pdf_fetch(query, sym, top_k=k)

    combined = (rag_chunks + pdf_chunks)[:k]
    docs_out: List[Dict[str, Any]] = []
    texts: List[str] = []
    for chunk in combined:
        meta = chunk.get("metadata") or {}
        content = (chunk.get("content") or "").strip()
        if content:
            texts.append(content[:600])
        docs_out.append(
            {
                "title": meta.get("title")
                or f"{meta.get('ticker', sym or '')} {meta.get('doc_type', 'Document')}".strip()
                or "Stored Document",
                "doc_type": meta.get("doc_type", ""),
                "filing_date": meta.get("filing_date", ""),
                "source_url": chunk.get("source_url") or "",
                "excerpt": content[:450],
            }
        )

    sentiment = _run_sentiment_on_texts(texts) if texts else None
    return {
        "ticker": sym,
        "documents_found": len(docs_out),
        "sentiment": sentiment,
        "documents": docs_out,
    }


def get_price_forecast(ticker: str, periods: int = 30) -> Dict[str, Any]:
    """Run the 30-business-day multi-quantile XGBoost price forecast for ``ticker``."""
    sym = (ticker or "").strip().upper()
    if not sym:
        return {"error": "ticker is required"}

    from src.ml.inference.forecaster import forecast_ticker

    horizon = max(1, min(int(periods or 30), 30))
    try:
        df = forecast_ticker(sym, periods=horizon)
    except Exception as exc:
        log.warning("XGBoost forecast failed for %s: %s", sym, exc)
        return {"ticker": sym, "error": str(exc)}

    if df.empty:
        return {"ticker": sym, "error": f"Empty forecast returned for {sym}."}

    first = df.iloc[0]
    last = df.iloc[-1]
    return {
        "ticker": sym,
        "model": "XGBoost multi-quantile (P10/P50/P90)",
        "horizon_business_days": len(df),
        "start_date": str(first["ds"])[:10],
        "end_date": str(last["ds"])[:10],
        "day1_p50": round(float(first["yhat"]), 2),
        "end_p10_lower": round(float(last["yhat_lower"]), 2),
        "end_p50_median": round(float(last["yhat"]), 2),
        "end_p90_upper": round(float(last["yhat_upper"]), 2),
    }


def analyze_portfolio(
    tickers: List[str],
    weights: Optional[Dict[str, float]] = None,
    lookback: str = "1Y",
    objective: str = "max_sharpe",
    rebalance: str = "none",
    session_id: str = "default",
) -> Dict[str, Any]:
    """Simulate a portfolio with regime framing, critic audit, and stateful memory."""
    from src.agents.regime_and_critic import audit_simulation, build_regime_context
    from src.agents.session_state import save_session_state
    from src.analytics.portfolio_optimizer import optimize_portfolio
    from src.analytics.portfolio_sim import (
        load_aligned_prices,
        normalize_weights,
        run_monte_carlo,
        simulate_portfolio,
    )

    clean_tickers = [t.strip().upper() for t in (tickers or []) if t and t.strip()]
    if not clean_tickers:
        return {"error": "At least one ticker is required for portfolio analysis."}

    valid_lookback = lookback.upper() if lookback and lookback.upper() in {"6M", "1Y", "3Y", "5Y"} else "1Y"
    valid_obj = (
        objective.lower()
        if objective and objective.lower() in {"min_volatility", "max_sharpe", "risk_parity"}
        else "max_sharpe"
    )
    valid_reb = rebalance.lower() if rebalance and rebalance.lower() in {"none", "monthly", "quarterly"} else "none"

    try:
        prices = load_aligned_prices(clean_tickers, lookback=valid_lookback)
        norm_w = normalize_weights(weights or {}, list(prices.columns))
        sim = simulate_portfolio(prices, norm_w, rebalance=valid_reb)
        mc = run_monte_carlo(
            sim["daily_returns"],
            horizon_days=63,
            n_paths=300,
            start_date=prices.index[-1],
        )
        opt = optimize_portfolio(prices, objective=valid_obj)
        regime = build_regime_context(list(prices.columns))
        critic = audit_simulation(
            list(prices.columns),
            sim["weights"],
            prices,
            sim,
            opt,
            regime,
            lookback=valid_lookback,
        )
        mc_summary = {
            "terminal_return_pct": mc["terminal_return_pct"],
            "max_drawdown_pct": mc["max_drawdown_pct"],
        }
        save_session_state(
            session_id=session_id,
            tickers=list(prices.columns),
            weights=sim["weights"],
            lookback=valid_lookback,
            rebalance=valid_reb,
            objective=valid_obj,
            metrics=sim["metrics"],
            mc=mc_summary,
            opt_weights=opt["weights"],
        )
    except Exception as exc:
        log.warning("Portfolio analysis failed for %s: %s", clean_tickers, exc)
        return {"tickers": clean_tickers, "error": str(exc)}

    return {
        "tickers": list(prices.columns),
        "lookback": valid_lookback,
        "rebalance": valid_reb,
        "current_weights": {k: round(v, 4) for k, v in sim["weights"].items()},
        "simulation_metrics": sim["metrics"],
        "monte_carlo_63d": mc_summary,
        "optimization": {
            "objective": opt["objective"],
            "converged": opt["converged"],
            "note": opt["note"],
            "weights": opt["weights"],
            "expected_return_pct": opt["expected_return_pct"],
            "expected_volatility_pct": opt["expected_volatility_pct"],
            "sharpe_ratio": opt["sharpe_ratio"],
            "risk_contributions_pct": opt["risk_contributions"],
        },
        "regime_framing": regime,
        "critic_audit": critic,
    }


def run_stress_test_explorer(
    prompt: str = "stress test across tech sell-off, volatility spike, and macro shock",
    tickers: Optional[List[str]] = None,
    weights: Optional[Dict[str, float]] = None,
    lookback: Optional[str] = None,
    rebalance: Optional[str] = None,
    max_iterations: int = 4,
    session_id: str = "default",
) -> Dict[str, Any]:
    """Translate plain-English shocks into parameters and run bounded worst-case search."""
    from src.agents.session_state import get_session_state
    from src.agents.stress_explorer import explore_shock_scenarios

    state = get_session_state(session_id)
    use_tickers = tickers or (state.tickers if state else [])
    use_weights = weights if weights is not None else (state.weights if state else None)
    use_lookback = lookback or (state.lookback if state else "1Y")
    use_reb = rebalance or (state.rebalance if state else "none")

    if not use_tickers:
        return {"error": "Provide tickers (or run a portfolio simulation first) to stress test."}

    try:
        return explore_shock_scenarios(
            tickers=use_tickers,
            weights=use_weights,
            lookback=use_lookback,
            prompt=prompt,
            rebalance=use_reb,
            max_iterations=max_iterations,
        )
    except Exception as exc:
        log.warning("Stress explorer failed for %s: %s", use_tickers, exc)
        return {"tickers": use_tickers, "error": str(exc)}


def run_goal_seeking_optimizer(
    tickers: Optional[List[str]] = None,
    target_max_vol_pct: Optional[float] = None,
    target_max_drawdown_pct: Optional[float] = None,
    target_min_sharpe: Optional[float] = None,
    lookback: Optional[str] = None,
    rebalance: Optional[str] = None,
    max_steps: int = 6,
    session_id: str = "default",
) -> Dict[str, Any]:
    """Iteratively tune optimization objective and max_weight bounds toward risk targets."""
    from src.agents.goal_seeker import seek_portfolio_goal
    from src.agents.session_state import get_session_state, save_session_state

    state = get_session_state(session_id)
    use_tickers = tickers or (state.tickers if state else [])
    use_lookback = lookback or (state.lookback if state else "1Y")
    use_reb = rebalance or (state.rebalance if state else "none")

    if not use_tickers or len(use_tickers) < 2:
        return {"error": "At least 2 tickers (or an active multi-asset session) are required."}

    try:
        result = seek_portfolio_goal(
            tickers=use_tickers,
            target_max_vol_pct=target_max_vol_pct,
            target_max_drawdown_pct=target_max_drawdown_pct,
            target_min_sharpe=target_min_sharpe,
            lookback=use_lookback,
            rebalance=use_reb,
            max_steps=max_steps,
        )
        if "selected" in result and "error" not in result:
            sel = result["selected"]
            save_session_state(
                session_id=session_id,
                tickers=result["tickers"],
                weights=sel["weights"],
                lookback=use_lookback,
                rebalance=use_reb,
                objective=sel["objective"],
                metrics={
                    "annualized_return_pct": sel["expected_return_pct"],
                    "annualized_volatility_pct": sel["expected_volatility_pct"],
                    "sharpe_ratio": sel["sharpe_ratio"],
                    "max_drawdown_pct": sel["max_drawdown_pct"],
                    "var_95_pct": sel["var_95_pct"],
                },
                opt_weights=sel["weights"],
            )
        return result
    except Exception as exc:
        log.warning("Goal-seeking optimizer failed for %s: %s", use_tickers, exc)
        return {"tickers": use_tickers, "error": str(exc)}


def rebalance_what_if(
    instruction: str,
    session_id: str = "default",
) -> Dict[str, Any]:
    """Apply a follow-up portfolio tweak using session memory and return before/after deltas."""
    from src.agents.session_state import (
        compute_portfolio_deltas,
        get_session_state,
        parse_what_if_instruction,
    )

    state = get_session_state(session_id)
    if state is None or not state.tickers:
        return {
            "error": (
                "No prior portfolio exists in this chat session yet. "
                "Specify tickers first (for example, 'Simulate 50% NVDA, 30% GLD, 20% USO')."
            )
        }

    before_weights = dict(state.weights)
    before_metrics = dict(state.last_metrics)

    parsed = parse_what_if_instruction(
        instruction=instruction,
        current_weights=before_weights,
        current_lookback=state.lookback,
        current_rebalance=state.rebalance,
        current_objective=state.objective,
    )

    # If user asked to switch objective without explicit weight tweaks, adopt new optimized weights
    new_weights = parsed["weights"]
    after = analyze_portfolio(
        tickers=state.tickers,
        weights=new_weights,
        lookback=parsed["lookback"],
        objective=parsed["objective"],
        rebalance=parsed["rebalance"],
        session_id=session_id,
    )
    if "error" in after:
        return after

    if (
        parsed["objective"] != state.objective
        and not any("Adjusted" in c or "Set " in c and "target" in c for c in parsed["changes_applied"])
    ):
        opt_w = after["optimization"]["weights"]
        after = analyze_portfolio(
            tickers=state.tickers,
            weights=opt_w,
            lookback=parsed["lookback"],
            objective=parsed["objective"],
            rebalance=parsed["rebalance"],
            session_id=session_id,
        )
        if "error" in after:
            return after

    deltas = compute_portfolio_deltas(
        before_metrics=before_metrics,
        after_metrics=after["simulation_metrics"],
        before_weights=before_weights,
        after_weights=after["current_weights"],
    )
    after["what_if_changes"] = parsed["changes_applied"]
    after["before_after_deltas"] = deltas
    return after


def check_watchlist_alerts(
    watchlist: Optional[List[str]] = None,
    max_volatility_pct: Optional[float] = None,
    max_drawdown_pct: Optional[float] = None,
    run_check_now: bool = True,
) -> Dict[str, Any]:
    """Check recent APScheduler watchlist breaches or run an immediate threshold scan."""
    from src.agents.monitors import get_recent_alerts, run_watchlist_check

    thresholds: Dict[str, Any] = {}
    if max_volatility_pct is not None:
        thresholds["max_volatility_pct"] = float(max_volatility_pct)
    if max_drawdown_pct is not None:
        thresholds["max_drawdown_pct"] = -abs(float(max_drawdown_pct))

    status = get_recent_alerts(limit=5)
    if run_check_now:
        latest = run_watchlist_check(watchlist=watchlist, thresholds=thresholds or None)
        status["latest_scan"] = latest
    return status


# ---------------------------------------------------------------------------
# Tool registry & Ollama JSON schemas
# ---------------------------------------------------------------------------

TOOL_REGISTRY: Dict[str, Callable[..., Dict[str, Any]]] = {
    "get_market_analytics": get_market_analytics,
    "get_news_and_sentiment": get_news_and_sentiment,
    "search_filings_and_docs": search_filings_and_docs,
    "get_price_forecast": get_price_forecast,
    "analyze_portfolio": analyze_portfolio,
    "run_stress_test_explorer": run_stress_test_explorer,
    "run_goal_seeking_optimizer": run_goal_seeking_optimizer,
    "rebalance_what_if": rebalance_what_if,
    "check_watchlist_alerts": check_watchlist_alerts,
}

TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_market_analytics",
            "description": "Get latest close price, daily % change, 3-month return, and 20-day annualized volatility for a ticker.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "Stock or ETF symbol, e.g. NVDA, AAPL, GLD."},
                },
                "required": ["ticker"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_news_and_sentiment",
            "description": "Fetch recent news headlines for a ticker and run fin_news_model sentiment analysis over those headlines.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "Stock or ETF symbol, e.g. NVDA, TSLA."},
                    "limit": {"type": "integer", "description": "Number of recent headlines (1-10). Defaults to 6."},
                },
                "required": ["ticker"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_filings_and_docs",
            "description": "Search indexed SEC filings (10-Q/10-K/8-K) and financial documents, fetching live SEC filings if stored chunks are missing or stale.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query describing the financial topic or filing question."},
                    "ticker": {"type": "string", "description": "Optional stock ticker to scope document search and SEC fetch."},
                    "fetch_if_missing": {"type": "boolean", "description": "Whether to fetch recent SEC filings if stored docs are sparse/stale."},
                    "top_k": {"type": "integer", "description": "Max chunks to return (1-8). Defaults to 4."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_price_forecast",
            "description": "Generate a 30-business-day multi-quantile (P10/P50/P90) price forecast using the trained XGBoost forecaster.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "Stock or ETF symbol to forecast."},
                    "periods": {"type": "integer", "description": "Business days ahead (1-30). Defaults to 30."},
                },
                "required": ["ticker"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_portfolio",
            "description": "Simulate a portfolio (Sharpe, VaR/CVaR, drawdown, Monte Carlo), optimize weights, evaluate regime tail risks, run critic audit, and save session memory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "tickers": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of 2+ ticker symbols, e.g. ['NVDA', 'GLD', 'USO'].",
                    },
                    "weights": {
                        "type": "object",
                        "description": "Optional target weights keyed by ticker (defaults to equal weights).",
                    },
                    "lookback": {
                        "type": "string",
                        "enum": ["6M", "1Y", "3Y", "5Y"],
                        "description": "Historical lookback window.",
                    },
                    "objective": {
                        "type": "string",
                        "enum": ["min_volatility", "max_sharpe", "risk_parity"],
                        "description": "Portfolio optimization objective.",
                    },
                    "rebalance": {
                        "type": "string",
                        "enum": ["none", "monthly", "quarterly"],
                        "description": "Rebalancing frequency.",
                    },
                },
                "required": ["tickers"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_stress_test_explorer",
            "description": "Translate plain-English shock prompts (e.g., tech sell-off, volatility spike, macro/rates shock) into return/vol/correlation shocks and find the worst drawdown/CVaR scenario.",
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {"type": "string", "description": "Plain-English shock description."},
                    "tickers": {"type": "array", "items": {"type": "string"}, "description": "Optional tickers (uses active session tickers if omitted)."},
                    "weights": {"type": "object", "description": "Optional weights keyed by ticker."},
                    "lookback": {"type": "string", "enum": ["6M", "1Y", "3Y", "5Y"]},
                    "max_iterations": {"type": "integer", "description": "Number of shock scenarios to compare (2-4)."},
                },
                "required": ["prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_goal_seeking_optimizer",
            "description": "Iteratively tune optimization objective and max_weight bounds to meet volatility, max drawdown, or Sharpe ratio targets and report trade-offs or infeasibility.",
            "parameters": {
                "type": "object",
                "properties": {
                    "tickers": {"type": "array", "items": {"type": "string"}, "description": "2+ tickers (uses active session if omitted)."},
                    "target_max_vol_pct": {"type": "number", "description": "Target maximum annualized volatility %."},
                    "target_max_drawdown_pct": {"type": "number", "description": "Target maximum drawdown % (e.g. -15 or 15)."},
                    "target_min_sharpe": {"type": "number", "description": "Target minimum Sharpe ratio."},
                    "lookback": {"type": "string", "enum": ["6M", "1Y", "3Y", "5Y"]},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rebalance_what_if",
            "description": "Apply follow-up tweaks (e.g. 'Trim NVDA by 10%', 'Switch to risk parity') to the prior session portfolio and return before/after deltas.",
            "parameters": {
                "type": "object",
                "properties": {
                    "instruction": {"type": "string", "description": "Plain-English rebalancing or weight tweak instruction."},
                },
                "required": ["instruction"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_watchlist_alerts",
            "description": "Check scheduled APScheduler watchlist risk-threshold breaches or run a live risk/sentiment threshold scan.",
            "parameters": {
                "type": "object",
                "properties": {
                    "watchlist": {"type": "array", "items": {"type": "string"}, "description": "Optional watchlist tickers."},
                    "max_volatility_pct": {"type": "number", "description": "Optional volatility alert limit %."},
                    "max_drawdown_pct": {"type": "number", "description": "Optional drawdown alert limit %."},
                    "run_check_now": {"type": "boolean", "description": "Run an immediate scan in addition to returning stored alerts."},
                },
            },
        },
    },
]


def execute_tool(name: str, arguments: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Execute a registered agent tool safely and return a JSON-serializable dict."""
    fn = TOOL_REGISTRY.get(name)
    if fn is None:
        return {"error": f"Unknown tool: {name}"}

    args = dict(arguments or {})
    try:
        return fn(**args)
    except TypeError as exc:
        log.warning("Invalid arguments for tool %s (%s): %s", name, args, exc)
        return {"error": f"Invalid arguments for {name}: {exc}"}
    except Exception as exc:
        log.exception("Tool %s raised an unexpected error: %s", name, exc)
        return {"error": f"Tool {name} failed: {exc}"}
