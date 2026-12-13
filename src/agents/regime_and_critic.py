"""
regime_and_critic.py
====================
Regime- & Quantile-Aware Simulation Framing (Feature 4) and
Simulation Critic & Sanity-Check Guardrail (Feature 5).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import pandas as pd

log = logging.getLogger(__name__)


def build_regime_context(tickers: List[str], max_tickers: int = 5) -> Dict[str, Any]:
    """Inspect 20d vol, 3m return, 30d XGBoost P10/P50/P90 spread, and news tone."""
    from src.chat.router import _fetch_ticker_news, _run_analytics, _run_sentiment_on_texts
    from src.ml.inference.forecaster import forecast_ticker

    clean = [t.strip().upper() for t in (tickers or []) if t and t.strip()][:max_tickers]
    per_asset: Dict[str, Dict[str, Any]] = {}
    tail_notes: List[str] = []
    any_fallback = False

    for sym in clean:
        info: Dict[str, Any] = {"ticker": sym}
        analytics = _run_analytics(sym)
        if analytics:
            info["latest_close"] = analytics["latest_close"]
            info["period_return_pct"] = analytics.get("period_return_pct")
            info["vol_20d_pct"] = analytics.get("latest_volatility_pct")
            info["data_source"] = analytics.get("data_source", "")
            if "fallback" in info["data_source"].lower() or "live" in info["data_source"].lower():
                any_fallback = True
            if info["vol_20d_pct"] is not None and info["vol_20d_pct"] >= 35.0:
                tail_notes.append(
                    f"{sym} shows elevated 20-day annualized volatility ({info['vol_20d_pct']:.1f}%)."
                )

        try:
            fc = forecast_ticker(sym, periods=30)
            if not fc.empty:
                last = fc.iloc[-1]
                p10 = float(last["yhat_lower"])
                p50 = float(last["yhat"])
                p90 = float(last["yhat_upper"])
                spread_pct = ((p90 - p10) / p50 * 100.0) if p50 > 0 else 0.0
                upside_pct = (
                    ((p50 / analytics["latest_close"]) - 1.0) * 100.0
                    if analytics and analytics.get("latest_close", 0) > 0
                    else None
                )
                info["forecast_30d"] = {
                    "p10": round(p10, 2),
                    "p50": round(p50, 2),
                    "p90": round(p90, 2),
                    "band_spread_pct": round(spread_pct, 1),
                    "median_upside_pct": round(upside_pct, 2) if upside_pct is not None else None,
                }
                if spread_pct >= 20.0:
                    tail_notes.append(
                        f"{sym} has a wide 30d XGBoost P10–P90 band (${p10:,.2f}–${p90:,.2f}, {spread_pct:.1f}% spread), signaling higher dispersion."
                    )
        except Exception as exc:
            log.debug("Regime forecast skipped for %s: %s", sym, exc)

        try:
            news = _fetch_ticker_news(sym, limit=4)
            texts = [
                " ".join(p for p in [n.get("title", ""), n.get("summary", "")] if p).strip()
                for n in news
            ]
            texts = [t for t in texts if t]
            if texts:
                sent = _run_sentiment_on_texts(texts)
                if sent:
                    info["evidence_tone"] = sent.get("label", "neutral")
                    if info["evidence_tone"] == "bearish":
                        tail_notes.append(
                            f"{sym} recent news coverage carries a bearish tone — emphasize downside tail risk."
                        )
        except Exception as exc:
            log.debug("Regime sentiment skipped for %s: %s", sym, exc)

        per_asset[sym] = info

    regime_label = "elevated_tail_risk" if tail_notes else "normal"
    return {
        "regime": regime_label,
        "used_live_fallback": any_fallback,
        "tail_risk_emphasis": tail_notes,
        "assets": per_asset,
    }


def audit_simulation(
    tickers: List[str],
    weights: Dict[str, float],
    prices: Optional[pd.DataFrame],
    sim_result: Dict[str, Any],
    opt_result: Optional[Dict[str, Any]],
    regime_context: Dict[str, Any],
    lookback: str = "1Y",
) -> Dict[str, Any]:
    """Audit portfolio assumptions, concentration, and cross-signal contradictions."""
    warnings: List[str] = []
    contradictions: List[str] = []

    # 1. Sample depth / lookback check
    n_rows = len(prices) if prices is not None else 0
    if lookback.upper() == "6M" or n_rows < 120:
        warnings.append(
            f"Short historical sample ({n_rows} overlapping trading days, lookback={lookback}): "
            "covariance and Sharpe estimates may be noisy."
        )

    if regime_context.get("used_live_fallback"):
        warnings.append(
            "PostgreSQL was unavailable for one or more tickers; live Yahoo Finance fallback data was used."
        )

    # 2. Concentration & optimizer corner-weight audit
    for sym, w in (weights or {}).items():
        if w >= 0.70:
            warnings.append(
                f"Extreme concentration: {sym} represents {w * 100:.1f}% of the simulated allocation."
            )
        elif w >= 0.50:
            warnings.append(
                f"High concentration: {sym} accounts for {w * 100:.1f}% of the portfolio."
            )

    if opt_result:
        if not opt_result.get("converged", True):
            warnings.append(opt_result.get("note") or "Optimizer fallback was triggered.")
        opt_w = opt_result.get("weights") or {}
        dropped = [t for t, w in opt_w.items() if w < 0.01]
        if dropped:
            warnings.append(
                f"Optimizer corner allocation: {', '.join(dropped)} received <1% weight under {opt_result.get('objective')}."
            )
        max_opt = max(opt_w.items(), key=lambda kv: kv[1]) if opt_w else None
        if max_opt and max_opt[1] >= 0.65:
            warnings.append(
                f"Optimized portfolio concentrates {max_opt[1] * 100:.1f}% in {max_opt[0]} — consider capping max_weight."
            )

    # 3. Cross-signal contradiction check on high-weight holdings (>= 25%)
    assets_ctx = regime_context.get("assets") or {}
    for sym, w in (weights or {}).items():
        if w < 0.25:
            continue
        ctx = assets_ctx.get(sym, {})
        tone = ctx.get("evidence_tone")
        fc = ctx.get("forecast_30d") or {}
        upside = fc.get("median_upside_pct")

        if tone == "bearish":
            contradictions.append(
                f"{sym} carries {w * 100:.1f}% weight while recent news sentiment is bearish."
            )
        if upside is not None and upside <= -2.0:
            contradictions.append(
                f"{sym} carries {w * 100:.1f}% weight while the 30-day XGBoost median forecast implies {upside:+.1f}% downside."
            )

    # Also check optimized weights for cross-signal contradictions
    if opt_result:
        for sym, w in (opt_result.get("weights") or {}).items():
            if w < 0.30 or sym in {c.split(" ")[0] for c in contradictions}:
                continue
            ctx = assets_ctx.get(sym, {})
            if ctx.get("evidence_tone") == "bearish":
                contradictions.append(
                    f"Optimized weight assigns {w * 100:.1f}% to {sym} despite bearish news sentiment."
                )

    return {
        "audit_passed": not warnings and not contradictions,
        "assumption_warnings": warnings,
        "cross_signal_contradictions": contradictions,
    }
