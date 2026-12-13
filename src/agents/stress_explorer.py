"""
stress_explorer.py
==================
Iterative Stress-Testing & Shock Explorer for the Financial Agent.

Translates plain-English market shock prompts (e.g., "tech sell-off",
"volatility spike", "rates/macro shock") into quantitative return shifts,
volatility multipliers, and correlation shocks, then runs up to 4 bounded
scenario iterations to identify the worst drawdown and VaR/CVaR driver.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.analytics.portfolio_sim import (
    TRADING_DAYS_PER_YEAR,
    load_aligned_prices,
    normalize_weights,
    run_monte_carlo,
    simulate_portfolio,
)

log = logging.getLogger(__name__)

_TECH_EQUITY_TICKERS = {"NVDA", "AMD", "INTC", "AVGO", "AAPL", "MSFT", "GOOGL", "GOOG", "META", "AMZN", "TSLA", "NFLX", "QQQ"}
_DEFENSIVE_HEDGE_TICKERS = {"GLD", "SLV", "TLT"}
_COMMODITY_TICKERS = {"USO", "CL=F", "GC=F", "SI=F", "NG=F"}


def translate_shock_scenarios(
    prompt: str,
    tickers: List[str],
    max_iterations: int = 4,
) -> List[Dict[str, Any]]:
    """Translate a plain-English shock prompt into 2-4 parameterized scenarios."""
    q = (prompt or "").lower()
    cap = max(2, min(int(max_iterations or 4), 4))

    tech_present = [t for t in tickers if t in _TECH_EQUITY_TICKERS]
    scenarios: List[Dict[str, Any]] = []

    if any(k in q for k in ("tech", "ai", "semiconductor", "growth", "nasdaq")):
        scenarios.append(
            {
                "name": "Tech / AI Drawdown",
                "description": "Sharp -25% annualized drift hit on tech/growth equities with 1.5x volatility.",
                "annual_return_shift": {t: (-0.25 if t in _TECH_EQUITY_TICKERS else -0.04) for t in tickers},
                "vol_multiplier": 1.5,
                "corr_boost": 0.25,
            }
        )

    if any(k in q for k in ("vol", "vix", "spike", "turbulence", "panic")):
        scenarios.append(
            {
                "name": "Volatility Spike (2.0x Vol)",
                "description": "Doubles realized return dispersion around zero drift and raises cross-asset correlation.",
                "annual_return_shift": {t: -0.08 for t in tickers},
                "vol_multiplier": 2.0,
                "corr_boost": 0.45,
            }
        )

    if any(k in q for k in ("rate", "rates", "fed", "inflation", "macro", "recession", "tariff")):
        scenarios.append(
            {
                "name": "Rates / Macro Tightening Shock",
                "description": "Broad -15% equity & duration drag with 1.6x volatility and +0.35 correlation convergence.",
                "annual_return_shift": {
                    t: (-0.18 if t in _TECH_EQUITY_TICKERS else (-0.10 if t in _DEFENSIVE_HEDGE_TICKERS else -0.14))
                    for t in tickers
                },
                "vol_multiplier": 1.6,
                "corr_boost": 0.35,
            }
        )

    if any(k in q for k in ("oil", "commodity", "energy", "stagflation")):
        scenarios.append(
            {
                "name": "Stagflation / Energy Shock",
                "description": "Commodity upside (+12%) paired with equity drag (-18%) and 1.55x volatility.",
                "annual_return_shift": {
                    t: (0.12 if t in _COMMODITY_TICKERS else -0.18)
                    for t in tickers
                },
                "vol_multiplier": 1.55,
                "corr_boost": 0.20,
            }
        )

    # Always supply diverse stress benchmarks up to `cap` (2-4 iterations) so comparison works
    defaults = [
        {
            "name": "Tech / Equity Sell-Off",
            "description": (
                f"Targeted -25% annual return shock on {', '.join(tech_present) or 'equities'} "
                "with 1.5x volatility."
            ),
            "annual_return_shift": {t: (-0.25 if t in _TECH_EQUITY_TICKERS else -0.05) for t in tickers},
            "vol_multiplier": 1.5,
            "corr_boost": 0.25,
        },
        {
            "name": "Volatility & Correlation Spike",
            "description": "2.0x volatility shock with +0.45 correlation convergence across all assets.",
            "annual_return_shift": {t: -0.08 for t in tickers},
            "vol_multiplier": 2.0,
            "corr_boost": 0.45,
        },
        {
            "name": "Rates / Macro Shock",
            "description": "Broad -16% macro drawdown across risk assets and duration with 1.6x volatility.",
            "annual_return_shift": {t: -0.16 for t in tickers},
            "vol_multiplier": 1.6,
            "corr_boost": 0.35,
        },
        {
            "name": "Severe Systemic Crash",
            "description": "-30% annualized return shift, 2.2x volatility, and 0.60 correlation breakdown.",
            "annual_return_shift": {t: -0.30 for t in tickers},
            "vol_multiplier": 2.2,
            "corr_boost": 0.60,
        },
    ]

    seen_names = {s["name"] for s in scenarios}
    for cand in defaults:
        if len(scenarios) >= cap:
            break
        if cand["name"] not in seen_names:
            scenarios.append(cand)
            seen_names.add(cand["name"])

    return scenarios[:cap]


def _apply_shock_to_prices(prices: pd.DataFrame, scenario: Dict[str, Any]) -> pd.DataFrame:
    """Apply return shifts, volatility scaling, and correlation boost to historical prices."""
    rets = prices.pct_change().dropna().copy()
    tickers = list(prices.columns)
    vol_mult = float(scenario.get("vol_multiplier", 1.0))
    corr_boost = max(0.0, min(0.95, float(scenario.get("corr_boost", 0.0))))
    ann_shifts: Dict[str, float] = scenario.get("annual_return_shift") or {}

    # Scale deviations around each asset's mean return, then blend toward common factor
    means = rets.mean(axis=0)
    scaled = means + (rets - means) * vol_mult
    if corr_boost > 0.0 and len(tickers) > 1:
        market_factor = scaled.mean(axis=1)
        for col in tickers:
            scaled[col] = (1.0 - corr_boost) * scaled[col] + corr_boost * market_factor

    for col in tickers:
        daily_shift = float(ann_shifts.get(col, 0.0)) / TRADING_DAYS_PER_YEAR
        scaled[col] = np.clip(scaled[col] + daily_shift, -0.95, 2.0)

    # Reconstruct shocked price index anchored at initial prices
    start_row = prices.iloc[[0]].copy()
    growth = (1.0 + scaled).cumprod()
    shocked_tail = growth.multiply(start_row.iloc[0], axis=1)
    return pd.concat([start_row, shocked_tail]).sort_index()


def explore_shock_scenarios(
    tickers: List[str],
    weights: Optional[Dict[str, float]] = None,
    lookback: str = "1Y",
    prompt: str = "stress test across tech sell-off, volatility spike, and macro shock",
    rebalance: str = "none",
    max_iterations: int = 4,
) -> Dict[str, Any]:
    """Run bounded iterative shock scenarios and identify the worst-case regime."""
    clean_tickers = [t.strip().upper() for t in (tickers or []) if t and t.strip()]
    if not clean_tickers:
        return {"error": "At least one ticker symbol is required for stress testing."}

    prices = load_aligned_prices(clean_tickers, lookback=lookback)
    norm_w = normalize_weights(weights or {}, list(prices.columns))
    baseline_sim = simulate_portfolio(prices, norm_w, rebalance=rebalance)
    baseline_m = baseline_sim["metrics"]

    scenarios = translate_shock_scenarios(prompt, list(prices.columns), max_iterations=max_iterations)
    scenario_results: List[Dict[str, Any]] = []

    for idx, sc in enumerate(scenarios, start=1):
        shocked_px = _apply_shock_to_prices(prices, sc)
        sim = simulate_portfolio(shocked_px, norm_w, rebalance=rebalance)
        mc = run_monte_carlo(
            sim["daily_returns"],
            horizon_days=63,
            n_paths=250,
            start_date=shocked_px.index[-1],
        )
        m = sim["metrics"]
        scenario_results.append(
            {
                "iteration": idx,
                "scenario": sc["name"],
                "description": sc["description"],
                "vol_multiplier": sc["vol_multiplier"],
                "corr_boost": sc["corr_boost"],
                "annualized_return_pct": m["annualized_return_pct"],
                "annualized_volatility_pct": m["annualized_volatility_pct"],
                "max_drawdown_pct": m["max_drawdown_pct"],
                "var_95_pct": m["var_95_pct"],
                "cvar_95_pct": m["cvar_95_pct"],
                "mc_63d_p10_return_pct": mc["terminal_return_pct"]["p10"],
            }
        )

    # Worst-case identified by deepest max drawdown (tie-break by highest CVaR_95)
    worst = min(
        scenario_results,
        key=lambda r: (r["max_drawdown_pct"], -r["cvar_95_pct"]),
    )
    top_asset = max(norm_w.items(), key=lambda kv: kv[1])
    explanation = (
        f"'{worst['scenario']}' produces the steepest drawdown ({worst['max_drawdown_pct']:.2f}%) "
        f"and worst tail loss (95% CVaR {worst['cvar_95_pct']:.2f}% vs. baseline {baseline_m['cvar_95_pct']:.2f}%), "
        f"amplified by {top_asset[0]} ({top_asset[1] * 100:.1f}% weight), a {worst['vol_multiplier']}x "
        f"volatility multiplier, and +{worst['corr_boost']:.2f} cross-asset correlation stress."
    )

    return {
        "tickers": list(prices.columns),
        "weights": {k: round(v, 4) for k, v in norm_w.items()},
        "lookback": lookback,
        "iterations_run": len(scenario_results),
        "baseline_metrics": baseline_m,
        "scenarios": scenario_results,
        "worst_case": worst,
        "worst_case_explanation": explanation,
    }
