"""
goal_seeker.py
==============
Goal-Seeking & Constraint-Tuning Loop for the Financial Agent.

Iteratively searches across optimization objectives (``max_sharpe``,
``risk_parity``, ``min_volatility``) and concentration caps (``max_weight``)
to find a portfolio allocation meeting the user's volatility, drawdown, or
Sharpe targets, returning trade-offs and feasibility diagnostics.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from src.analytics.portfolio_optimizer import optimize_portfolio
from src.analytics.portfolio_sim import load_aligned_prices, simulate_portfolio

log = logging.getLogger(__name__)


def seek_portfolio_goal(
    tickers: List[str],
    target_max_vol_pct: Optional[float] = None,
    target_max_drawdown_pct: Optional[float] = None,
    target_min_sharpe: Optional[float] = None,
    lookback: str = "1Y",
    rebalance: str = "none",
    max_steps: int = 6,
) -> Dict[str, Any]:
    """Iteratively tune objective & concentration bounds to meet risk/return targets."""
    clean_tickers = [t.strip().upper() for t in (tickers or []) if t and t.strip()]
    if len(clean_tickers) < 2:
        return {"error": "At least 2 tickers are required for goal-seeking optimization."}

    prices = load_aligned_prices(clean_tickers, lookback=lookback)
    cols = list(prices.columns)
    n_assets = len(cols)
    min_feasible_cap = round(1.0 / n_assets + 0.02, 2)

    # Candidate sequence balancing return efficiency and progressive diversification
    raw_candidates = [
        ("max_sharpe", 1.0),
        ("max_sharpe", max(0.60, min_feasible_cap)),
        ("risk_parity", 1.0),
        ("max_sharpe", max(0.45, min_feasible_cap)),
        ("min_volatility", max(0.60, min_feasible_cap)),
        ("min_volatility", 1.0),
    ]

    # Deduplicate candidate tuples while respecting step budget
    candidates: List[tuple[str, float]] = []
    for obj, cap in raw_candidates:
        pair = (obj, round(min(1.0, max(min_feasible_cap, cap)), 2))
        if pair not in candidates:
            candidates.append(pair)
        if len(candidates) >= max(1, min(int(max_steps or 6), 8)):
            break

    steps_trace: List[Dict[str, Any]] = []
    feasible_matches: List[Dict[str, Any]] = []

    for idx, (obj, max_w) in enumerate(candidates, start=1):
        opt = optimize_portfolio(prices, objective=obj, min_weight=0.0, max_weight=max_w)
        sim = simulate_portfolio(prices, opt["weights"], rebalance=rebalance)
        m = sim["metrics"]

        meets_vol = (
            target_max_vol_pct is None
            or opt["expected_volatility_pct"] <= float(target_max_vol_pct) + 1e-6
        )
        # Note: max_drawdown_pct is negative (e.g., -18.5). User target may be passed as -15 or 15.
        dd_limit = (
            -abs(float(target_max_drawdown_pct))
            if target_max_drawdown_pct is not None
            else None
        )
        meets_dd = dd_limit is None or m["max_drawdown_pct"] >= dd_limit - 1e-6
        meets_sharpe = (
            target_min_sharpe is None
            or opt["sharpe_ratio"] >= float(target_min_sharpe) - 1e-6
        )
        meets_all = bool(meets_vol and meets_dd and meets_sharpe)

        entry = {
            "step": idx,
            "objective": obj,
            "max_weight_cap": max_w,
            "weights": opt["weights"],
            "expected_return_pct": opt["expected_return_pct"],
            "expected_volatility_pct": opt["expected_volatility_pct"],
            "sharpe_ratio": opt["sharpe_ratio"],
            "max_drawdown_pct": m["max_drawdown_pct"],
            "var_95_pct": m["var_95_pct"],
            "meets_goal": meets_all,
        }
        steps_trace.append(entry)
        if meets_all:
            feasible_matches.append(entry)

    if feasible_matches:
        chosen = max(feasible_matches, key=lambda s: (s["sharpe_ratio"], s["expected_return_pct"]))
        feasible = True
        status_note = (
            f"Found feasible allocation at Step {chosen['step']} "
            f"({chosen['objective']}, max_weight={chosen['max_weight_cap']:.2f}) meeting all targets."
        )
    else:
        chosen = min(
            steps_trace,
            key=lambda s: (s["expected_volatility_pct"], -s["max_drawdown_pct"]),
        )
        feasible = False
        status_note = (
            f"Target constraints are infeasible with {', '.join(cols)} over {lookback}; "
            f"closest lower-risk portfolio achieved {chosen['expected_volatility_pct']:.2f}% volatility "
            f"and {chosen['max_drawdown_pct']:.2f}% max drawdown ({chosen['objective']})."
        )

    highest_return_step = max(steps_trace, key=lambda s: s["expected_return_pct"])
    tradeoff_summary = (
        f"Moving from the highest-return candidate ({highest_return_step['objective']}, "
        f"ret {highest_return_step['expected_return_pct']:+.2f}%, vol {highest_return_step['expected_volatility_pct']:.2f}%) "
        f"to the selected allocation ({chosen['objective']}, max_weight={chosen['max_weight_cap']:.2f}) "
        f"gives {chosen['expected_return_pct'] - highest_return_step['expected_return_pct']:+.2f}% return delta "
        f"for {chosen['expected_volatility_pct'] - highest_return_step['expected_volatility_pct']:+.2f}% volatility delta "
        f"and Sharpe {chosen['sharpe_ratio']:.3f}."
    )

    return {
        "tickers": cols,
        "lookback": lookback,
        "targets": {
            "target_max_vol_pct": target_max_vol_pct,
            "target_max_drawdown_pct": target_max_drawdown_pct,
            "target_min_sharpe": target_min_sharpe,
        },
        "feasible": feasible,
        "status_note": status_note,
        "selected": chosen,
        "tradeoff_summary": tradeoff_summary,
        "tuning_steps": steps_trace,
    }
