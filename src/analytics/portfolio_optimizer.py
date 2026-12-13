"""
portfolio_optimizer.py
======================
Mean-variance and risk-parity portfolio optimization using ``scipy.optimize.minimize``.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Literal, Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize

log = logging.getLogger(__name__)

TRADING_DAYS_PER_YEAR: int = 252
ObjectiveType = Literal["min_volatility", "max_sharpe", "risk_parity"]


def _portfolio_stats(
    weights: np.ndarray,
    mu: np.ndarray,
    cov: np.ndarray,
    risk_free_rate: float,
) -> tuple[float, float, float]:
    """Return (annualized_return, annualized_volatility, sharpe_ratio)."""
    port_ret = float(np.dot(weights, mu))
    port_var = float(weights.T @ cov @ weights)
    port_vol = float(np.sqrt(max(port_var, 1e-16)))
    sharpe = (port_ret - risk_free_rate) / port_vol if port_vol > 1e-12 else 0.0
    return port_ret, port_vol, sharpe


def _risk_contributions_pct(weights: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Compute each asset's percentage contribution to total portfolio variance."""
    port_var = float(weights.T @ cov @ weights)
    if port_var <= 1e-16:
        return np.full(len(weights), 100.0 / len(weights))
    marginal = cov @ weights
    rc = (weights * marginal) / port_var
    return rc * 100.0


def optimize_portfolio(
    prices: pd.DataFrame,
    objective: ObjectiveType = "min_volatility",
    risk_free_rate: float = 0.0,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
) -> Dict[str, Any]:
    """Optimize asset weights from aligned historical prices.

    Parameters
    ----------
    prices:
        Aligned close prices DataFrame (DatetimeIndex, ticker columns).
    objective:
        ``"min_volatility"``, ``"max_sharpe"``, or ``"risk_parity"``.
    risk_free_rate:
        Annualized risk-free rate as decimal (default ``0.0``).
    min_weight, max_weight:
        Per-asset weight bounds (default long-only ``0.0`` to ``1.0``).
    """
    if prices is None or prices.empty or len(prices) < 5:
        raise ValueError("prices must contain at least 5 rows for optimization.")

    tickers: List[str] = list(prices.columns)
    n_assets = len(tickers)
    if n_assets == 0:
        raise ValueError("prices must contain at least one asset column.")

    # Validate bounds feasibility
    lo = max(0.0, float(min_weight))
    hi = min(1.0, float(max_weight))
    if lo * n_assets > 1.0 + 1e-9 or hi * n_assets < 1.0 - 1e-9 or lo > hi:
        raise ValueError(
            f"Infeasible bounds [{lo}, {hi}] for {n_assets} assets (sum must equal 1.0)."
        )

    returns = prices[tickers].astype(float).pct_change().dropna()
    if returns.empty:
        raise ValueError("Could not compute asset returns from prices.")

    mu = returns.mean().values * TRADING_DAYS_PER_YEAR
    cov = returns.cov().values * TRADING_DAYS_PER_YEAR + np.eye(n_assets) * 1e-10

    w0 = np.full(n_assets, 1.0 / n_assets)
    bounds = tuple((lo, hi) for _ in range(n_assets))
    constraints = ({"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},)

    obj_key = (objective or "min_volatility").lower()
    note = ""

    if obj_key == "min_volatility":
        def obj_fn(w: np.ndarray) -> float:
            return float(np.sqrt(max(float(w.T @ cov @ w), 1e-16)))

    elif obj_key == "max_sharpe":
        # Guard against noisy / all-negative excess returns
        if np.max(mu - risk_free_rate) <= 1e-6:
            note = (
                "All assets have non-positive excess returns over the selected lookback; "
                "falling back to minimum-volatility weights."
            )
            def obj_fn(w: np.ndarray) -> float:
                return float(np.sqrt(max(float(w.T @ cov @ w), 1e-16)))
        else:
            def obj_fn(w: np.ndarray) -> float:
                _, vol, sharpe = _portfolio_stats(w, mu, cov, risk_free_rate)
                return -sharpe if vol > 1e-12 else 1e6

    elif obj_key == "risk_parity":
        target_rc = 1.0 / n_assets

        def obj_fn(w: np.ndarray) -> float:
            port_var = float(w.T @ cov @ w)
            if port_var <= 1e-16:
                return 1e6
            rc = (w * (cov @ w)) / port_var
            return float(np.sum((rc - target_rc) ** 2))

    else:
        raise ValueError(f"Unsupported optimization objective: {objective!r}")

    res = minimize(
        obj_fn,
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 500, "ftol": 1e-10},
    )

    converged = bool(res.success)
    if converged and np.all(np.isfinite(res.x)):
        opt_w = np.clip(res.x, lo, hi)
        w_sum = float(np.sum(opt_w))
        opt_w = opt_w / w_sum if w_sum > 0 else w0
    else:
        log.warning("SLSQP did not converge (%s); using equal-weight fallback.", res.message)
        opt_w = w0
        if not note:
            note = "Optimizer did not converge cleanly; fell back to equal weights."

    exp_ret, exp_vol, sharpe = _portfolio_stats(opt_w, mu, cov, risk_free_rate)
    rc_pct = _risk_contributions_pct(opt_w, cov)

    return {
        "objective": obj_key,
        "converged": converged,
        "note": note,
        "weights": {t: round(float(w), 6) for t, w in zip(tickers, opt_w)},
        "expected_return_pct": round(exp_ret * 100.0, 2),
        "expected_volatility_pct": round(exp_vol * 100.0, 2),
        "sharpe_ratio": round(sharpe, 3),
        "risk_contributions": {t: round(float(rc), 2) for t, rc in zip(tickers, rc_pct)},
    }
