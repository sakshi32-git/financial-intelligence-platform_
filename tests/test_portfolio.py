"""
tests/test_portfolio.py
=======================
Unit & smoke tests for portfolio_sim.py, portfolio_optimizer.py, and Dash integration.
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def _make_sample_multi_prices(n_days: int = 260) -> pd.DataFrame:
    dates = pd.bdate_range("2025-01-01", periods=n_days)
    rng = np.random.default_rng(7)
    nvda = 120.0 * np.exp(np.cumsum(rng.normal(0.0012, 0.025, size=n_days)))
    gld = 210.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.008, size=n_days)))
    uso = 75.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.018, size=n_days)))
    return pd.DataFrame({"NVDA": nvda, "GLD": gld, "USO": uso}, index=dates)


def test_normalize_weights_edge_cases():
    from src.analytics.portfolio_sim import normalize_weights

    w1 = normalize_weights({"NVDA": 50, "GLD": 30, "USO": 20}, ["NVDA", "GLD", "USO"])
    assert np.isclose(sum(w1.values()), 1.0)
    assert np.isclose(w1["NVDA"], 0.5)

    w_zero = normalize_weights({"NVDA": 0, "GLD": -5, "USO": 0}, ["NVDA", "GLD", "USO"])
    assert np.isclose(sum(w_zero.values()), 1.0)
    assert np.isclose(w_zero["NVDA"], 1.0 / 3.0)


def test_simulate_portfolio_rebalancing_and_metrics():
    from src.analytics.portfolio_sim import simulate_portfolio

    prices = _make_sample_multi_prices(260)
    weights = {"NVDA": 0.5, "GLD": 0.3, "USO": 0.2}

    for reb in ("none", "monthly", "quarterly"):
        res = simulate_portfolio(prices, weights, rebalance=reb, initial_capital=10_000.0)
        m = res["metrics"]
        assert len(res["portfolio_value"]) == len(prices)
        assert len(res["drawdown"]) == len(prices)
        assert m["max_drawdown_pct"] <= 0.0
        assert m["var_95_pct"] >= 0.0
        assert m["cvar_95_pct"] >= m["var_95_pct"]
        assert m["peak_date"] <= m["trough_date"]
        assert len(res["stress_windows"]) >= 1


def test_monte_carlo_percentiles():
    from src.analytics.portfolio_sim import run_monte_carlo

    prices = _make_sample_multi_prices(200)
    rets = prices.pct_change().dropna()

    for method in ("parametric", "bootstrap"):
        mc = run_monte_carlo(
            rets,
            weights={"NVDA": 0.5, "GLD": 0.3, "USO": 0.2},
            horizon_days=60,
            n_paths=200,
            initial_capital=10_000.0,
            method=method,
        )
        assert len(mc["dates"]) == 61
        assert mc["p10"][-1] <= mc["p50"][-1] <= mc["p90"][-1]


def test_optimize_portfolio_objectives():
    from src.analytics.portfolio_optimizer import optimize_portfolio

    prices = _make_sample_multi_prices(260)
    for obj in ("min_volatility", "max_sharpe", "risk_parity"):
        res = optimize_portfolio(prices, objective=obj, min_weight=0.05, max_weight=0.70)
        assert np.isclose(sum(res["weights"].values()), 1.0, atol=1e-4)
        assert all(0.05 - 1e-4 <= w <= 0.70 + 1e-4 for w in res["weights"].values())
        assert np.isclose(sum(res["risk_contributions"].values()), 100.0, atol=0.5)

    # Risk parity should equalize risk contributions closely
    rp = optimize_portfolio(prices, objective="risk_parity")
    rcs = list(rp["risk_contributions"].values())
    assert max(rcs) - min(rcs) < 5.0


def test_optimize_max_sharpe_negative_returns_fallback():
    from src.analytics.portfolio_optimizer import optimize_portfolio

    dates = pd.bdate_range("2025-01-01", periods=100)
    # Monotonically declining prices -> negative excess returns
    prices = pd.DataFrame(
        {
            "A": np.linspace(100, 60, 100) + np.sin(np.arange(100)) * 0.5,
            "B": np.linspace(100, 80, 100) + np.cos(np.arange(100)) * 0.3,
        },
        index=dates,
    )
    res = optimize_portfolio(prices, objective="max_sharpe")
    assert np.isclose(sum(res["weights"].values()), 1.0, atol=1e-4)
    assert "non-positive" in res["note"].lower()
