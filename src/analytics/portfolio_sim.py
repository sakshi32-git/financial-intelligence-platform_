"""
portfolio_sim.py
================
Portfolio simulation, risk metrics, Monte Carlo projection, and stress-window
evaluation for the Financial Intelligence Platform.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

TRADING_DAYS_PER_YEAR: int = 252

_LOOKBACK_OFFSETS: Dict[str, pd.DateOffset] = {
    "6M": pd.DateOffset(months=6),
    "1Y": pd.DateOffset(years=1),
    "3Y": pd.DateOffset(years=3),
    "5Y": pd.DateOffset(years=5),
}

_NOTABLE_STRESS_WINDOWS: List[tuple[str, str, str]] = [
    ("2022 Rate-Hike Bear Market", "2022-01-03", "2022-10-14"),
    ("2023 Regional Bank Stress", "2023-02-02", "2023-03-24"),
    ("2024 Q3 Tech/Carry Unwind", "2024-07-10", "2024-08-05"),
    ("2025 Q1 Tariff/AI Volatility", "2025-02-19", "2025-04-08"),
]


def _fetch_single_ticker_yfinance(ticker: str, start: str) -> pd.Series:
    """Fetch adjusted daily close series for a single ticker via yfinance."""
    import yfinance as yf

    raw = yf.download(
        ticker,
        start=start,
        end=(pd.Timestamp.now() + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
        progress=False,
        auto_adjust=True,
    )
    if raw.empty:
        raise ValueError(f"yfinance returned no data for {ticker}")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = [col[0] for col in raw.columns]
    close_col = next((c for c in raw.columns if str(c).lower() == "close"), None)
    if close_col is None:
        raise ValueError(f"No Close column in yfinance output for {ticker}")
    s = pd.to_numeric(raw[close_col], errors="coerce").dropna()
    s.index = pd.to_datetime(s.index).tz_localize(None)
    s.name = ticker
    return s


def load_aligned_prices(
    tickers: List[str],
    lookback: str = "1Y",
) -> pd.DataFrame:
    """Load aligned daily close prices from PostgreSQL (with yfinance fallback).

    Parameters
    ----------
    tickers:
        List of ticker symbols (e.g. ``["NVDA", "GLD", "USO"]``).
    lookback:
        One of ``"6M"``, ``"1Y"``, ``"3Y"``, ``"5Y"``.

    Returns
    -------
    pandas.DataFrame
        DatetimeIndex (sorted ascending) with one column per ticker.
    """
    clean_tickers: List[str] = []
    for t in tickers:
        sym = t.strip().upper()
        if sym and sym not in clean_tickers:
            clean_tickers.append(sym)
    if not clean_tickers:
        raise ValueError("At least one ticker symbol is required.")

    offset = _LOOKBACK_OFFSETS.get(lookback.upper(), pd.DateOffset(years=1))
    start_str = (pd.Timestamp.now() - offset).strftime("%Y-%m-%d")

    series_map: Dict[str, pd.Series] = {}

    # 1. Try PostgreSQL via AnalyticsLoader
    try:
        from src.analytics.loader import AnalyticsLoader

        with AnalyticsLoader() as loader:
            for sym in clean_tickers:
                try:
                    df = loader.load_prices(ticker=sym, start=start_str)
                    if not df.empty:
                        price_col = (
                            "adj_close"
                            if "adj_close" in df.columns
                            and pd.to_numeric(df["adj_close"], errors="coerce").gt(0).all()
                            else "close_price"
                        )
                        s = pd.Series(
                            pd.to_numeric(df[price_col], errors="coerce").values,
                            index=pd.to_datetime(df["price_date"]).dt.tz_localize(None),
                            name=sym,
                        ).dropna()
                        if len(s) >= 2:
                            series_map[sym] = s
                except Exception as exc:
                    log.warning("DB load skipped for %s: %s", sym, exc)
    except Exception as exc:
        log.warning("AnalyticsLoader unavailable (%s); falling back to yfinance.", exc)

    # 2. Fallback to yfinance for any missing tickers
    for sym in clean_tickers:
        if sym not in series_map:
            try:
                s = _fetch_single_ticker_yfinance(sym, start=start_str)
                if len(s) >= 2:
                    series_map[sym] = s
            except Exception as exc:
                log.warning("yfinance fallback failed for %s: %s", sym, exc)

    missing = [sym for sym in clean_tickers if sym not in series_map]
    if missing:
        raise ValueError(f"Could not load price data for ticker(s): {', '.join(missing)}")

    aligned = pd.concat([series_map[sym] for sym in clean_tickers], axis=1, join="inner")
    aligned = aligned.dropna().sort_index()
    if len(aligned) < 5:
        raise ValueError("Insufficient overlapping trading days across selected tickers.")
    return aligned


def normalize_weights(
    weights: Dict[str, float],
    tickers: Optional[List[str]] = None,
) -> Dict[str, float]:
    """Normalize non-negative asset weights to sum to 1.0."""
    keys = [t.strip().upper() for t in (tickers or list(weights.keys())) if t.strip()]
    if not keys:
        raise ValueError("No tickers provided for weight normalization.")

    raw = {k: max(0.0, float(weights.get(k, 0.0))) for k in keys}
    total = sum(raw.values())
    if total <= 0.0:
        eq = 1.0 / len(keys)
        return {k: eq for k in keys}
    return {k: raw[k] / total for k in keys}


def simulate_portfolio(
    prices: pd.DataFrame,
    weights: Dict[str, float],
    rebalance: str = "none",
    initial_capital: float = 10_000.0,
    risk_free_rate: float = 0.0,
) -> Dict[str, Any]:
    """Simulate historical portfolio value, drawdowns, and risk metrics.

    Parameters
    ----------
    prices:
        Aligned close prices DataFrame (DatetimeIndex, ticker columns).
    weights:
        Target portfolio weights keyed by ticker. Normalized automatically.
    rebalance:
        ``"none"`` (buy-and-hold), ``"monthly"``, or ``"quarterly"``.
    initial_capital:
        Starting portfolio value in dollars.
    risk_free_rate:
        Annualized risk-free rate as decimal (e.g. ``0.04`` for 4%).
    """
    if prices is None or prices.empty or len(prices) < 2:
        raise ValueError("prices must contain at least 2 rows.")
    if initial_capital <= 0:
        raise ValueError("initial_capital must be positive.")

    tickers = list(prices.columns)
    norm_w = normalize_weights(weights, tickers)
    w_vec = np.array([norm_w[t] for t in tickers], dtype=float)
    reb = (rebalance or "none").lower()
    if reb not in {"none", "monthly", "quarterly"}:
        raise ValueError(f"Unsupported rebalance frequency: {rebalance!r}")

    px = prices[tickers].astype(float)
    dates = pd.to_datetime(px.index)

    if reb == "none":
        # Buy-and-hold: fixed share counts bought at t=0
        shares = (initial_capital * w_vec) / px.iloc[0].values
        portfolio_values = pd.Series(px.values @ shares, index=dates, name="portfolio_value")
    else:
        # Periodic rebalancing on the first trading day of each new month/quarter
        vals = np.zeros(len(px), dtype=float)
        holdings = (initial_capital * w_vec) / px.iloc[0].values
        vals[0] = initial_capital
        prev_period = (dates[0].year, dates[0].month) if reb == "monthly" else (dates[0].year, (dates[0].month - 1) // 3)

        for i in range(1, len(px)):
            cur_prices = px.iloc[i].values
            cur_val = float(np.dot(holdings, cur_prices))
            vals[i] = cur_val
            cur_period = (dates[i].year, dates[i].month) if reb == "monthly" else (dates[i].year, (dates[i].month - 1) // 3)
            if cur_period != prev_period and cur_val > 0:
                holdings = (cur_val * w_vec) / cur_prices
                prev_period = cur_period

        portfolio_values = pd.Series(vals, index=dates, name="portfolio_value")

    daily_returns = portfolio_values.pct_change().dropna()
    running_peak = portfolio_values.cummax()
    drawdown = (portfolio_values / running_peak) - 1.0

    n_days = len(daily_returns)
    cum_return = float(portfolio_values.iloc[-1] / portfolio_values.iloc[0] - 1.0)
    ann_return = float((1.0 + cum_return) ** (TRADING_DAYS_PER_YEAR / max(n_days, 1)) - 1.0)
    ann_vol = float(daily_returns.std(ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR)) if n_days > 1 else 0.0
    sharpe = float((ann_return - risk_free_rate) / ann_vol) if ann_vol > 1e-12 else 0.0

    # Peak, trough, and recovery dates for maximum drawdown
    trough_idx = drawdown.idxmin()
    max_dd = float(drawdown.loc[trough_idx])
    peak_idx = portfolio_values.loc[:trough_idx].idxmax()
    peak_val = float(portfolio_values.loc[peak_idx])
    post_trough = portfolio_values.loc[trough_idx:]
    recovered = post_trough[post_trough >= peak_val]
    recovery_date = str(recovered.index[0].date()) if not recovered.empty else None

    # 95% Historical VaR and CVaR (reported as positive daily loss %)
    q05 = float(np.percentile(daily_returns.values, 5))
    tail = daily_returns[daily_returns <= q05]
    cvar_05 = float(tail.mean()) if not tail.empty else q05

    metrics = {
        "initial_capital": round(float(initial_capital), 2),
        "ending_value": round(float(portfolio_values.iloc[-1]), 2),
        "cumulative_return_pct": round(cum_return * 100.0, 2),
        "annualized_return_pct": round(ann_return * 100.0, 2),
        "annualized_volatility_pct": round(ann_vol * 100.0, 2),
        "sharpe_ratio": round(sharpe, 3),
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "peak_date": str(peak_idx.date()),
        "trough_date": str(trough_idx.date()),
        "recovery_date": recovery_date,
        "var_95_pct": round(max(0.0, -q05) * 100.0, 2),
        "cvar_95_pct": round(max(0.0, -cvar_05) * 100.0, 2),
    }

    return {
        "weights": norm_w,
        "portfolio_value": portfolio_values,
        "daily_returns": daily_returns,
        "drawdown": drawdown,
        "metrics": metrics,
        "stress_windows": evaluate_stress_windows(portfolio_values),
    }


def run_monte_carlo(
    returns_data: pd.Series | pd.DataFrame,
    weights: Optional[Dict[str, float]] = None,
    horizon_days: int = 252,
    n_paths: int = 500,
    initial_capital: float = 10_000.0,
    method: str = "parametric",
    seed: int = 42,
    start_date: Optional[pd.Timestamp] = None,
) -> Dict[str, Any]:
    """Run Monte Carlo portfolio projection and return P10/P50/P90 paths.

    Supports either a portfolio daily return ``pd.Series`` or an asset return
    ``pd.DataFrame`` + ``weights`` (using empirical mean/covariance or bootstrap).
    """
    if horizon_days < 1 or n_paths < 10:
        raise ValueError("horizon_days must be >= 1 and n_paths >= 10.")

    rng = np.random.default_rng(seed)

    if isinstance(returns_data, pd.DataFrame):
        clean_df = returns_data.dropna()
        if clean_df.empty:
            raise ValueError("Asset returns DataFrame is empty.")
        tickers = list(clean_df.columns)
        norm_w = normalize_weights(weights or {}, tickers)
        w_vec = np.array([norm_w[t] for t in tickers], dtype=float)

        if method == "bootstrap":
            idx = rng.integers(0, len(clean_df), size=(n_paths, horizon_days))
            sampled_assets = clean_df.values[idx]  # (n_paths, horizon_days, n_assets)
            sim_port_rets = sampled_assets @ w_vec
        else:
            mu = clean_df.mean().values
            cov = clean_df.cov().values + np.eye(len(tickers)) * 1e-10
            sim_assets = rng.multivariate_normal(mu, cov, size=(n_paths, horizon_days))
            sim_port_rets = sim_assets @ w_vec
    else:
        clean_s = returns_data.dropna()
        if clean_s.empty:
            raise ValueError("Portfolio daily returns Series is empty.")
        if method == "bootstrap":
            sim_port_rets = rng.choice(clean_s.values, size=(n_paths, horizon_days), replace=True)
        else:
            mu = float(clean_s.mean())
            sigma = float(clean_s.std(ddof=1))
            sim_port_rets = rng.normal(mu, max(sigma, 1e-8), size=(n_paths, horizon_days))

    # Clip extreme single-day drops below -99% for numerical safety
    sim_port_rets = np.clip(sim_port_rets, -0.99, 5.0)
    growth = np.cumprod(1.0 + sim_port_rets, axis=1)
    paths = np.column_stack([np.ones(n_paths), growth]) * float(initial_capital)

    # Compute drawdown for each simulated path
    running_peaks = np.maximum.accumulate(paths, axis=1)
    path_dds = (paths / running_peaks - 1.0).min(axis=1) * 100.0
    terminal_returns = (paths[:, -1] / initial_capital - 1.0) * 100.0

    base_date = pd.Timestamp(start_date) if start_date is not None else pd.Timestamp.now().normalize()
    future_dates = pd.bdate_range(start=base_date, periods=horizon_days + 1)

    p10 = np.percentile(paths, 10, axis=0)
    p50 = np.percentile(paths, 50, axis=0)
    p90 = np.percentile(paths, 90, axis=0)

    return {
        "dates": future_dates,
        "p10": p10,
        "p50": p50,
        "p90": p90,
        "terminal_return_pct": {
            "p10": round(float(np.percentile(terminal_returns, 10)), 2),
            "p50": round(float(np.percentile(terminal_returns, 50)), 2),
            "p90": round(float(np.percentile(terminal_returns, 90)), 2),
        },
        "max_drawdown_pct": {
            "p10": round(float(np.percentile(path_dds, 10)), 2),
            "p50": round(float(np.percentile(path_dds, 50)), 2),
            "p90": round(float(np.percentile(path_dds, 90)), 2),
        },
    }


def evaluate_stress_windows(portfolio_value: pd.Series) -> List[Dict[str, Any]]:
    """Evaluate portfolio performance across notable historical stress windows."""
    if portfolio_value is None or portfolio_value.empty:
        return []

    pv = portfolio_value.sort_index()
    results: List[Dict[str, Any]] = []

    for label, start_s, end_s in _NOTABLE_STRESS_WINDOWS:
        sub = pv.loc[start_s:end_s]
        if len(sub) >= 2:
            ret_pct = (float(sub.iloc[-1]) / float(sub.iloc[0]) - 1.0) * 100.0
            dd_pct = float((sub / sub.cummax() - 1.0).min()) * 100.0
            results.append(
                {
                    "window": label,
                    "start": str(sub.index[0].date()),
                    "end": str(sub.index[-1].date()),
                    "return_pct": round(ret_pct, 2),
                    "max_drawdown_pct": round(dd_pct, 2),
                }
            )

    # Always include the worst observed peak-to-trough drawdown in the dataset
    running_peak = pv.cummax()
    dd = pv / running_peak - 1.0
    trough_idx = dd.idxmin()
    peak_idx = pv.loc[:trough_idx].idxmax()
    if peak_idx < trough_idx:
        worst_ret = (float(pv.loc[trough_idx]) / float(pv.loc[peak_idx]) - 1.0) * 100.0
        results.append(
            {
                "window": "Worst Observed Drawdown",
                "start": str(peak_idx.date()),
                "end": str(trough_idx.date()),
                "return_pct": round(worst_ret, 2),
                "max_drawdown_pct": round(float(dd.loc[trough_idx]) * 100.0, 2),
            }
        )

    return results
