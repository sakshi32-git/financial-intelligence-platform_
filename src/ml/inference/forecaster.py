"""
forecaster.py
=============
Multi-quantile XGBoost price forecaster replacing Prophet.

Loads ``src/ml/models/xgb_forecaster/xgb_quantile_model.json`` and
``metadata.json`` once (cached via ``@lru_cache``), computes the exact
lagged-return, volatility, SMA-distance, RSI, calendar, and horizon features
on the latest historical close series, and outputs a 30-business-day forecast
DataFrame with columns ``ds``, ``yhat``, ``yhat_lower``, ``yhat_upper``.
"""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

_MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "xgb_forecaster"
_MODEL_PATH = _MODEL_DIR / "xgb_quantile_model.json"
_METADATA_PATH = _MODEL_DIR / "metadata.json"


@lru_cache(maxsize=1)
def _load_model_and_metadata() -> Tuple[Any, Dict[str, Any]]:
    """Load the trained multi-quantile XGBRegressor and metadata once."""
    import xgboost as xgb

    if not _MODEL_PATH.exists():
        raise FileNotFoundError(f"XGBoost model not found: {_MODEL_PATH}")
    if not _METADATA_PATH.exists():
        raise FileNotFoundError(f"XGBoost metadata not found: {_METADATA_PATH}")

    with open(_METADATA_PATH, "r", encoding="utf-8") as f:
        metadata: Dict[str, Any] = json.load(f)

    model = xgb.XGBRegressor()
    model.load_model(str(_MODEL_PATH))
    log.info("Loaded XGBoost quantile forecaster from %s", _MODEL_PATH)
    return model, metadata


def _resolve_date_and_price_cols(df: pd.DataFrame) -> Tuple[str, str]:
    """Identify date and price column names in a price DataFrame."""
    date_col = next(
        (c for c in ("price_date", "date", "ds") if c in df.columns),
        None,
    )
    if date_col is None:
        raise ValueError(f"No date column found in DataFrame. Columns: {list(df.columns)}")

    # Prefer adj_close if present and strictly positive; otherwise close_price / close / y
    if "adj_close" in df.columns and pd.to_numeric(df["adj_close"], errors="coerce").gt(0).all():
        price_col = "adj_close"
    else:
        price_col = next(
            (c for c in ("close_price", "close", "y", "adj_close") if c in df.columns),
            None,
        )
    if price_col is None:
        raise ValueError(f"No price column found in DataFrame. Columns: {list(df.columns)}")
    return date_col, price_col


def _compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Compute Wilder/SMA 14-day Relative Strength Index."""
    delta = close.diff()
    gain = delta.clip(lower=0.0).rolling(window=window, min_periods=window).mean()
    loss = (-delta.clip(upper=0.0)).rolling(window=window, min_periods=window).mean()
    rs = gain / loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def _build_feature_matrix(
    price_df: pd.DataFrame,
    feature_cols: list[str],
    horizons: list[int],
) -> Tuple[pd.DataFrame, pd.Timestamp, float]:
    """Compute the exact feature matrix for horizons 1..N from historical prices."""
    if price_df is None or price_df.empty:
        raise ValueError("price_df must not be empty.")

    date_col, price_col = _resolve_date_and_price_cols(price_df)
    work = price_df[[date_col, price_col]].copy()
    work[date_col] = pd.to_datetime(work[date_col])
    work[price_col] = pd.to_numeric(work[price_col], errors="coerce")
    work = work.dropna(subset=[date_col, price_col]).sort_values(date_col).reset_index(drop=True)

    if len(work) < 2:
        raise ValueError("At least 2 valid price rows are required for forecasting.")

    close = work[price_col]
    daily_log_ret = np.log(close / close.shift(1))

    features: Dict[str, float] = {}
    for n in (1, 5, 10, 20, 60):
        val = np.log(close / close.shift(n)).iloc[-1]
        features[f"ret_{n}d"] = float(val) if pd.notna(val) else 0.0

    ann = np.sqrt(252.0)
    for w in (5, 10, 20, 60):
        val = (daily_log_ret.rolling(window=w, min_periods=min(w, len(work) - 1)).std(ddof=1) * ann).iloc[-1]
        features[f"vol_{w}d"] = float(val) if pd.notna(val) else 0.0

    for w in (10, 20, 50):
        sma = close.rolling(window=w, min_periods=min(w, len(work))).mean().iloc[-1]
        features[f"dist_sma_{w}"] = float(close.iloc[-1] / sma - 1.0) if pd.notna(sma) and sma > 0 else 0.0

    rsi_series = _compute_rsi(close, window=14)
    features["rsi_14"] = float(rsi_series.iloc[-1]) if pd.notna(rsi_series.iloc[-1]) else 50.0

    last_date = pd.Timestamp(work[date_col].iloc[-1])
    latest_close = float(close.iloc[-1])
    features["day_of_week"] = int(last_date.dayofweek)
    features["month"] = int(last_date.month)

    rows = []
    for h in horizons:
        row = dict(features)
        row["horizon"] = int(h)
        rows.append(row)

    X = pd.DataFrame(rows)[feature_cols]
    return X, last_date, latest_close


def forecast_prices(
    price_df: pd.DataFrame,
    periods: int = 30,
) -> pd.DataFrame:
    """Generate a multi-quantile 30-business-day price forecast from ``price_df``.

    Returns
    -------
    pandas.DataFrame
        Columns: ``ds``, ``yhat``, ``yhat_lower``, ``yhat_upper``
        with monotonic quantile ordering (``yhat_lower <= yhat <= yhat_upper``).
    """
    model, metadata = _load_model_and_metadata()
    feature_cols: list[str] = metadata["feature_cols"]
    horizons: list[int] = metadata.get("horizons", list(range(1, periods + 1)))[:periods]

    X, last_date, latest_close = _build_feature_matrix(price_df, feature_cols, horizons)
    preds = np.asarray(model.predict(X), dtype=float)

    if preds.ndim == 1:
        preds = np.column_stack([preds, preds, preds])

    # Sort quantiles row-wise to guarantee yhat_lower <= yhat <= yhat_upper
    preds_sorted = np.sort(preds[:, :3], axis=1)
    prices = latest_close * np.exp(preds_sorted)

    future_dates = pd.bdate_range(
        start=last_date + pd.offsets.BDay(1),
        periods=len(horizons),
    )

    return pd.DataFrame(
        {
            "ds": future_dates,
            "yhat": prices[:, 1],
            "yhat_lower": prices[:, 0],
            "yhat_upper": prices[:, 2],
        }
    )


def forecast_ticker(ticker: str, periods: int = 30) -> pd.DataFrame:
    """Load latest historical prices for ``ticker`` (PostgreSQL with Yahoo Finance fallback) and forecast."""
    price_df = pd.DataFrame()
    try:
        from src.analytics.loader import AnalyticsLoader

        with AnalyticsLoader() as loader:
            price_df = loader.load_prices(ticker)
    except Exception as exc:
        log.warning("PostgreSQL load_prices failed for %s (%s); falling back to Yahoo Finance.", ticker, exc)

    if price_df.empty:
        import yfinance as yf

        hist = yf.Ticker(ticker).history(period="6mo", interval="1d")
        if hist.empty:
            raise ValueError(f"No historical prices found for ticker {ticker!r}.")
        hist = hist.reset_index()
        date_col = "Date" if "Date" in hist.columns else hist.columns[0]
        price_df = hist.rename(columns={date_col: "price_date", "Close": "close_price"})[
            ["price_date", "close_price"]
        ]

    return forecast_prices(price_df, periods=periods)
