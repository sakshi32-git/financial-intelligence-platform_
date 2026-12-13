"""
tests/test_xgb_forecaster.py
============================
Smoke tests for the multi-quantile XGBoost price forecaster.
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def _make_sample_prices(n_days: int = 90) -> pd.DataFrame:
    dates = pd.bdate_range("2026-01-01", periods=n_days)
    rng = np.random.default_rng(42)
    closes = 150.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.015, size=n_days)))
    return pd.DataFrame({"price_date": dates, "close_price": closes})


def test_xgb_forecaster_30_day_output():
    """forecast_prices must return 30 business days with valid quantile bounds."""
    from src.ml.inference.forecaster import forecast_prices

    price_df = _make_sample_prices(90)
    out = forecast_prices(price_df, periods=30)

    assert len(out) == 30
    assert list(out.columns) == ["ds", "yhat", "yhat_lower", "yhat_upper"]
    assert pd.api.types.is_datetime64_any_dtype(out["ds"])
    assert (out["ds"] > price_df["price_date"].max()).all()

    assert (out["yhat_lower"] > 0).all()
    assert (out["yhat_lower"] <= out["yhat"]).all()
    assert (out["yhat"] <= out["yhat_upper"]).all()


def test_xgb_forecaster_short_series():
    """forecast_prices should handle shorter historical series gracefully."""
    from src.ml.inference.forecaster import forecast_prices

    price_df = _make_sample_prices(20)
    out = forecast_prices(price_df, periods=30)
    assert len(out) == 30
    assert (out["yhat_lower"] <= out["yhat"]).all()
    assert (out["yhat"] <= out["yhat_upper"]).all()
