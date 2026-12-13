"""Inference wrappers for trained ML models."""

from src.ml.inference.forecaster import forecast_prices, forecast_ticker

__all__ = ["forecast_prices", "forecast_ticker"]
