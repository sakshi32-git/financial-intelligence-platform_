"""Machine learning — feature engineering, regression training, XGBoost forecasting, evaluation."""

from src.ml.evaluation.metrics import compute_directional_accuracy, compute_regression_metrics
from src.ml.features.engineering import build_features
from src.ml.inference.forecaster import forecast_prices, forecast_ticker
from src.ml.training.regression import ReturnRegressor, TrainResult

__all__ = [
    "build_features",
    "ReturnRegressor",
    "TrainResult",
    "forecast_prices",
    "forecast_ticker",
    "compute_regression_metrics",
    "compute_directional_accuracy",
]
