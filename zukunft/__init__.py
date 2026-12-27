"""Forecasting on Polars panels."""

from importlib.metadata import PackageNotFoundError, version

from . import (
    adjustments,
    datasets,
    metrics,
    models,
    outliers,
    plots,
    preprocessing,
    scenarios,
    spaces,
    splits,
    testing,
    transforms,
    ts,
    uncertainty,
)
from . import base as base
from .evaluation import backtest, combine, evaluate, override, select, weights, with_actual
from .features import across, fourier, history, holidays, lag, lags, window
from .features.weights import recency
from .forecaster import Fitted, Forecaster, explain, load
from .hierarchy import Hierarchy
from .metrics import Metric
from .models.capabilities import Capabilities
from .models.contracts import Batch, GlobalModel, LocalModel
from .panel import Panel, Roles
from .tuning import Routed, Tuned, objective, tune
from .uncertainty import interval

try:
    __version__ = version("zukunft")
except PackageNotFoundError:
    __version__ = "0.2.2"  # x-release-please-version

__all__ = [
    "Batch",
    "Capabilities",
    "Fitted",
    "Forecaster",
    "GlobalModel",
    "Hierarchy",
    "LocalModel",
    "Metric",
    "Panel",
    "Roles",
    "Routed",
    "Tuned",
    "across",
    "adjustments",
    "backtest",
    "combine",
    "datasets",
    "evaluate",
    "explain",
    "fourier",
    "history",
    "holidays",
    "interval",
    "lag",
    "lags",
    "load",
    "metrics",
    "models",
    "objective",
    "outliers",
    "override",
    "plots",
    "preprocessing",
    "recency",
    "scenarios",
    "select",
    "spaces",
    "splits",
    "testing",
    "transforms",
    "ts",
    "tune",
    "uncertainty",
    "weights",
    "window",
    "with_actual",
]
