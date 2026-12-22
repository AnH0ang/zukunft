"""Altair charts for zukunft panels, fitted models and result frames.

Use where to filter data, by to choose grouping columns, n to limit series and
worst to rank them by a metric or by MAE when set to True.
"""

from .diagnostics import accuracy, calibration, importance, leaderboard, residuals
from .forecasts import backtest, forecast, hierarchy, paths, scenarios, sweep
from .observations import acf, decomposition, seasonal, series
from .quality import demand_classes, gaps, outliers

__all__ = [
    "series",
    "seasonal",
    "decomposition",
    "acf",
    "demand_classes",
    "gaps",
    "importance",
    "residuals",
    "backtest",
    "accuracy",
    "leaderboard",
    "calibration",
    "forecast",
    "paths",
    "scenarios",
    "sweep",
    "hierarchy",
    "outliers",
]
