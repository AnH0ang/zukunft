"""Forecast scores expressed as ordinary Polars aggregations."""

from .base import Metric, custom
from .point import bias, cost, mae, mape, mse, rmse, smape, wape

# Saved forecasters may reference these classes by their original module.
from .probabilistic import CRPS as CRPS
from .probabilistic import Pinball as Pinball
from .probabilistic import coverage, crps, pinball, winkler
from .relative import MASE as MASE
from .relative import RMSSE as RMSSE
from .relative import Skill as Skill
from .relative import mase, rmsse, skill

__all__ = [
    "Metric",
    "custom",
    "mae",
    "mse",
    "rmse",
    "bias",
    "mape",
    "smape",
    "wape",
    "mase",
    "rmsse",
    "pinball",
    "crps",
    "coverage",
    "winkler",
    "cost",
    "skill",
]
