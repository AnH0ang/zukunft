"""Backtesting, scoring, and frame-level forecast operations."""

from .backtesting import backtest, with_actual
from .backtesting import iter_folds as iter_folds
from .combinations import combine, override
from .scores import evaluate, select, weights
from .scores import with_static as with_static

__all__ = ["backtest", "evaluate", "select", "with_actual", "weights", "combine", "override"]
