"""Polars feature expressions and reduction scopes."""

from .lagging import lag, lags
from .lagging import lag_names as lag_names
from .lagging import ordered_lag as ordered_lag
from .plan import featurize as featurize
from .recursive import RecursiveFeatures as RecursiveFeatures
from .scaling import rebase as rebase
from .scaling import rolling_scale as rolling_scale
from .scaling import rolling_source as rolling_source
from .scopes import Across as Across
from .scopes import History as History
from .scopes import Scope as Scope
from .scopes import Window as Window
from .scopes import across, history, window
from .scopes import feature_names as feature_names
from .scopes import has_across as has_across
from .scopes import iter_features as iter_features
from .selection import select_relevant as select_relevant
from .time import fourier, holidays
from .time import holiday_dates as holiday_dates

__all__ = ["lag", "lags", "window", "history", "across", "fourier", "holidays"]
