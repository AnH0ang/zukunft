"""Forecast the three components of a seasonal-trend decomposition separately."""

from __future__ import annotations

from typing import Self

from attrs import field, frozen, validators

from zukunft import _kernels
from zukunft.models.capabilities import Capabilities
from zukunft.models.statespace.base import integer
from zukunft.models.window import Window, WindowModel

from .base import Statistical
from .components import FittedComponents, component_inputs, fit_components
from .random_walk_with_drift import RandomWalkWithDrift
from .seasonal_average import SeasonalAverage
from .seasonal_naive import SeasonalNaive


@frozen
class STLForecaster(WindowModel):
    """Fit separate statistical models to the STL trend, seasonality and residuals.

    STL uses local regression to estimate the trend and seasonal cycle.
    Subtracting both from the observations gives the residual series.
    The model forecasts each of the three components independently
    and adds the predictions at each future step.

    Component models may declare known regressors. Set transforms on the
    complete model before decomposition. For prediction intervals, use
    ``uncertainty.conformal`` on the combined point forecasts.

    Parameters
    ----------
    season
        Seasonal period in observations, at least two.
    seasonal
        Odd span of the seasonal LOESS smoother, at least three.
    robust
        Downweight outliers using the residuals from the previous pass.
    inner_iter
        Smoothing passes per outer iteration. Defaults to two for robust
        fitting and five otherwise.
    outer_iter
        Robustness iterations. Defaults to 15 for robust fitting and zero
        otherwise.
    forecaster_trend
        Statistical model for the trend. Defaults to RandomWalkWithDrift.
    forecaster_seasonal
        Statistical model for the seasonal component. Defaults to SeasonalNaive
        with the decomposition period.
    forecaster_resid
        Statistical model for the residuals. Defaults to SeasonalAverage
        with the decomposition period.
    transforms
        Reversible stages applied to the original target.

    Returns
    -------
    STLForecaster
        An immutable model specification for a Forecaster.

    References
    ----------
    [Robert B. Cleveland et al. (1990). "STL: A Seasonal-Trend Decomposition Procedure
    Based on Loess"](https://yairmau.com/time-series/seasonality/cleveland-1990-STL.pdf).

    [sktime developers. "STLForecaster" API
    reference](https://www.sktime.net/docs/api-reference/sktimeforecastingtrendstlforecaster/).
    """

    season: int = field(default=2, validator=integer(2))
    seasonal: int = field(default=7, validator=integer(3))
    robust: bool = field(default=False, validator=validators.instance_of(bool))
    inner_iter: int | None = None
    outer_iter: int | None = None
    forecaster_trend: Statistical | None = None
    forecaster_seasonal: Statistical | None = None
    forecaster_resid: Statistical | None = None
    known: tuple[str, ...] = field(init=False, default=())

    def __attrs_post_init__(self) -> None:
        """Check smoother settings and collect the component input roles."""
        if self.seasonal % 2 == 0:
            raise ValueError("seasonal must be odd")
        for name, minimum in (("inner_iter", 1), ("outer_iter", 0)):
            count = getattr(self, name)
            if count is not None and (type(count) is not int or count < minimum):
                raise ValueError(f"{name} requires an integer >= {minimum}")
        object.__setattr__(self, "known", component_inputs(self._models()))

    @property
    def capabilities(self) -> Capabilities:
        """Request point forecasts for the individual components."""
        return super().capabilities.replace(known=bool(self.known), quantiles=False)

    def _models(self) -> tuple[Statistical, Statistical, Statistical]:
        return (
            self.forecaster_trend or RandomWalkWithDrift(),
            self.forecaster_seasonal or SeasonalNaive(season=self.season),
            self.forecaster_resid or SeasonalAverage(season=self.season),
        )

    def bind(self, freq: str) -> Self:
        """Resolve component model durations against the panel frequency."""
        return self.replace(
            **{
                name: model.bind(freq)
                for name in ("forecaster_trend", "forecaster_seasonal", "forecaster_resid")
                if (model := getattr(self, name)) is not None
            }
        )

    def fit_window(self, window: Window, h: int) -> FittedComponents:
        """Decompose one history and fit all three component models."""
        inner = self.inner_iter if self.inner_iter is not None else (2 if self.robust else 5)
        outer = self.outer_iter if self.outer_iter is not None else (15 if self.robust else 0)
        trend, cycle = _kernels.stl_components(
            window.y.tolist(), self.season, self.seasonal, inner, outer
        )
        residual = window.y - trend - cycle
        return fit_components(window, self._models(), (trend, cycle, residual))
