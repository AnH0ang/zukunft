"""Multiple aggregation prediction algorithm for regular time series."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import polars as pl
from attrs import field, frozen, validators

from zukunft import _kernels
from zukunft.models.capabilities import Capabilities
from zukunft.models.window import Window, WindowModel

from .base import Statistical
from .forecast_known_values import ForecastKnownValues
from .holt import Holt
from .parameters import positive_integer
from .simple_exponential_smoothing import SimpleExponentialSmoothing


@frozen(eq=False)
class _Level:
    width: int
    model: Statistical
    state: pl.DataFrame
    cycle: np.ndarray
    fitted: np.ndarray

    def predict(self, h: int, multiplicative: bool) -> np.ndarray:
        """Forecast enough aggregate periods to cover the original horizon."""
        count = (h + self.width - 1) // self.width
        start = len(self.fitted)
        grid = pl.DataFrame({"id": 0, "t": range(start, start + count)})
        trend = self.model.predict_frame(self.state, grid, ["id"], "t")["pred"].to_numpy()
        season = np.resize(self.cycle, count)
        return trend * season if multiplicative else trend + season


@frozen(eq=False)
class _Combined:
    spec: MAPA
    levels: tuple[_Level, ...]
    offset: float
    n: int

    def _combine(self, predictions: list[np.ndarray], length: int, future: bool) -> np.ndarray:
        expanded = []
        for fit, values in zip(self.levels, predictions, strict=True):
            if self.spec.agg_method == "sum":
                values = values / fit.width
            rows = np.repeat(values, fit.width)
            if future:
                rows = rows[:length]
            else:
                # The oldest incomplete block was omitted when fitting this level.
                rows = np.pad(rows, (length - len(rows), 0), constant_values=np.nan)
            expanded.append(rows)
        if self.spec.forecast_combine == "median":
            combined = np.median(expanded, axis=0)
        else:
            combined = np.average(expanded, axis=0, weights=self.spec.weights)
        return combined - self.offset

    def forecast(
        self, dates: pl.Series, x: np.ndarray | None, quantiles: Sequence[float]
    ) -> dict[str, np.ndarray]:
        """Restore seasonality at each resolution and combine in original units."""
        if quantiles:
            raise ValueError("MAPA requires conformal uncertainty for forecast intervals")
        multiplicative = self.spec.decompose_type == "multiplicative"
        predictions = [fit.predict(len(dates), multiplicative) for fit in self.levels]
        return {"pred": self._combine(predictions, len(dates), True)}

    def insample(self) -> np.ndarray:
        """Align each fitted block with its original training dates."""
        return self._combine([fit.fitted for fit in self.levels], self.n, False)


@frozen
class MAPA(WindowModel):
    """Combine forecasts across multiple temporal aggregation levels.

    For each block size, MAPA fits a model to the means or sums of
    non-overlapping blocks ending at the cutoff. When blocks divide a
    season into two or more equal parts and two cycles are available,
    it removes seasonality with STL and restores the latest cycle after
    forecasting. It expands each forecast to the original frequency before
    combining levels. Use conformal uncertainty for prediction intervals.

    Parameters
    ----------
    season
        Seasonal period in original steps. One disables seasonality.
    aggregation_levels
        Distinct positive block sizes. The default uses 1, 2 and 4 steps.
    base_forecaster
        A nonseasonal statistical kernel without regressors or transforms.
        By default, fit Holt's trend at each level, using simple exponential
        smoothing for fewer than seven blocks.
    agg_method
        Use "mean" or "sum". Divide sum forecasts by the block size.
    decompose_type
        Use "additive" STL or "multiplicative" STL on log observations.
        A series containing nonpositive values is shifted before taking logs
        and shifted back after prediction. At least one value must be positive.
    forecast_combine
        Use "mean", "median" or "weighted_mean".
    weights
        Nonnegative weights in aggregation level order for "weighted_mean".
    transforms
        Reversible target transforms applied before aggregation.

    Returns
    -------
    MAPA
        An immutable model specification for a Forecaster.

    References
    ----------
    [Nikolaos Kourentzes et al. (2014). "Improving forecasting by estimating time series
    structural components across
    multiple frequencies"](https://doi.org/10.1016/j.ijforecast.2013.09.006).
    """

    season: int = field(default=6, validator=positive_integer)
    aggregation_levels: tuple[int, ...] = field(default=(1, 2, 4), converter=tuple)
    base_forecaster: Statistical | None = None
    agg_method: str = field(default="mean", validator=validators.in_(("mean", "sum")))
    decompose_type: str = field(
        default="multiplicative", validator=validators.in_(("additive", "multiplicative"))
    )
    forecast_combine: str = field(
        default="mean", validator=validators.in_(("mean", "median", "weighted_mean"))
    )
    weights: tuple[float, ...] | None = field(
        default=None, converter=lambda x: None if x is None else tuple(x)
    )

    @property
    def capabilities(self) -> Capabilities:
        """Advertise local point forecasts at any horizon."""
        return super().capabilities.replace(known=False, quantiles=False)

    def __attrs_post_init__(self) -> None:
        """Validate aggregation levels, weights and the model for each level."""
        levels = self.aggregation_levels
        if (
            not levels
            or any(type(k) is not int or k < 1 for k in levels)
            or len(levels) != len(set(levels))
        ):
            raise ValueError("aggregation_levels must be distinct positive integers")
        if self.known:
            raise ValueError("MAPA does not support known regressors")
        base = self.base_forecaster
        if base is not None and (
            not isinstance(base, Statistical)
            or isinstance(base, ForecastKnownValues)
            or base.transforms
            or base.known
            or base.season != 1
        ):
            raise ValueError(
                "MAPA needs a nonseasonal statistical kernel without transforms or regressors"
            )
        if self.weights is not None:
            if self.forecast_combine != "weighted_mean":
                raise ValueError("MAPA weights require forecast_combine='weighted_mean'")
            weights = np.asarray(self.weights)
            if (
                len(weights) != len(levels)
                or not np.isfinite(weights).all()
                or (weights < 0).any()
                or not (weights > 0).any()
            ):
                raise ValueError(
                    "Provide one finite nonnegative weight per level and a positive total"
                )

    def _fit_level(self, y: np.ndarray, width: int) -> _Level:
        # Keep the most recent observations in every temporal aggregation.
        blocks = y[len(y) % width :].reshape(-1, width)
        series = blocks.mean(axis=1) if self.agg_method == "mean" else blocks.sum(axis=1)
        mult = self.decompose_type == "multiplicative"
        period, remainder = divmod(self.season, width)
        if not remainder and period > 1 and len(series) >= 2 * period:
            values = np.log(series) if mult else series
            seasonal = np.asarray(_kernels.stl_seasonal(values.tolist(), period, 5, 0))
            if mult:
                seasonal = np.exp(seasonal)
        else:
            period = 1
            seasonal = np.full(len(series), 1.0 if mult else 0.0)
        adjusted = series / seasonal if mult else series - seasonal
        model = self.base_forecaster
        if model is None:
            model = Holt() if len(series) >= 7 else SimpleExponentialSmoothing()
        model = model.bind("1i")
        history = pl.DataFrame({"id": 0, "t": range(len(series)), "y": adjusted})
        state = model.fit_frame(history, ["id"], "t", "y")
        trend = model.insample_frame(state, history, ["id"], "t")["pred"].to_numpy()
        fitted = trend * seasonal if mult else trend + seasonal
        return _Level(width, model, state, seasonal[-period:], fitted)

    def fit_window(self, window: Window, h: int) -> _Combined:
        """Fit one independent statistical model per aggregation level."""
        y = window.y
        if len(y) < max(self.aggregation_levels):
            raise ValueError("MAPA needs at least one full block at every level")
        offset = 0.0
        if self.decompose_type == "multiplicative" and y.min() <= 0:
            positive = y[y > 0]
            if not len(positive):
                raise ValueError("Multiplicative MAPA needs at least one positive observation")
            offset = float(positive.min() / 2 - y.min())
            y = y + offset
        levels = tuple(self._fit_level(y, width) for width in self.aggregation_levels)
        return _Combined(self, levels, offset, len(y))
