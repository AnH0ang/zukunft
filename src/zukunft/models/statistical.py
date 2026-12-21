"""Local statistical models and their grouped Polars expressions."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, fields
from math import isfinite
from pathlib import Path
from statistics import NormalDist
from typing import TYPE_CHECKING, Any, ClassVar, Self

import polars as pl
from polars.plugins import register_plugin_function

from .._utils import Spec, qname
from .._utils import quantiles as normalize_quantiles
from ..base import Capabilities
from ..panel import Length, Panel, steps

if TYPE_CHECKING:
    from .._engine import Leaf
    from .._paths import _PathSampler

__all__ = [
    "HistoricAverage",
    "Naive",
    "RandomWalkWithDrift",
    "SeasonalNaive",
    "WindowAverage",
    "SeasonalWindowAverage",
    "SimpleExponentialSmoothing",
    "SeasonalExponentialSmoothing",
    "Holt",
    "HoltWinters",
    "AutoARIMA",
    "AutoETS",
    "AutoTheta",
    "AutoCES",
    "AutoMFLES",
    "AutoTBATS",
    "ARIMA",
    "AutoRegressive",
    "Theta",
    "Croston",
    "ADIDA",
    "IMAPA",
    "TSB",
    "MSTL",
    "MFLES",
    "TBATS",
    "ARCH",
    "GARCH",
    "Constant",
]


def _kernel(name: str, args: list[pl.Expr], settings: dict[str, Any]) -> pl.Expr:
    batched = name.endswith("_batch")
    return register_plugin_function(
        plugin_path=Path(__file__).resolve().parents[1],
        args=args,
        function_name=name,
        kwargs=settings,
        returns_scalar=not batched,
        is_elementwise=batched,
    )


def _unit_interval(**values: float | None) -> None:
    for name, value in values.items():
        if value is not None and not 0 <= value <= 1:
            raise ValueError(f"{name} must be between 0 and 1")


def _positive_integer(name: str, value: int) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} requires a positive integer")


@dataclass(frozen=True, kw_only=True)
class Statistical(Spec):
    """Specify a local model. The same kernel runs for every group in the panel."""

    season: Length | Sequence[Length] = 1
    transforms: Sequence[Any] = ()
    known: Sequence[str] = field(default=(), init=False)
    capabilities: ClassVar[Capabilities] = Capabilities(
        local=True,
        static=False,
        known=False,
        observed=False,
        quantiles=True,
        sampling=True,
        requires_h=False,
    )

    _split_paths: ClassVar[bool] = True
    _parametric_errors: ClassVar[bool] = True
    _multiple_seasons: ClassVar[bool] = False
    _components: ClassVar[bool] = False
    _supports_batch: ClassVar[bool] = False

    def __post_init__(self) -> None:
        """Validate the model settings and normalize sequences."""
        if not isinstance(self.season, (str, int)):
            if not self._multiple_seasons:
                raise ValueError(f"{type(self).__name__} requires an integer season")
            object.__setattr__(self, "season", tuple(self.season))
        periods = [self.season] if isinstance(self.season, (str, int)) else list(self.season)
        if not periods or any(steps(x, x if isinstance(x, str) else "1i") < 1 for x in periods):
            raise ValueError("season requires positive integer periods")
        if len(set(periods)) != len(periods):
            raise ValueError("season requires distinct periods")
        object.__setattr__(self, "transforms", tuple(self.transforms))
        if isinstance(self.known, str):
            object.__setattr__(self, "known", (self.known,))
        else:
            object.__setattr__(self, "known", tuple(self.known))

    def inputs(self, panel: Panel) -> tuple[str, ...]:
        """Resolve the target and validate the model's known regressors."""
        known = tuple(self.known or ())
        if set(known) - set(panel.known):
            raise ValueError(f"{type(self).__name__} known= must be declared in panel.known")
        return (panel.target, *known)

    def bind(self, freq: str) -> Self:
        """Resolve calendar durations against a panel frequency."""
        changes = self._durations(freq)
        return self.replace(**changes) if changes else self

    def _durations(self, freq: str) -> dict[str, Any]:
        changes: dict[str, Any] = {}
        if isinstance(self.season, str):
            changes["season"] = steps(self.season, freq)
        elif not isinstance(self.season, int):
            changes["season"] = tuple(steps(value, freq) for value in self.season)
        return changes

    def _settings(self) -> dict[str, Any]:
        args = {
            f.name: getattr(self, f.name)
            for f in fields(self)
            if f.name not in ("transforms", "season", "known")
        }
        args["kind"] = type(self).__name__
        args["differenced"] = any(getattr(stage, "differenced", False) for stage in self.transforms)
        args["periods"] = (
            [self.season] if isinstance(self.season, (str, int)) else list(self.season)
        )
        return args

    def fit_frame(
        self, history: pl.DataFrame, keys: Sequence[str], time: str, target: str
    ) -> pl.DataFrame:
        """Fit each series and collect one state row per key."""
        return self._fit(history, keys, time, target, None)

    @property
    def _batchable(self) -> bool:
        # Rust dispatches on the exact model name. Subclasses must opt in explicitly.
        return not self.transforms and vars(type(self)).get("_supports_batch", False)

    def _can_defer_fitted(self) -> bool:
        return False

    def _fit_batches(
        self,
        history: pl.LazyFrame,
        keys: Sequence[str],
        time: str,
        target: str,
        size: int,
        *,
        defer_fitted: bool = False,
    ) -> pl.DataFrame:
        groups = history.group_by(*keys).agg(pl.col(target).cast(pl.Float64).sort_by(time))
        defer = defer_fitted and self._can_defer_fitted()
        settings = {**self._settings(), "defer_fitted": defer}
        expr = _kernel("fit_batch", [pl.col(target)], settings).alias("__fit")
        history_col = [pl.col(target).alias("__deferred_history")] if defer else []
        try:
            parts = [
                batch.select(*keys, expr, *history_col).unnest("__fit")
                for batch in groups.collect_batches(chunk_size=size, maintain_order=False)
            ]
        except pl.exceptions.PolarsError as e:
            raise ValueError(f"{type(self).__name__} fit failed. {e}") from e
        if not parts:
            raise ValueError("A local model needs at least one series")
        return pl.concat(parts).sort(*keys)

    def _with_fitted(self, state: pl.DataFrame, keys: Sequence[str]) -> pl.DataFrame:
        if "__deferred_history" not in state:
            return state
        fit = _kernel("fit_batch", [pl.col("__deferred_history")], self._settings())
        return state.select(*keys, fit.alias("__fit")).unnest("__fit")

    def _predict_grid(self, state: pl.DataFrame, grid: pl.DataFrame, h: int) -> pl.DataFrame:
        """Exploit an already ordered, full-horizon grid with one state per series."""
        args = [pl.col("__state"), pl.repeat(h, pl.len(), dtype=pl.UInt32)]
        result = _kernel("predict_batch", args, self._settings())
        try:
            pred = state.select(result.struct.field("pred")).explode("pred")
        except pl.exceptions.PolarsError as e:
            raise ValueError(f"{type(self).__name__} predict failed. {e}") from e
        return grid.hstack(pred)

    def update_frame(
        self,
        state: pl.DataFrame,
        history: pl.DataFrame,
        keys: Sequence[str],
        time: str,
        target: str,
    ) -> pl.DataFrame:
        """Apply previously fitted parameters to the supplied history."""
        return self._fit(history, keys, time, target, state)

    def _fit(
        self,
        history: pl.DataFrame,
        keys: Sequence[str],
        time: str,
        target: str,
        state: pl.DataFrame | None,
    ) -> pl.DataFrame:
        plan = history.lazy()
        args = [pl.col(c).cast(pl.Float64).sort_by(time) for c in (target, *self.known)]
        if state is not None:
            plan = plan.join(
                state.lazy().select(*keys, "__state"), on=keys, how="left", nulls_equal=True
            )
            args.append(pl.col("__state"))
        expr = _kernel("fit_model", args, self._settings()).alias("__fit")
        try:
            return plan.group_by(*keys).agg(expr).unnest("__fit").sort(*keys).collect()
        except pl.exceptions.PolarsError as e:
            raise ValueError(f"{type(self).__name__} fit failed. {e}") from e

    def predict_frame(
        self,
        state: pl.DataFrame,
        future: pl.DataFrame,
        keys: Sequence[str],
        time: str,
        quantiles: Sequence[float] | None = None,
        *,
        components: bool = False,
    ) -> pl.DataFrame:
        """Forecast at the timestamps of each series in future."""
        if components and not self._components:
            raise ValueError(f"{type(self).__name__} does not expose components")
        levels = list(normalize_quantiles(quantiles))
        if levels:
            state = self._with_fitted(state, keys)
        states = state.lazy().select(*keys, "__state")
        native: list[str] = [] if self._batchable else [f"__q_{i}" for i in range(len(levels))]
        if self._batchable:
            args = [pl.col("__state"), pl.col(time).list.len().cast(pl.UInt32)]
            expr = _kernel("predict_batch", args, self._settings()).alias("__result")
            grouped = (
                future.lazy()
                .group_by(*keys)
                .agg(pl.col(time).sort())
                .join(states, on=keys, how="left", nulls_equal=True)
                .select(*keys, time, expr)
            )
        else:
            args = [
                pl.col("__state"),
                *(pl.col(c).cast(pl.Float64).sort_by(time) for c in self.known),
            ]
            settings = {**self._settings(), "quantiles": levels}
            expr = _kernel("predict_model", args, settings).alias("__result")
            grouped = (
                future.lazy()
                .join(states, on=keys, how="left", nulls_equal=True)
                .group_by(*keys)
                .agg(pl.col(time).sort(), expr)
            )
        plan = grouped.unnest("__result").explode(
            time, "pred", "__sd", "seasonal", "covariates", *native
        )
        if components:
            plan = plan.select(
                *keys,
                time,
                (pl.col("pred") - pl.col("seasonal") - pl.col("covariates")).alias("trend"),
                "seasonal",
                "covariates",
            )
        else:
            plan = plan.select(
                *keys,
                time,
                "pred",
                *[
                    (
                        pl.col(native[i])
                        if native
                        else pl.col("pred") + NormalDist().inv_cdf(q) * pl.col("__sd")
                    ).alias(qname(q))
                    for i, q in enumerate(levels)
                ],
            )
        try:
            return plan.sort(*keys, time).collect()
        except pl.exceptions.PolarsError as e:
            raise ValueError(f"{type(self).__name__} predict failed. {e}") from e

    def _sample_paths(self, sampler: _PathSampler, leaf: Leaf, base: pl.DataFrame) -> pl.DataFrame:
        from .. import _engine
        from ..transforms import apply_transforms, invert_transforms

        innovations = sampler.innovations(leaf, base)
        p, h = sampler.panel, sampler.h
        ids = [*p.keys, p.time]
        panel = _engine.restrict(p, leaf.keys)
        scaled = leaf.panel
        state = leaf.data
        if sampler.update:
            scaled = (
                apply_transforms(self.transforms, panel, leaf.states) if self.transforms else panel
            )
            training = _engine.history(scaled, self.inputs(scaled))
            state = self.update_frame(state, training, p.keys, p.time, p.target)
        if self.transforms:
            future = (
                scaled.extend(h)
                ._indexed()
                .filter(pl.col("__step").is_between(1, h))
                .select(*ids, *self.known)
                .collect()
            )
            point = self.predict_frame(state, future, p.keys, p.time)
            base = base.drop("pred").join(point, on=ids, nulls_equal=True)
        offsets = self._propagate(state, innovations, p.keys, p.time, h)
        paths = (
            base.join(offsets, on=ids, nulls_equal=True)
            .with_columns((pl.col("pred") + pl.col("error")).alias("pred"))
            .drop("error")
        )
        return invert_transforms(self.transforms, paths, leaf.states, panel)

    def _propagate(
        self, state: pl.DataFrame, innovations: pl.DataFrame, keys: Sequence[str], time: str, h: int
    ) -> pl.DataFrame:
        settings = {**self._settings(), "horizon": h}
        expr = register_plugin_function(
            plugin_path=Path(__file__).resolve().parents[1],
            args=[pl.col("__state"), pl.col("error")],
            function_name="propagate",
            kwargs=settings,
        )
        return (
            innovations.lazy()
            .join(state.lazy().select(*keys, "__state"), on=keys, how="left", nulls_equal=True)
            .with_columns(expr.over(keys, order_by=["sample", time]).alias("error"))
            .drop("__state")
            .collect()
        )

    def insample_frame(
        self, state: pl.DataFrame, history: pl.DataFrame, keys: Sequence[str], time: str
    ) -> pl.DataFrame:
        """Return fitted one-step predictions with their original timestamps."""
        state = self._with_fitted(state, keys)
        times = history.lazy().group_by(*keys).agg(pl.col(time).sort())
        return (
            times.join(
                state.lazy().select(*keys, pl.col("fitted").alias("pred")),
                on=keys,
                nulls_equal=True,
            )
            .explode(time, "pred")
            .sort(*keys, time)
            .collect()
        )


@dataclass(frozen=True, kw_only=True)
class _Regression(Statistical):
    known: Sequence[str] = ()
    capabilities: ClassVar[Capabilities] = Statistical.capabilities.replace(known=True)

    _components = True


@dataclass(frozen=True)
class HistoricAverage(Statistical):
    """Forecast the sample mean of each training series.

    Parameters
    ----------
    season
        Panel period. This nonseasonal model ignores the period.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    HistoricAverage
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.HistoricAverage()
    """

    _supports_batch = True


@dataclass(frozen=True)
class Naive(Statistical):
    """Repeat the most recent target observation.

    Parameters
    ----------
    season
        Panel period. This nonseasonal model ignores the period.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    Naive
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.Naive()
    """

    _supports_batch = True


@dataclass(frozen=True)
class RandomWalkWithDrift(Statistical):
    """Extrapolate the last observation with the mean historical increment.

    Parameters
    ----------
    season
        Panel period. This nonseasonal model ignores the period.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    RandomWalkWithDrift
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.RandomWalkWithDrift()
    """

    _supports_batch = True


@dataclass(frozen=True)
class SeasonalNaive(Statistical):
    """Repeat the most recent season.

    Parameters
    ----------
    season
        Cycle length in steps or a duration that divides into whole steps.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    SeasonalNaive
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.SeasonalNaive(season=7)
    """

    _supports_batch = True
    _components = True


@dataclass(frozen=True)
class WindowAverage(Statistical):
    """Average the last window observations.

    Parameters
    ----------
    window
        Number of recent observations to average.
    season
        Panel period. This nonseasonal model ignores the period.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    WindowAverage
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.WindowAverage(window=5)
    """

    window: Length = 1

    _supports_batch = True

    def __post_init__(self) -> None:
        """Check the window length."""
        super().__post_init__()
        if isinstance(self.window, str):
            steps(self.window, self.window)
        else:
            _positive_integer("window", self.window)

    def _durations(self, freq: str) -> dict[str, Any]:
        return {**super()._durations(freq), "window": steps(self.window, freq)}


@dataclass(frozen=True)
class SeasonalWindowAverage(WindowAverage):
    """Average the last window complete seasons by seasonal position.

    Parameters
    ----------
    window
        Number of recent cycles contributing to each seasonal average.
    season
        Cycle length in steps or a duration that divides into whole steps.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    SeasonalWindowAverage
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.SeasonalWindowAverage(window=3, season=7)
    """

    _supports_batch = True
    _components = True


@dataclass(frozen=True)
class SimpleExponentialSmoothing(Statistical):
    """Exponential smoothing with fixed or least-squares estimated alpha.

    Parameters
    ----------
    alpha
        Smoothing weight. None estimates it by minimizing squared error.
    season
        Panel period. This nonseasonal model ignores the period.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    SimpleExponentialSmoothing
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.SimpleExponentialSmoothing(alpha=0.25)
    """

    alpha: float | None = None

    _supports_batch = True

    def __post_init__(self) -> None:
        """Check the level smoothing weight."""
        super().__post_init__()
        _unit_interval(alpha=self.alpha)


@dataclass(frozen=True)
class SeasonalExponentialSmoothing(SimpleExponentialSmoothing):
    """Fit a separate exponential smoother for each seasonal position.

    Parameters
    ----------
    alpha
        Smoothing weight. None estimates it by minimizing squared error.
    season
        Cycle length in steps or a duration that divides into whole steps.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    SeasonalExponentialSmoothing
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.SeasonalExponentialSmoothing(season=12, alpha=0.15)
    """

    _supports_batch = True
    _components = True


@dataclass(frozen=True)
class Holt(SimpleExponentialSmoothing):
    """Estimate a local level and linear trend with optional damping.

    Parameters
    ----------
    alpha
        Level smoothing weight between zero and one.
    beta
        Weight applied to trend innovations.
    phi
        Set a factor for geometric trend damping. None compares damped and
        undamped trends by AICc using the StatsForecast forecast convention.
    initial_level
        Level immediately before the first observation. Set it together with
        initial_trend.
    initial_trend
        Slope before the first observation. Leave both unset to estimate the initial
        state.
    season
        Panel period. This nonseasonal model ignores the period.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    Holt
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.Holt(alpha=0.35, beta=0.1)
    """

    beta: float | None = None
    phi: float | None = None
    initial_level: float | None = field(default=None, kw_only=True)
    initial_trend: float | None = field(default=None, kw_only=True)

    _components = True

    def __post_init__(self) -> None:
        """Check trend smoothing, damping and initial values."""
        super().__post_init__()
        _unit_interval(beta=self.beta, phi=self.phi)
        if (self.initial_level is None) != (self.initial_trend is None):
            raise ValueError("set both initial_level and initial_trend or leave both unset")
        for value in (self.initial_level, self.initial_trend):
            if value is not None and not isfinite(value):
                raise ValueError("initial_level and initial_trend must be finite")


@dataclass(frozen=True)
class HoltWinters(Holt):
    """Estimate a local level, linear trend and seasonal component.

    Parameters
    ----------
    alpha
        Level smoothing weight between zero and one.
    beta
        Weight applied to trend innovations.
    phi
        Set a factor for geometric trend damping. None compares damped and
        undamped trends by AICc using the StatsForecast forecast convention.
    gamma
        Weight applied to seasonal innovations.
    initial_level
        Level immediately before the first observation. Set it together with
        initial_trend.
    initial_trend
        Slope before the first observation. Leave both unset to estimate them.
        Initial seasonal effects are estimated in either case.
    season
        Cycle length in steps or a duration that divides into whole steps.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    HoltWinters
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.HoltWinters(season=12)
    """

    gamma: float | None = None

    def __post_init__(self) -> None:
        """Check the seasonal smoothing weight."""
        super().__post_init__()
        _unit_interval(gamma=self.gamma)


@dataclass(frozen=True)
class AutoETS(Statistical):
    """Select an exponential smoothing state-space model by AICc.

    Parameters
    ----------
    model
        ETS error, trend and seasonal specification. ZZZ searches candidates.
    season
        Cycle length in steps or a duration that divides into whole steps.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    AutoETS
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.AutoETS(season=7)
    """

    model: str = "ZZZ"

    _components = True


@dataclass(frozen=True)
class ARIMA(_Regression):
    """Fit an ARIMA(p, d, q) model with optional seasonal terms and regressors.

    Parameters
    ----------
    order
        Three orders for autoregression, differencing and moving average.
    seasonal_order
        The three seasonal orders, using the period given by season.
    method
        The default ``"css-ml"`` uses conditional sums of squares and the
        StatsForecast likelihood convention. Choose ``"ml"`` for a Gaussian
        maximum likelihood fit on differenced observations and the maximum
        likelihood innovation variance used by statsmodels.
    season
        Cycle length in steps or a duration that divides into whole steps.
    transforms
        Stages applied to the history before fitting.
    known
        Names of numeric regressors available throughout the forecast horizon.

    Returns
    -------
    ARIMA
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.ARIMA(order=(1, 1, 1))
    """

    order: tuple[int, int, int] = (0, 0, 0)
    seasonal_order: tuple[int, int, int] = (0, 0, 0)
    method: str = field(default="css-ml", kw_only=True)

    def __post_init__(self) -> None:
        """Validate the estimation method and normalize the orders."""
        super().__post_init__()
        if self.method not in ("css-ml", "ml"):
            raise ValueError("ARIMA method must be css-ml or ml")
        for name in ("order", "seasonal_order"):
            values = tuple(getattr(self, name))
            if len(values) != 3 or any(type(x) is not int or x < 0 for x in values):
                raise ValueError(f"{name} requires three non-negative integers")
            object.__setattr__(self, name, values)
        if any(self.seasonal_order) and self.season == 1:
            raise ValueError("ARIMA requires season > 1 with a seasonal order")


@dataclass(frozen=True)
class AutoARIMA(_Regression):
    """Select seasonal ARIMA orders through a stepwise search.

    Parameters
    ----------
    max_models
        Limit on the number of candidate models in the order search.
    season
        Cycle length in steps or a duration that divides into whole steps.
    transforms
        Stages applied to the history before fitting.
    known
        Names of numeric regressors available throughout the forecast horizon.

    Returns
    -------
    AutoARIMA
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.AutoARIMA(season=7, known=["price"])
    """

    max_models: int = 94

    def __post_init__(self) -> None:
        """Check the model search limit."""
        super().__post_init__()
        _positive_integer("max_models", self.max_models)


@dataclass(frozen=True)
class AutoRegressive(_Regression):
    """Fit an autoregression using all lags up to an order or explicit lag indices.

    Parameters
    ----------
    lags
        Maximum lag or a sequence of individual lag lengths.
    season
        Panel period. This nonseasonal model ignores the period.
    transforms
        Stages applied to the history before fitting.
    known
        Names of numeric regressors available throughout the forecast horizon.

    Returns
    -------
    AutoRegressive
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.AutoRegressive(lags=[1, 7, 14])
    """

    lags: Length | Sequence[Length] = 1

    def __post_init__(self) -> None:
        """Validate the model settings and normalize sequences."""
        super().__post_init__()
        if isinstance(self.lags, str):
            steps(self.lags, self.lags)
        elif isinstance(self.lags, int):
            if self.lags < 1:
                raise ValueError("lags must be positive")
        else:
            values = tuple(self.lags)
            if (
                not values
                or any(steps(x, x if isinstance(x, str) else "1i") < 1 for x in values)
                or len(values) != len(set(values))
            ):
                raise ValueError("lags requires distinct positive integers")
            object.__setattr__(self, "lags", values)

    def _durations(self, freq: str) -> dict[str, Any]:
        changes = super()._durations(freq)
        if isinstance(self.lags, (str, int)):
            changes["lags"] = steps(self.lags, freq)
        else:
            changes["lags"] = tuple(steps(k, freq) for k in self.lags)
        return changes

    def _settings(self) -> dict[str, Any]:
        args = super()._settings()
        if isinstance(self.lags, int):
            args["lags"] = list(range(1, self.lags + 1))
        return args


@dataclass(frozen=True)
class Theta(Statistical):
    """Combine the trend and smoothed theta lines.

    Parameters
    ----------
    method
        Choose standard, optimized, dynamic or dynamic_optimized.
    season
        Cycle length in steps or a duration that divides into whole steps.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    Theta
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.Theta(method="dynamic")
    """

    method: str = "standard"

    def __post_init__(self) -> None:
        """Check the theta method."""
        super().__post_init__()
        if self.method not in ("standard", "optimized", "dynamic", "dynamic_optimized"):
            raise ValueError(
                "Theta method must be standard, optimized, dynamic or dynamic_optimized"
            )


@dataclass(frozen=True)
class AutoTheta(Statistical):
    """Select the theta variant with the smallest one-step error.

    Parameters
    ----------
    season
        Cycle length in steps or a duration that divides into whole steps.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    AutoTheta
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.AutoTheta(season=12)
    """


@dataclass(frozen=True)
class Croston(Statistical):
    """Smooth nonzero demand sizes and inter-arrival times separately.

    Parameters
    ----------
    method
        Choose classic, optimized or sba for bias correction.
    alpha
        Size and interval smoothing weight for classic and SBA estimates.
    season
        Panel period. This nonseasonal model ignores the period.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    Croston
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.Croston(method="sba")
    """

    method: str = "classic"
    alpha: float = 0.1

    _supports_batch = True

    def __post_init__(self) -> None:
        """Check the smoothing weight and method."""
        super().__post_init__()
        _unit_interval(alpha=self.alpha)
        if self.method not in ("classic", "optimized", "sba"):
            raise ValueError("Croston method must be classic, optimized or sba")

    def _can_defer_fitted(self) -> bool:
        return self.method == "optimized"


@dataclass(frozen=True)
class ADIDA(Statistical):
    """Aggregate intermittent demand into buckets before smoothing.

    Parameters
    ----------
    season
        Panel period. This nonseasonal model ignores the period.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    ADIDA
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.ADIDA()
    """


@dataclass(frozen=True)
class IMAPA(Statistical):
    """Average intermittent demand forecasts over multiple aggregation levels.

    Parameters
    ----------
    season
        Panel period. This nonseasonal model ignores the period.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    IMAPA
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.IMAPA()
    """


@dataclass(frozen=True)
class TSB(Statistical):
    """Smooth demand size and the probability of occurrence.

    Parameters
    ----------
    alpha_d
        Weight for the latest nonzero demand size.
    alpha_p
        Weight for the latest indicator of positive demand.
    season
        Panel period. This nonseasonal model ignores the period.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    TSB
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.TSB(alpha_d=0.2, alpha_p=0.1)
    """

    alpha_d: float = 0.1
    alpha_p: float = 0.1

    _supports_batch = True

    def __post_init__(self) -> None:
        """Check demand and probability smoothing weights."""
        super().__post_init__()
        _unit_interval(alpha_d=self.alpha_d, alpha_p=self.alpha_p)

    def _settings(self) -> dict[str, Any]:
        args = super()._settings()
        args["alpha"] = args.pop("alpha_d")
        args["beta"] = args.pop("alpha_p")
        return args


@dataclass(frozen=True)
class AutoCES(Statistical):
    """Select a complex exponential smoother for the observed series.

    Parameters
    ----------
    season
        Cycle length in steps or a duration that divides into whole steps.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    AutoCES
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.AutoCES(season=4)
    """

    _components = True


@dataclass(frozen=True)
class MSTL(Statistical):
    """Decompose multiple seasonal cycles by LOESS and forecast the adjusted series.

    Parameters
    ----------
    season
        One period or a list of distinct periods, in steps or durations.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    MSTL
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.MSTL(season=[24, 168])
    """

    _components = True
    _multiple_seasons = True


@dataclass(frozen=True)
class MFLES(Statistical):
    """Boost trend, seasonality and residual smoothers in multiple rounds.

    Parameters
    ----------
    max_rounds
        Maximum number of boosting rounds.
    season
        One period or a list of distinct periods, in steps or durations.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    MFLES
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.MFLES(season=[7, 30], max_rounds=20)
    """

    max_rounds: int = 50

    _components = True
    _multiple_seasons = True

    def __post_init__(self) -> None:
        """Check the number of rounds."""
        super().__post_init__()
        _positive_integer("max_rounds", self.max_rounds)


@dataclass(frozen=True)
class AutoMFLES(MFLES):
    """Choose the boosting configuration on a temporal validation window.

    Parameters
    ----------
    max_rounds
        Maximum number of boosting rounds.
    test_size
        Number of observations per validation window in the automatic search.
    season
        One period or a list of distinct periods, in steps or durations.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    AutoMFLES
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.AutoMFLES(season=[7, 30])
    """

    test_size: int = 6

    def __post_init__(self) -> None:
        """Check the validation horizon."""
        super().__post_init__()
        _positive_integer("test_size", self.test_size)

    def _settings(self) -> dict[str, Any]:
        args = super()._settings()
        args["horizon"] = args.pop("test_size")
        return args


@dataclass(frozen=True)
class TBATS(Statistical):
    """Fit trigonometric seasonality with an exponential smoothing state space.

    Parameters
    ----------
    season
        One period or a list of distinct periods, in steps or durations.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    TBATS
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.TBATS(season=[7, 365])
    """

    _components = True
    _multiple_seasons = True


@dataclass(frozen=True)
class AutoTBATS(TBATS):
    """Search the Box-Cox, trend and damping options of TBATS.

    Parameters
    ----------
    season
        One period or a list of distinct periods, in steps or durations.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    AutoTBATS
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.AutoTBATS(season=[24, 168])
    """


@dataclass(frozen=True)
class ARCH(Statistical):
    """Model conditional variance with lagged squared innovations.

    Point forecasts are a simulated path, with an independent random stream
    restarted at seed 1 for each series. Following StatsForecast, each shock
    uses the conditional standard deviation and the native Gaussian interval
    uses the conditional variance as its multiplier.

    Parameters
    ----------
    p
        Number of past squared innovations in the variance recursion.
    season
        Panel period. This nonseasonal model ignores the period.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    ARCH
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.ARCH(p=2)
    """

    p: int = 1

    def __post_init__(self) -> None:
        """Check the ARCH order."""
        super().__post_init__()
        _positive_integer("p", self.p)

    def _settings(self) -> dict[str, Any]:
        args = super()._settings()
        args["order"] = [self.p, 0, args.get("q", 0)]
        return args


@dataclass(frozen=True)
class GARCH(ARCH):
    """Model conditional variance with lagged squared innovations and variances.

    Point forecasts are a simulated path, with an independent random stream
    restarted at seed 1 for each series. Following StatsForecast, each shock
    uses the conditional standard deviation and the native Gaussian interval
    uses the conditional variance as its multiplier.

    Parameters
    ----------
    p
        Number of past squared innovations in the variance recursion.
    q
        Number of past conditional variances in the recursion.
    season
        Panel period. This nonseasonal model ignores the period.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    GARCH
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.GARCH(p=1, q=1)
    """

    q: int = 1

    def __post_init__(self) -> None:
        """Check the GARCH order."""
        super().__post_init__()
        if type(self.q) is not int or self.q < 0:
            raise ValueError("q requires a non-negative integer")


@dataclass(frozen=True)
class Constant(Statistical):
    """Return one fixed value, including null, for every step.

    Parameters
    ----------
    value
        Number to return for each horizon step. Use None for null predictions.
    season
        Panel period. This nonseasonal model ignores the period.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    Constant
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.Constant(0.0)
    """

    value: float | None = 0.0

    _supports_batch = True

    def __post_init__(self) -> None:
        """Check the forecast value."""
        super().__post_init__()
        if self.value is not None and not isfinite(self.value):
            raise ValueError("Constant requires a finite value or None")

    def _sample_paths(self, sampler: _PathSampler, leaf: Leaf, base: pl.DataFrame) -> pl.DataFrame:
        samples = pl.int_range(sampler.n, dtype=pl.UInt32, eager=True).alias("sample")
        return base.join(samples.to_frame(), how="cross")
