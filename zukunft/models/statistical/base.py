"""Local statistical models with one fitted state per series."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, ClassVar, Self

import polars as pl
from attrs import Attribute, asdict, evolve, field, filters, frozen

from zukunft.frames import name_tuple
from zukunft.frames import quantiles as normalize_quantiles
from zukunft.models.capabilities import Capabilities
from zukunft.panel import Panel, step_distance

from . import simulation
from .kernels import Settings, forecast_plan, kernel_expr
from .parameters import Durations, Lengths, normalize_lengths, period_size, resolve_lengths

if TYPE_CHECKING:
    from zukunft.forecaster.engine import FittedModel
    from zukunft.transforms import TransformStage
    from zukunft.uncertainty.sampling import PathSampler

_KERNEL_FIELDS = filters.exclude("season", "transforms", "known", "_freq")


@frozen(kw_only=True)
class Statistical:
    """Specify a local model. The same kernel runs for every group in the panel."""

    season: Lengths = field(default=1, converter=normalize_lengths)
    transforms: tuple[TransformStage, ...] = field(default=(), converter=tuple)
    known: tuple[str, ...] = field(default=(), init=False)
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

    def replace(self, **changes: object) -> Self:
        """Return the same statistical model with updated parameters."""
        return evolve(self, **changes)

    @season.validator
    def _validate_season(self, _: Attribute[Lengths], season: Lengths) -> None:
        if isinstance(season, tuple) and not self._multiple_seasons:
            raise ValueError(f"{type(self).__name__} requires an integer season")
        periods = season if isinstance(season, tuple) else (season,)
        if not periods or any(period_size(period) < 1 for period in periods):
            raise ValueError("season requires positive integer periods")
        if len(set(periods)) != len(periods):
            raise ValueError("season requires distinct periods")

    def inputs(self, panel: Panel) -> tuple[str, ...]:
        """Resolve the target and validate the model's known regressors."""
        if set(self.known) - set(panel.known):
            raise ValueError(f"{type(self).__name__} known= must be declared in panel.known")
        return (panel.target, *self.known)

    def bind(self, freq: str) -> Self:
        """Resolve calendar durations against a panel frequency."""
        changes = self.durations(freq)
        return self.replace(**changes) if changes else self

    def durations(self, freq: str) -> Durations:
        """Resolve seasonal durations to integer steps at the panel frequency."""
        if isinstance(self.season, int):
            return {}
        return {"season": resolve_lengths(self.season, freq)}

    def settings(self) -> Settings:
        """Encode model parameters for the Rust kernel."""
        args = asdict(self, recurse=False, filter=_KERNEL_FIELDS)
        args["kind"] = type(self).__name__
        args["differenced"] = any(getattr(stage, "differenced", False) for stage in self.transforms)
        args["periods"] = list(self.season) if isinstance(self.season, tuple) else [self.season]
        return args

    @property
    def batchable(self) -> bool:
        """Whether this model can fit many series in a single kernel call."""
        # Rust dispatches on the exact model name. Subclasses must opt in explicitly.
        return not self.transforms and vars(type(self)).get("_supports_batch", False)

    def can_defer_fitted(self) -> bool:
        """Whether the kernel can postpone computing fitted values."""
        return False

    def fit_batches(
        self,
        history: pl.LazyFrame,
        keys: Sequence[str],
        time: str,
        target: str,
        size: int,
        *,
        defer_fitted: bool = False,
    ) -> pl.DataFrame:
        """Train groups of series in batches of the specified size."""
        groups = history.group_by(*keys).agg(pl.col(target).cast(pl.Float64).sort_by(time))
        defer = defer_fitted and self.can_defer_fitted()
        settings = {**self.settings(), "defer_fitted": defer}
        expr = kernel_expr("fit_batch", [pl.col(target)], settings).alias("__fit")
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

    def fit_frame(
        self, history: pl.DataFrame, keys: Sequence[str], time: str, target: str
    ) -> pl.DataFrame:
        """Fit each series and collect one state row per key."""
        return self.fit_state(history, keys, time, target, None)

    def update_frame(
        self,
        state: pl.DataFrame,
        history: pl.DataFrame,
        keys: Sequence[str],
        time: str,
        target: str,
    ) -> pl.DataFrame:
        """Apply previously fitted parameters to the supplied history."""
        return self.fit_state(history, keys, time, target, state)

    def fit_state(
        self,
        history: pl.DataFrame,
        keys: Sequence[str],
        time: str,
        target: str,
        state: pl.DataFrame | None,
    ) -> pl.DataFrame:
        """Fit or update one kernel state per series."""
        plan = history.lazy()
        args = [pl.col(c).cast(pl.Float64).sort_by(time) for c in (target, *self.known)]
        freq = self._freq if isinstance(self, BaseTrend) else None
        origin = pl.col(time).min()
        if state is not None:
            columns = ["__state"]
            if freq is not None:
                # Sliding windows can discard a different prefix for each series.
                columns.append("__origin")
                start = pl.col("__origin")
                args.append(step_distance(start, pl.col(time), freq, history.schema[time]))
                origin = pl.coalesce(start.first(), origin)
            plan = plan.join(
                state.lazy().select(*keys, *columns), on=keys, how="left", nulls_equal=True
            )
            args.append(pl.col("__state"))
        expr = kernel_expr("fit_model", args, self.settings()).alias("__fit")
        extra = [origin.alias("__origin")] if freq is not None else []
        try:
            return plan.group_by(*keys).agg(expr, *extra).unnest("__fit").sort(*keys).collect()
        except pl.exceptions.PolarsError as e:
            raise ValueError(f"{type(self).__name__} fit failed. {e}") from e

    def _with_fitted(self, state: pl.DataFrame, keys: Sequence[str]) -> pl.DataFrame:
        if "__deferred_history" not in state:
            return state
        fit = kernel_expr("fit_batch", [pl.col("__deferred_history")], self.settings())
        return state.select(*keys, fit.alias("__fit")).unnest("__fit")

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

    def predict_grid(self, state: pl.DataFrame, grid: pl.DataFrame, h: int) -> pl.DataFrame:
        """Exploit an already ordered, full-horizon grid with one state per series."""
        args = [pl.col("__state"), pl.repeat(h, pl.len(), dtype=pl.UInt32)]
        result = kernel_expr("predict_batch", args, self.settings())
        try:
            pred = state.select(result.struct.field("pred")).explode("pred")
        except pl.exceptions.PolarsError as e:
            raise ValueError(f"{type(self).__name__} predict failed. {e}") from e
        return grid.hstack(pred)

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
        levels = normalize_quantiles(quantiles)
        if levels:
            state = self._with_fitted(state, keys)
        plan = forecast_plan(self, state, future, keys, time, levels, components)
        try:
            return plan.sort(*keys, time).collect()
        except pl.exceptions.PolarsError as e:
            raise ValueError(f"{type(self).__name__} predict failed. {e}") from e

    def sample_paths(
        self, sampler: PathSampler, fit: FittedModel, base: pl.DataFrame
    ) -> pl.DataFrame:
        """Generate forecast trajectories from the fitted states and sampled errors."""
        return simulation.sample_paths(self, sampler, fit, base)

    def propagate(
        self, state: pl.DataFrame, innovations: pl.DataFrame, keys: Sequence[str], time: str, h: int
    ) -> pl.DataFrame:
        """Propagate innovations through each fitted series over the forecast horizon."""
        return simulation.propagate(self.settings(), state, innovations, keys, time, h)


@frozen(kw_only=True)
class BaseRegression(Statistical):
    """Statistical model that accepts known regressors."""

    known: tuple[str, ...] = field(default=(), converter=name_tuple)
    capabilities: ClassVar[Capabilities] = Statistical.capabilities.replace(known=True)

    _components = True


@frozen(kw_only=True)
class BaseTrend(BaseRegression):
    """Keep the original time index when reusing fitted trend coefficients."""

    _freq: str | None = field(default=None, init=False, repr=False)

    def bind(self, freq: str) -> Self:
        """Record the panel frequency for time offsets on subsequent updates."""
        bound = self.replace(**self.durations(freq))
        object.__setattr__(bound, "_freq", freq)
        return bound
