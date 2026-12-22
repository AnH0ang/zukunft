"""Shared season handling and Polars execution for local statistical models."""

from __future__ import annotations

from collections.abc import Sequence
from statistics import NormalDist
from typing import TYPE_CHECKING, ClassVar, Self

import polars as pl
from attrs import Attribute, asdict, evolve, field, filters, frozen
from polars.plugins import register_plugin_function

from ...base import Capabilities
from ...base.batches import history, restrict
from ...base.expressions import PLUGIN_PATH
from ...base.frames import name_tuple, qname
from ...base.frames import quantiles as normalize_quantiles
from ...panel import Length, Panel, steps

if TYPE_CHECKING:
    from ...forecaster.engine import FittedModel
    from ...forecaster.paths import PathSampler
    from ...transforms import TransformStage

Lengths = Length | tuple[Length, ...]
type Durations = dict[str, int | tuple[int, ...]]
type Settings = dict[str, float | str | None | Sequence[float | str]]
_KERNEL_FIELDS = filters.exclude("season", "transforms", "known")


def normalize_lengths(value: Length | Sequence[Length]) -> Lengths:
    """Freeze explicit periods while retaining scalar orders and durations."""
    return value if isinstance(value, (str, int)) else tuple(value)


def positive_integer(_: object, attribute: Attribute[int], value: int) -> None:
    """Require a positive integer order or count, excluding booleans."""
    if type(value) is not int or value < 1:
        raise ValueError(f"{attribute.name} requires a positive integer")


def smoothing_weight(_: object, attribute: Attribute, value: float | None) -> None:
    """Keep specified smoothing weights in the closed unit interval."""
    if value is not None and not 0 <= value <= 1:
        raise ValueError(f"{attribute.name} must be between 0 and 1")


def kernel_expr(name: str, args: list[pl.Expr], settings: Settings) -> pl.Expr:
    """Register a grouped or batched expression for a statistical kernel."""
    batched = name.endswith("_batch")
    return register_plugin_function(
        plugin_path=PLUGIN_PATH,
        args=args,
        function_name=name,
        kwargs=settings,
        returns_scalar=not batched,
        is_elementwise=batched,
    )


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
    def _validate_season(self, _: Attribute, season: Lengths) -> None:
        if isinstance(season, tuple) and not self._multiple_seasons:
            raise ValueError(f"{type(self).__name__} requires an integer season")
        periods = season if isinstance(season, tuple) else (season,)
        if not periods or any(steps(x, x if isinstance(x, str) else "1i") < 1 for x in periods):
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
        changes: Durations = {}
        if isinstance(self.season, str):
            changes["season"] = steps(self.season, freq)
        elif isinstance(self.season, tuple):
            changes["season"] = tuple(steps(value, freq) for value in self.season)
        return changes

    def settings(self) -> Settings:
        """Encode model parameters for the Rust kernel."""
        args = asdict(self, recurse=False, filter=_KERNEL_FIELDS)
        args["kind"] = type(self).__name__
        args["differenced"] = any(getattr(stage, "differenced", False) for stage in self.transforms)
        args["periods"] = list(self.season) if isinstance(self.season, tuple) else [self.season]
        return args

    def fit_frame(
        self, history: pl.DataFrame, keys: Sequence[str], time: str, target: str
    ) -> pl.DataFrame:
        """Fit each series and collect one state row per key."""
        return self.fit_state(history, keys, time, target, None)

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

    def _with_fitted(self, state: pl.DataFrame, keys: Sequence[str]) -> pl.DataFrame:
        if "__deferred_history" not in state:
            return state
        fit = kernel_expr("fit_batch", [pl.col("__deferred_history")], self.settings())
        return state.select(*keys, fit.alias("__fit")).unnest("__fit")

    def predict_grid(self, state: pl.DataFrame, grid: pl.DataFrame, h: int) -> pl.DataFrame:
        """Exploit an already ordered, full-horizon grid with one state per series."""
        args = [pl.col("__state"), pl.repeat(h, pl.len(), dtype=pl.UInt32)]
        result = kernel_expr("predict_batch", args, self.settings())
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
        if state is not None:
            plan = plan.join(
                state.lazy().select(*keys, "__state"), on=keys, how="left", nulls_equal=True
            )
            args.append(pl.col("__state"))
        expr = kernel_expr("fit_model", args, self.settings()).alias("__fit")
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
        native: list[str] = [] if self.batchable else [f"__q_{i}" for i in range(len(levels))]
        if self.batchable:
            args = [pl.col("__state"), pl.col(time).list.len().cast(pl.UInt32)]
            expr = kernel_expr("predict_batch", args, self.settings()).alias("__result")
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
            settings = {**self.settings(), "quantiles": levels}
            expr = kernel_expr("predict_model", args, settings).alias("__result")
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

    def sample_paths(
        self, sampler: PathSampler, fit: FittedModel, base: pl.DataFrame
    ) -> pl.DataFrame:
        """Generate forecast trajectories from the fitted states and sampled errors."""
        from ...transforms import apply_transforms, invert_transforms

        innovations = sampler.innovations(fit, base)
        p, h = sampler.panel, sampler.h
        ids = [*p.keys, p.time]
        panel = restrict(p, fit.keys)
        scaled = fit.panel
        state = fit.data
        if sampler.update:
            scaled = apply_transforms(self.transforms, panel, fit.states)
            training = history(scaled, self.inputs(scaled))
            state = self.update_frame(state, training, p.keys, p.time, p.target)
        if self.transforms:
            future = (
                scaled.extend(h)
                .indexed()
                .filter(pl.col("__step").is_between(1, h))
                .select(*ids, *self.known)
                .collect()
            )
            point = self.predict_frame(state, future, p.keys, p.time)
            base = base.drop("pred").join(point, on=ids, nulls_equal=True)
        offsets = self.propagate(state, innovations, p.keys, p.time, h)
        paths = (
            base.join(offsets, on=ids, nulls_equal=True)
            .with_columns((pl.col("pred") + pl.col("error")).alias("pred"))
            .drop("error")
        )
        return invert_transforms(self.transforms, paths, fit.states, panel)

    def propagate(
        self, state: pl.DataFrame, innovations: pl.DataFrame, keys: Sequence[str], time: str, h: int
    ) -> pl.DataFrame:
        """Propagate innovations through each fitted series over the forecast horizon."""
        settings = {**self.settings(), "horizon": h}
        expr = register_plugin_function(
            plugin_path=PLUGIN_PATH,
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


@frozen(kw_only=True)
class BaseRegression(Statistical):
    """Statistical model that accepts known regressors."""

    known: tuple[str, ...] = field(default=(), converter=name_tuple)
    capabilities: ClassVar[Capabilities] = Statistical.capabilities.replace(known=True)

    _components = True
