"""Shared season handling and Polars execution for local statistical models."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, fields
from statistics import NormalDist
from typing import TYPE_CHECKING, Any, ClassVar, Self

import polars as pl
from polars.plugins import register_plugin_function

from ..._expressions import PLUGIN_PATH
from ..._utils import Spec, qname
from ..._utils import quantiles as normalize_quantiles
from ...base import Capabilities
from ...panel import Length, Panel, steps

if TYPE_CHECKING:
    from ..._engine import Leaf
    from ..._paths import _PathSampler


def _kernel(name: str, args: list[pl.Expr], settings: dict[str, Any]) -> pl.Expr:
    batched = name.endswith("_batch")
    return register_plugin_function(
        plugin_path=PLUGIN_PATH,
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
        from ... import _engine
        from ...transforms import apply_transforms, invert_transforms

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


@dataclass(frozen=True, kw_only=True)
class _Regression(Statistical):
    known: Sequence[str] = ()
    capabilities: ClassVar[Capabilities] = Statistical.capabilities.replace(known=True)

    _components = True
