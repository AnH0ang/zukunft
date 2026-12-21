"""Shared configuration, training and prediction for tabular forecasts."""

from __future__ import annotations

import copy
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, ClassVar, Self

import numpy as np
import polars as pl

from ...base import Capabilities
from ...features import (
    feature_names,
    featurize,
    rebase,
    select_relevant,
)
from ...panel import Panel, steps
from ._estimators import Encoder, fit_estimator, validate
from ._fitted import _EstimatorSet, _Fitted
from ._frames import _clean, _groups, _positive

if TYPE_CHECKING:
    from ..._engine import Leaf
    from ..._paths import _PathSampler


@dataclass(frozen=True)
class Tabular:
    """Common options for a global regressor."""

    estimator: Any
    features: Sequence[Any] = field(default=(), kw_only=True)
    transforms: Sequence[Any] = field(default=(), kw_only=True)
    by: Sequence[str] | None = field(default=None, kw_only=True)
    min_series: int = field(default=1, kw_only=True)
    history: int | str | None = field(default=None, kw_only=True)
    exclude: Sequence[str] = field(default=(), kw_only=True)
    dropna: bool = field(default=True, kw_only=True)
    weight: pl.Expr | None = field(default=None, kw_only=True)
    early_stopping: Any = field(default=None, kw_only=True)
    refit_full: bool = field(default=True, kw_only=True)
    monotone: Mapping[str, int] | None = field(default=None, kw_only=True)
    fit_kwargs: Mapping[str, Any] | None = field(default=None, kw_only=True)
    dtype: Any = field(default=np.float32, kw_only=True)
    _input_schema: tuple[Any, ...] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    _capabilities: ClassVar[Capabilities] = Capabilities()
    _column_major: ClassVar[bool] = False
    _history_only: ClassVar[bool] = False
    _split_paths: ClassVar[bool] = True

    def __post_init__(self) -> None:
        """Validate estimator options and normalize feature settings."""
        validate(self)
        if self.min_series < 1:
            raise ValueError("min_series must be at least one")
        for name in ("exclude", "by"):
            values = getattr(self, name)
            object.__setattr__(
                self, name, (values,) if isinstance(values, str) else tuple(values or ())
            )
        object.__setattr__(
            self, "features", tuple(tuple(f) if isinstance(f, list) else f for f in self.features)
        )
        object.__setattr__(self, "transforms", tuple(self.transforms))
        if self.monotone and not set(self.monotone.values()) <= {-1, 0, 1}:
            raise ValueError("monotone values must be -1, 0, or 1")

    @property
    def capabilities(self) -> Capabilities:
        """Return the input and uncertainty capabilities."""
        return self._capabilities

    def replace(self, **changes: Any) -> Self:
        """Create a new model with selected options changed."""
        return replace(self, **changes)

    def _seeded(self, seed: int) -> Self:
        estimator = copy.deepcopy(self.estimator)
        if not hasattr(estimator, "set_params") or "random_state" not in estimator.get_params():
            raise ValueError("Bag needs an estimator with random_state")
        estimator.set_params(random_state=seed)
        return self.replace(estimator=estimator)

    def _validate_roles(self, panel: Panel) -> None:
        if set(self.by or ()) - set((*panel.keys, *panel.static)):
            raise ValueError("by must use only key or static columns")

    def inputs(self, panel: Panel) -> tuple[str, ...]:
        """Resolve input columns and validate the feature plan without reading data."""
        self._validate_roles(panel)
        columns = (*panel.static, *panel.known, *feature_names(self.features))
        if set(self.exclude) - set(columns):
            raise ValueError(
                f"Unknown excluded columns: {sorted(set(self.exclude) - set(columns))}"
            )
        names = tuple(col for col in columns if col not in self.exclude)
        if set(self.monotone or {}) - set(names):
            raise ValueError("monotone must reference columns received by the estimator")
        # A model is immutable. A repeat bind on the same roles and schema
        # can skip validation, but feature values always come from this panel.
        schema = (panel.roles, panel.freq, panel.lead, panel.delay, panel.frame.collect_schema())
        if self._input_schema != schema:
            featurize(panel, self.features, ordered=True).select(names).collect_schema()
            object.__setattr__(self, "_input_schema", schema)
        if not names:
            raise ValueError("Tabular model has no inputs, add a feature or a known column")
        return names

    def _plan(self, p: Panel, h: int) -> dict[int, list[int]]:
        return {1: [1]}

    def _clamp(self, panel: Panel, step: int, h: int | None) -> int:
        return 1

    def _importance_steps(self, fitted: _Fitted, clamp: int) -> Sequence[int]:
        return fitted.plan[clamp]

    def _targets(self, p: Panel, h: int) -> list[str]:
        return [p.target]

    def _labels(self, df: pl.DataFrame, targets: list[str]) -> np.ndarray:
        return df[targets[0]].to_numpy()

    def _check_quantile(self, q: float) -> None:
        raise ValueError("quantile_regression requires a Direct model")

    def training_frame(self, panel: Panel, step: int = 1, *, h: int | None = None) -> pl.LazyFrame:
        """Build the training matrix including targets and keys for inspection."""
        if step < 1:
            raise ValueError("step must be at least one")
        names = self.inputs(panel)
        clamp = self._clamp(panel, step, h)
        df = self._frame(panel, names, clamp, h or clamp)
        return df.drop("__step")

    def _inputs(self, p: Panel, names: tuple[str, ...], clamp: int) -> pl.LazyFrame:
        return featurize(p, self.features, step=clamp, ordered=True).select(
            *dict.fromkeys([*p.keys, p.time, *names, *(self.by or ())])
        )

    def _frame(
        self,
        p: Panel,
        names: tuple[str, ...],
        clamp: int,
        h: int,
        *,
        indexed: bool = False,
        features: pl.LazyFrame | None = None,
    ) -> pl.LazyFrame:
        p = rebase(p, clamp)
        if not indexed:
            # One-step recursive estimation sees the training history. Its
            # prediction loop appends known future rows through horizon h.
            stop = 0 if self._history_only else h
            p = p.replace(frame=p._indexed().filter(pl.col("__step") <= stop).drop("cutoff"))
        metadata = [p.target, "__step"]
        if p.weight:
            metadata.append(p.weight)
        if "_zk_flag" in p.frame.collect_schema():
            metadata.append("_zk_flag")
        labels = p.frame.select(*metadata)
        if "_zk_flag" in metadata:
            labels = labels.with_columns(
                pl.when(~pl.col("_zk_flag").fill_null(False)).then(pl.col(p.target)).alias(p.target)
            ).drop("_zk_flag")
        if features is None:
            features = self._inputs(p, names, clamp)
        # Both plans emit one row per panel row sorted by keys and time.
        frame = pl.concat([features, labels], how="horizontal")
        if not self._history_only:
            frame = frame.filter(pl.col("__step") <= 0)
        if self.history is not None:
            frame = frame.filter(pl.col("__step") > -_positive(self.history, p.freq))
        targets = self._targets(p, h)
        if len(targets) > 1:
            frame = frame.with_columns(
                pl.col(p.target).shift(-i).over(p.keys, order_by=p.time).alias(targets[i])
                for i in range(1, h)
            )
        if self.weight is not None or p.weight:
            weight = pl.col(p.weight) if p.weight else pl.lit(1.0)
            if self.weight is not None:
                weight = weight * self.weight
            frame = frame.with_columns(weight.alias("_zk_weight"))
        return frame.drop_nulls(targets + (list(names) if self.dropna else []))

    def _training_frames(self, fitted: _Fitted) -> Iterator[tuple[int, pl.DataFrame]]:
        for clamp in fitted.plan:
            yield clamp, self._frame(fitted.training, fitted.names, clamp, fitted.h).collect()

    def fit(self, panel: Panel, h: int, quantiles: Sequence[float] | None = None) -> _Fitted:
        """Clone, partition, and train the estimators required by this strategy."""
        names = self.inputs(panel)
        if quantiles:
            self._check_quantile(quantiles[0])
        plan = self._plan(panel, h)
        merged: set[tuple[Any, ...]] = set()
        by = self.by or ()
        if self.min_series > 1 and by:
            counts = panel.frame.group_by(by).agg(pl.struct(panel.keys).n_unique().alias("_n"))
            merged = set(
                counts.filter(pl.col("_n") < self.min_series).select(by).collect().iter_rows()
            )
        payload = _Fitted(self, h, names, plan, merged, panel)
        target_names = self._targets(panel, h)
        for clamp, frame in self._training_frames(payload):
            if frame.is_empty():
                raise ValueError(
                    f"No training rows for step {clamp}, check lags, history and missing values"
                )
            _clean(
                frame,
                [*names, *target_names, "_zk_weight"]
                if "_zk_weight" in frame
                else [*names, *target_names],
            )
            parts = _groups(frame, by, merged)

            def train(df: pl.DataFrame) -> _EstimatorSet:
                excluded = select_relevant(self.features, df, panel.target)
                encoder = Encoder.fit(
                    df,
                    tuple(n for n in names if n not in excluded),
                    self,
                    column_major=self._column_major,
                )
                X, _ = encoder.encode(df)
                y = self._labels(df, target_names)
                weights = df["_zk_weight"].to_numpy() if "_zk_weight" in df else None
                validation = None
                if self.early_stopping is not None:
                    start = df["__step"].to_numpy()
                    end = start + len(target_names) - 1
                    holdout = _positive(self.early_stopping.h, panel.freq)
                    gap = steps(self.early_stopping.gap, panel.freq)
                    validation = (end <= -(holdout + gap), start > -holdout)
                args = (self, encoder, X, y, weights, validation)
                return _EstimatorSet(
                    encoder,
                    fit_estimator(*args),
                    {q: fit_estimator(*args, q=q) for q in quantiles or ()},
                )

            if len(parts) > 1:
                with ThreadPoolExecutor() as pool:
                    trained = list(pool.map(train, parts.values()))
            else:
                trained = [train(frame)]
            for key, model in zip(parts, trained, strict=True):
                payload.models[clamp, key] = model
        return payload

    def _predict(
        self,
        fitted: _Fitted,
        panel: Panel,
        h: int,
        quantiles: Sequence[float],
        errors: pl.DataFrame | None,
    ) -> pl.DataFrame:
        ids = [*panel.keys, panel.time]
        names = fitted._columns(panel)
        parts = []
        # All horizon models use the same time-ordered input. Materialize
        # the grid once so each clamp only rebuilds the features.
        grid = panel._indexed().filter(pl.col("__step") <= h).drop("cutoff").collect()
        offsets = grid["__step"]
        p = panel.replace(frame=grid.drop("__step"))
        for clamp, forecast_steps in fitted.plan.items():
            selected = [s for s in forecast_steps if s <= h]
            if not selected:
                continue
            positions = offsets.is_in(selected).arg_true()
            frame = (
                featurize(p, self.features, step=clamp, ordered=True)
                .select(names)
                .gather(positions)
                .collect()
            )
            parts.append(fitted._run(frame, ids, clamp, quantiles))
        if not parts:
            raise ValueError("No requested Direct steps inside this horizon")
        return fitted._finish(panel, parts)

    def _sample_paths(self, sampler: _PathSampler, leaf: Leaf, base: pl.DataFrame) -> pl.DataFrame:
        """Cache complete out-of-sample errors for each horizon and model."""
        from ... import uncertainty
        from ...evaluation import backtest
        from ...splits import expanding

        f, name, p = sampler.fitted, sampler.name, sampler.panel
        label = f"{name}.paths"
        if label not in f.state:
            fc = f.spec.replace(
                models={name: f.spec.models[name]},
                adjustments=(),
                uncertainty=uncertainty._point(),
            )
            size = (
                f._history._with_cutoff()
                .filter(pl.col(p.time) <= pl.col("cutoff"))
                .group_by(p.keys)
                .len()
                .select(pl.col("len").min())
                .collect()
                .item()
            )
            # Leave at least half the history for training each estimator.
            folds = min(4, int(size or 0) // (2 * f.h))
            if folds < 1:
                raise ValueError(
                    f"{name} sample requires enough history for a complete validation horizon"
                )
            bt = backtest(fc, f.panel, expanding(f.h, folds))
            f.state[label] = bt.select(
                *p.keys, "fold", "step", (pl.col("actual") - pl.col("pred")).alias("error")
            )
        return sampler.resample(base, f.state[label])
