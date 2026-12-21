"""Shared configuration, training and prediction for tabular forecasts."""

from __future__ import annotations

import copy
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, ClassVar, Self

import numpy as np
import polars as pl
from attrs import evolve, field, frozen, validators

from ...base import Capabilities
from ...base.frames import expr_eq, name_tuple
from ...features import feature_names, featurize, rebase, select_relevant
from ...panel import Panel, steps
from .adapter import Configurable
from .estimators import Encoder, adapter, fit_estimator
from .fitted import EstimatorSet, FittedTabular
from .frames import GroupKey, partition_groups, positive_steps, validate_finite

if TYPE_CHECKING:
    from numpy.typing import DTypeLike

    from ...features import Feature
    from ...forecaster.engine import FittedModel
    from ...forecaster.paths import PathSampler
    from ...panel import Roles
    from ...splits import Split
    from ...transforms import TransformStage
    from .adapter import Estimator


def _features(features: Sequence[Feature]) -> tuple[Feature, ...]:
    return tuple(tuple(f) if isinstance(f, list) else f for f in features)


# The schema cache can be absent on saved models that have never been bound.
# Keep the strategies dictionary-backed so saving them does not require the cache.
@frozen(kw_only=True, slots=False)
class Tabular:
    """Common options for a global regressor."""

    estimator: Estimator = field(kw_only=False)
    features: tuple[Feature, ...] = field(default=(), converter=_features)
    transforms: tuple[TransformStage, ...] = field(default=(), converter=tuple)
    by: tuple[str, ...] = field(default=None, converter=name_tuple)
    min_series: int = field(default=1, validator=validators.ge(1))
    history: int | str | None = None
    exclude: tuple[str, ...] = field(default=(), converter=name_tuple)
    dropna: bool = True
    weight: pl.Expr | None = field(default=None, eq=expr_eq, hash=False)
    early_stopping: Split | None = None
    refit_full: bool = True
    monotone: Mapping[str, int] | None = None
    fit_kwargs: Mapping[str, object] | None = None
    dtype: DTypeLike | type[pl.Float32 | pl.Float64] | pl.Float32 | pl.Float64 = np.float32
    _input_schema: tuple[Roles, str, Mapping[str, int], Mapping[str, int], pl.Schema] | None = (
        field(default=None, init=False, repr=False, eq=False)
    )

    _capabilities: ClassVar[Capabilities] = Capabilities()
    _column_major: ClassVar[bool] = False
    _history_only: ClassVar[bool] = False
    _split_paths: ClassVar[bool] = True

    def replace(self, **changes: object) -> Self:
        """Return a model with updated settings and a fresh input schema check."""
        return evolve(self, **changes)

    def __attrs_post_init__(self) -> None:
        """Check estimator capabilities and constraints."""
        if not all(callable(getattr(self.estimator, name, None)) for name in ("fit", "predict")):
            raise TypeError("Tabular estimator must have fit and predict methods")
        adapter(self.estimator).validate(self)
        if self.monotone and not set(self.monotone.values()) <= {-1, 0, 1}:
            raise ValueError("monotone values must be -1, 0, or 1")

    @property
    def capabilities(self) -> Capabilities:
        """Return the input and uncertainty capabilities."""
        return self._capabilities

    def with_seed(self, seed: int) -> Self:
        """Return a copy with the estimator's random state set to the given seed."""
        estimator = copy.deepcopy(self.estimator)
        if not isinstance(estimator, Configurable) or "random_state" not in estimator.get_params():
            raise ValueError("Bag needs an estimator with random_state")
        estimator.set_params(random_state=seed)
        return self.replace(estimator=estimator)

    def validate_roles(self, panel: Panel) -> None:
        """Require estimator groups to use only keys or static columns."""
        if set(self.by) - set((*panel.keys, *panel.static)):
            raise ValueError("by must use only key or static columns")

    def inputs(self, panel: Panel) -> tuple[str, ...]:
        """Resolve input columns and validate the feature plan without reading data."""
        self.validate_roles(panel)
        columns = (*panel.static, *panel.known, *feature_names(self.features))
        if set(self.exclude) - set(columns):
            raise ValueError(
                f"Unknown excluded columns: {sorted(set(self.exclude) - set(columns))}"
            )
        names = tuple(col for col in columns if col not in self.exclude)
        if set(self.monotone or {}) - set(names):
            raise ValueError("monotone must reference columns received by the estimator")
        # A repeat bind can skip validation, but feature values come from this panel.
        schema = (panel.roles, panel.freq, panel.lead, panel.delay, panel.frame.collect_schema())
        if getattr(self, "_input_schema", None) != schema:
            featurize(panel, self.features, ordered=True).select(names).collect_schema()
            object.__setattr__(self, "_input_schema", schema)
        if not names:
            raise ValueError("Tabular model has no inputs, add a feature or a known column")
        return names

    def plan(self, p: Panel, h: int) -> dict[int, list[int]]:
        """Map each lag clamp to the steps where its estimator receives features."""
        return {1: [1]}

    def clamp(self, panel: Panel, step: int, h: int | None) -> int:
        """Return the step that limits which observations can supply features."""
        return 1

    def importance_steps(self, fitted: FittedTabular, clamp: int) -> Sequence[int]:
        """Return the forecast steps that share this estimator's importance scores."""
        return fitted.plan[clamp]

    def targets(self, p: Panel, h: int) -> list[str]:
        """List the target columns required for a training row."""
        return [p.target]

    def labels(self, df: pl.DataFrame, targets: list[str]) -> np.ndarray:
        """Extract the target vector passed to the regressor."""
        return df[targets[0]].to_numpy()

    def check_quantile(self, q: float) -> None:
        """Reject quantile training for strategies other than Direct."""
        raise ValueError("quantile_regression requires a Direct model")

    def training_frame(self, panel: Panel, step: int = 1, *, h: int | None = None) -> pl.LazyFrame:
        """Build the training matrix including targets and keys for inspection."""
        if step < 1:
            raise ValueError("step must be at least one")
        names = self.inputs(panel)
        clamp = self.clamp(panel, step, h)
        df = self.training_rows(panel, names, clamp, h or clamp)
        return df.drop("__step")

    def feature_inputs(self, p: Panel, names: tuple[str, ...], clamp: int) -> pl.LazyFrame:
        """Compute features and retain the columns needed to identify each group."""
        return featurize(p, self.features, step=clamp, ordered=True).select(
            *dict.fromkeys([*p.keys, p.time, *names, *self.by])
        )

    def training_rows(
        self,
        p: Panel,
        names: tuple[str, ...],
        clamp: int,
        h: int,
        *,
        indexed: bool = False,
        features: pl.LazyFrame | None = None,
    ) -> pl.LazyFrame:
        """Align features, targets and weights and filter out ineligible rows."""
        p = rebase(p, clamp)
        if not indexed:
            # One-step recursive estimation sees the training history. Its
            # prediction loop appends known future rows through horizon h.
            stop = 0 if self._history_only else h
            p = p.replace(frame=p.indexed().filter(pl.col("__step") <= stop).drop("cutoff"))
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
            features = self.feature_inputs(p, names, clamp)
        # Both plans emit one row per panel row sorted by keys and time.
        frame = pl.concat([features, labels], how="horizontal")
        if not self._history_only:
            frame = frame.filter(pl.col("__step") <= 0)
        if self.history is not None:
            frame = frame.filter(pl.col("__step") > -positive_steps(self.history, p.freq))
        targets = self.targets(p, h)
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

    def training_frames(self, fitted: FittedTabular) -> Iterator[tuple[int, pl.DataFrame]]:
        """Yield a training matrix for each distinct lag clamp."""
        for clamp in fitted.plan:
            yield (
                clamp,
                self.training_rows(fitted.training, fitted.names, clamp, fitted.h).collect(),
            )

    def fit(self, panel: Panel, h: int, quantiles: Sequence[float] | None = None) -> FittedTabular:
        """Clone, partition, and train the estimators required by this strategy."""
        names = self.inputs(panel)
        if quantiles:
            self.check_quantile(quantiles[0])
        plan = self.plan(panel, h)
        merged: set[GroupKey] = set()
        by = self.by
        if self.min_series > 1 and by:
            counts = panel.frame.group_by(by).agg(pl.struct(panel.keys).n_unique().alias("_n"))
            merged = set(
                counts.filter(pl.col("_n") < self.min_series).select(by).collect().iter_rows()
            )
        payload = FittedTabular(self, h, names, plan, merged, panel)
        target_names = self.targets(panel, h)
        for clamp, frame in self.training_frames(payload):
            if frame.is_empty():
                raise ValueError(
                    f"No training rows for step {clamp}, check lags, history and missing values"
                )
            validate_finite(
                frame,
                [*names, *target_names, "_zk_weight"]
                if "_zk_weight" in frame
                else [*names, *target_names],
            )
            parts = partition_groups(frame, by, merged)

            def train(df: pl.DataFrame) -> EstimatorSet:
                excluded = select_relevant(self.features, df, panel.target)
                encoder = Encoder.fit(
                    df,
                    tuple(n for n in names if n not in excluded),
                    self,
                    column_major=self._column_major,
                )
                X, _ = encoder.encode(df)
                y = self.labels(df, target_names)
                weights = df["_zk_weight"].to_numpy() if "_zk_weight" in df else None
                validation = None
                if self.early_stopping is not None:
                    start = df["__step"].to_numpy()
                    end = start + len(target_names) - 1
                    holdout = positive_steps(self.early_stopping.h, panel.freq)
                    gap = steps(self.early_stopping.gap, panel.freq)
                    validation = (end <= -(holdout + gap), start > -holdout)
                args = (self, encoder, X, y, weights, validation)
                return EstimatorSet(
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

    def predict_steps(
        self,
        fitted: FittedTabular,
        panel: Panel,
        h: int,
        quantiles: Sequence[float],
        errors: pl.DataFrame | None,
    ) -> pl.DataFrame:
        """Forecast the requested steps with the estimator assigned to each block."""
        ids = [*panel.keys, panel.time]
        names = fitted.prediction_columns(panel)
        parts = []
        # All horizon models use the same time-ordered input. Materialize
        # the grid once so each clamp only rebuilds the features.
        grid = panel.indexed().filter(pl.col("__step") <= h).drop("cutoff").collect()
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
            parts.append(fitted.predict_groups(frame, ids, clamp, quantiles))
        if not parts:
            raise ValueError("No requested Direct steps inside this horizon")
        return fitted.combine_predictions(panel, parts)

    def sample_paths(
        self, sampler: PathSampler, fit: FittedModel, base: pl.DataFrame
    ) -> pl.DataFrame:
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
                uncertainty=uncertainty.point_only(),
            )
            size = (
                f._history.with_cutoff()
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
