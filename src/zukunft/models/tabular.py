"""Global tabular forecasting strategies."""

from __future__ import annotations

import copy
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, ClassVar, Self

import numpy as np
import polars as pl

from ..base import Capabilities
from ..features import (
    _RecursiveFeatures,
    _rolling_source,
    feature_names,
    featurize,
    lag_names,
    rebase,
    select_relevant,
)
from ..panel import Panel, steps
from ._estimators import Encoder, fit_estimator, predict_estimator, quantile_params, validate

if TYPE_CHECKING:
    from .._engine import Leaf
    from .._paths import _PathSampler

__all__ = ["Direct", "MultiOutput", "Recursive"]


def _names(names: Sequence[str] | None) -> tuple[str, ...]:
    return (names,) if isinstance(names, str) else tuple(names or ())


def _id(p: Panel) -> list[str]:
    return [*p.keys, p.time]


def _positive(value: int | str, freq: str) -> int:
    n = steps(value, freq)
    if n < 1:
        raise ValueError(f"{value!r} must span one or more steps")
    return n


def _groups(
    df: pl.DataFrame, by: Sequence[str], merged: set[tuple[Any, ...]]
) -> dict[tuple[Any, ...], pl.DataFrame]:
    if not by:
        return {(): df}
    groups = df.partition_by(list(by), as_dict=True, maintain_order=True)
    small = [groups.pop(k) for k in tuple(groups) if k in merged]
    if small:
        groups[()] = pl.concat(small)
    return groups


def _training_grid(panel: Panel, h: int) -> pl.DataFrame:
    # Direct horizons and recursive lookback checks can reuse an
    # ordered source. Each model recomputes its own scale and features.
    columns = [*_id(panel), panel.target, *panel.static, *panel.known, *panel.observed]
    if panel.weight:
        columns.append(panel.weight)
    columns.extend(c for c in panel.frame.collect_schema() if c.startswith("_zk_"))
    fields = list(dict.fromkeys([*columns, "__step"]))
    # Multi-horizon fits already need a materialized grid. Check the original
    # order once here to avoid sorting a wide, ordered history in every fold.
    grid = panel._indexed(sort=False).select(fields).filter(pl.col("__step") <= h).collect()
    key = panel.keys[0]
    t = pl.col(panel.time)
    if (
        len(panel.keys) == 1
        and grid[key].is_sorted()
        and grid[panel.time].null_count() == 0
        and not grid.select(
            ((t < t.shift()) & pl.col(key).eq_missing(pl.col(key).shift())).any()
        ).item()
    ):
        return grid.set_sorted(key)
    return grid.sort(*panel.keys, panel.time)


def _clean(frame: pl.DataFrame, names: Sequence[str]) -> None:
    for name in names:
        col = frame[name]
        if not col.dtype.is_float():
            continue
        # A dense estimator column can be checked directly through its
        # zero-copy array. Polars handles validity masks and chunk boundaries.
        if col.null_count() or col.n_chunks() > 1:
            valid = col.is_finite().all()
        else:
            valid = np.isfinite(col.to_numpy()).all()
        if not valid:
            raise ValueError(
                "A feature or target is not finite, check transforms and feature expressions"
            )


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
            object.__setattr__(self, name, _names(getattr(self, name)))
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
            *dict.fromkeys([*_id(p), *names, *(self.by or ())])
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
        ids = _id(panel)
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
        from .. import uncertainty
        from ..evaluation import backtest
        from ..splits import expanding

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


@dataclass(frozen=True, kw_only=True)
class Direct(Tabular):
    """Fit one independent regressor per horizon step or block.

    Parameters
    ----------
    estimator
        A regressor with fit and predict methods.
    block
        Number of steps sharing an estimator or "all" for a single estimator.
    steps
        Optional list of steps to forecast instead of the full horizon.
    features
        Derived inputs evaluated in order on the available history.
    transforms
        Ordered transformations applied before fitting and reversed after
        prediction.
    by
        Key or static columns defining estimator groups.
    min_series
        Minimum series per group. Smaller groups share a pooled estimator.
    history
        Limit training rows per series after building features.
    exclude
        Omit the named columns from the estimator input.
    dropna
        Drop training rows with null inputs. Rows with missing targets are always
        removed.
    weight
        Weight expression multiplied by any sample weights on the panel.
    early_stopping
        Optional holdout split for selecting the number of boosting rounds.
    refit_full
        Refit on all eligible rows after choosing an iteration count.
    monotone
        Feature names mapped to decreasing (-1), unrestricted (0) or increasing (1)
        effects.
    fit_kwargs
        Extra keyword arguments passed to the estimator's fit method.
    dtype
        Numeric type of the estimator matrix.

    Returns
    -------
    Direct
        Estimator strategy for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> from importlib.util import find_spec
    >>> if find_spec("sklearn"):
    ...     from sklearn.linear_model import Ridge
    ...     model = zk.models.Direct(Ridge(), features=zk.lags("sales", 1, 7))
    """

    block: int | str = 1
    steps: Sequence[int | str] | None = None

    # Horizon models consume whole matrices. Preserve column layout for
    # backends that accept it.
    _column_major = True

    def __post_init__(self) -> None:
        """Validate estimator options and normalize feature settings."""
        super().__post_init__()
        if self.steps is not None:
            if self.block != 1 or not self.steps or len(set(self.steps)) != len(self.steps):
                raise ValueError("Direct steps must be nonempty and unique, with no block")
            object.__setattr__(self, "steps", tuple(self.steps))
        if isinstance(self.block, int) and self.block < 1:
            raise ValueError("Direct block must be positive or 'all'")

    def _plan(self, p: Panel, h: int) -> dict[int, list[int]]:
        if self.steps:
            chosen = sorted(_positive(x, p.freq) for x in self.steps)
            if chosen[-1] > h or len(set(chosen)) != len(chosen):
                raise ValueError("Direct steps must be distinct and inside h")
            return {n: [n] for n in chosen}
        width = h if self.block == "all" else _positive(self.block, p.freq)
        return {
            min(i + width, h): list(range(i + 1, min(i + width, h) + 1)) for i in range(0, h, width)
        }

    def _clamp(self, panel: Panel, step: int, h: int | None) -> int:
        if not h:
            return step
        return next(n for n, ss in self._plan(panel, h).items() if step in ss)

    def _check_quantile(self, q: float) -> None:
        quantile_params(self.estimator, q)

    def _training_frames(self, fitted: _Fitted) -> Iterator[tuple[int, pl.DataFrame]]:
        if len(fitted.plan) == 1:
            yield from super()._training_frames(fitted)
            return
        panel, names, h = fitted.training, fitted.names, fitted.h
        grid = _training_grid(panel, h)
        training = panel.replace(frame=grid)
        future_steps = None
        if panel.known and panel._masked is not None and _rolling_source(panel) is None:
            future_steps = grid["__step"]
        for clamp, forecast_steps in fitted.plan.items():
            features = None
            if future_steps is not None:
                # The feature pass for training already evaluated the future
                # covariates on the masked panel. Keep only the rows assigned
                # to this estimator, never the full training matrix.
                matrix = self._inputs(training, names, clamp).collect()
                fitted.future_rows[clamp] = matrix[future_steps.is_in(forecast_steps).arg_true()]
                features = matrix.lazy()
            yield (
                clamp,
                self._frame(training, names, clamp, h, indexed=True, features=features).collect(),
            )

    def _predict(
        self,
        fitted: _Fitted,
        panel: Panel,
        h: int,
        quantiles: Sequence[float],
        errors: pl.DataFrame | None,
    ) -> pl.DataFrame:
        if panel is fitted.training and h == fitted.h and fitted.future_rows:
            parts = [
                fitted._run(frame, _id(panel), clamp, quantiles)
                for clamp, frame in fitted.future_rows.items()
            ]
            return fitted._finish(panel, parts)
        return super()._predict(fitted, panel, h, quantiles, errors)


@dataclass(frozen=True, kw_only=True)
class Recursive(Tabular):
    """Feed each prediction back into the feature plan for the next step.

    Parameters
    ----------
    estimator
        A regressor with fit and predict methods.
    lookback
        Number of rows to retain per series.
    observed
        Set to "hold" to freeze observed inputs at their availability limit.
    features
        Derived inputs evaluated in order on the available history.
    transforms
        Ordered transformations applied before fitting and reversed after
        prediction.
    by
        Key or static columns defining estimator groups.
    min_series
        Minimum series per group. Smaller groups share a pooled estimator.
    history
        Limit training rows per series after building features.
    exclude
        Omit the named columns from the estimator input.
    dropna
        Drop training rows with null inputs. Rows with missing targets are always
        removed.
    weight
        Weight expression multiplied by any sample weights on the panel.
    early_stopping
        Optional holdout split for selecting the number of boosting rounds.
    refit_full
        Refit on all eligible rows after choosing an iteration count.
    monotone
        Feature names mapped to decreasing (-1), unrestricted (0) or increasing (1)
        effects.
    fit_kwargs
        Extra keyword arguments passed to the estimator's fit method.
    dtype
        Numeric type of the estimator matrix.

    Returns
    -------
    Recursive
        Estimator strategy for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> from importlib.util import find_spec
    >>> if find_spec("sklearn"):
    ...     from sklearn.linear_model import Ridge
    ...     model = zk.models.Recursive(Ridge(), features=zk.lags("sales", 1, 7))
    """

    lookback: int | str | None = None
    observed: str | None = None

    _capabilities = Capabilities(requires_h=False, sampling=True)
    _history_only = True
    _split_paths = False

    def __post_init__(self) -> None:
        """Check the treatment of observed inputs."""
        super().__post_init__()
        if self.observed not in (None, "hold"):
            raise ValueError("Recursive observed must be 'hold' or None")

    def _validate_roles(self, panel: Panel) -> None:
        super()._validate_roles(panel)
        if self.observed != "hold" and any(
            col in panel.observed for col, _ in lag_names(self.features).values()
        ):
            raise ValueError('Recursive observed lags require observed="hold" or zk.models.Direct')

    def _training_frames(self, fitted: _Fitted) -> Iterator[tuple[int, pl.DataFrame]]:
        if self.lookback is None:
            yield from super()._training_frames(fitted)
            return
        panel, names, h = fitted.training, fitted.names, fitted.h
        indexed = panel.replace(frame=_training_grid(panel, h))
        n = _positive(self.lookback, panel.freq)
        training, features, fitted.tail = self._checked_history(
            indexed, names, n, h, complete=panel._starts is not None
        )
        yield 1, self._frame(training, names, 1, h, indexed=True, features=features).collect()

    def _checked_history(
        self, p: Panel, names: tuple[str, ...], n: int, h: int, *, complete: bool
    ) -> tuple[Panel, pl.LazyFrame, pl.DataFrame]:
        history = p.frame.filter(pl.col("__step") <= 0).collect()
        training = p.replace(frame=history)
        matrix = self._inputs(training, names, 1).collect(engine="in-memory")

        def agrees(full: pl.Series, tail: pl.Series) -> bool:
            if full.equals(tail):
                return True
            if not full.dtype.is_float() or not full.is_null().equals(tail.is_null()):
                return False
            # Floating rolling sums can differ by a few rounding units when
            # an earlier value enters and leaves the full-history window.
            eps = np.finfo(np.float32 if full.dtype == pl.Float32 else np.float64).eps
            return full.is_close(tail, rel_tol=float(16 * eps), nans_equal=True).all()

        if complete:
            # Validated expanding histories have one observation at each
            # timestamp through step zero, including shorter series.
            ends = (history["__step"] == 0).arg_true()
            bounded = p.frame.filter(pl.col("__step") >= -n).collect()
            retained = bounded.filter(pl.col("__step") <= 0)
            last = (retained["__step"] == 0).arg_true()
        else:
            # For series ending before the cutoff, index the last actual
            # row in each run, rather than assuming it is at step zero.
            key = pl.col(p.keys[0]) if len(p.keys) == 1 else pl.struct(p.keys)
            ends = history.select(
                key.rle().struct.field("len").cast(pl.Int64).cum_sum() - 1
            ).to_series()
            starts = (ends - n).clip(lower_bound=(ends + 1).shift(1, fill_value=0))
            rows = pl.int_ranges(starts, ends + 1, eager=True).explode()
            retained = history[rows]
            last = (ends + 1 - starts).cum_sum() - 1
            future = p.frame.filter(pl.col("__step").is_between(1, h)).collect()
            bounded = pl.concat([retained, future]).sort(_id(p))

        full = matrix[ends]
        tail = (
            self._inputs(p.replace(frame=retained), names, 1)
            .gather(last)
            .collect(engine="in-memory")
        )
        if not all(agrees(full[c], tail[c]) for c in full.columns):
            raise ValueError(
                "Recursive lookback changes the last feature row, increase lookback or use None"
            )

        # These rows were already gathered for validation. Retain the
        # bounded grid so prediction on the same panel avoids collecting
        # the full history again. Updates always use their new panel.
        return training, matrix.lazy(), bounded

    def _recursive_numeric(
        self,
        fitted: _Fitted,
        panel: Panel,
        lagged: _RecursiveFeatures,
        h: int,
        model: _EstimatorSet,
    ) -> pl.DataFrame:
        # Keep the recursive state in Polars. The estimator consumes only
        # its numeric columns, and neither identifiers nor diagnostics are
        # needed until the entire forecast path has been produced.
        ids = _id(panel)
        names = list(model.encoder.names)
        forecast = np.empty((len(lagged.first), h))
        for s in range(1, h + 1):
            frame = lagged.rows(names, s)
            if all(dtype.is_float() for dtype in frame.dtypes):
                matrix = frame.to_numpy(order="c", writable=True)
                if not np.isfinite(matrix).all():
                    # Preserve permitted nulls and reject explicit NaN / inf.
                    _clean(frame, names)
                X = matrix.astype(model.encoder.dtype, copy=False)
            else:
                _clean(frame, names)
                X, _ = model.encoder.encode(frame)
            values = predict_estimator(model.point, X)
            predicted = values if values.ndim == 1 else values[:, 0]
            if predicted.shape != (len(lagged.first),):
                raise ValueError("Recursive estimator must return one prediction per series")
            forecast[:, s - 1] = predicted
            lagged.update(s, h, pl.Series("pred", predicted))

        ids_frame = lagged.frame[ids]
        fitted.unseen = ids_frame[list(panel.keys)][lagged.first].with_columns(
            pl.lit(0, pl.UInt32).alias("unseen")
        )
        positions = pl.int_ranges(lagged.first, lagged.first + h, eager=True).explode()
        return ids_frame[positions].with_columns(pl.Series("pred", forecast.ravel()))

    def _predict(
        self,
        fitted: _Fitted,
        panel: Panel,
        h: int,
        quantiles: Sequence[float],
        errors: pl.DataFrame | None,
    ) -> pl.DataFrame:
        ids = _id(panel)
        names = fitted._columns(panel)
        parts = []
        # Only the target changes as each new step feeds the following
        # lag expressions. A panel update rebuilds the ordered grid.
        if panel is fitted.training and fitted.tail is not None and h == fitted.h:
            grid = fitted.tail.clone()
        else:
            grid = panel._indexed().filter(pl.col("__step") <= h).drop("cutoff").collect()
        if grid[panel.target].dtype != pl.Float64:
            grid = grid.with_columns(pl.col(panel.target).cast(pl.Float64))
        lookback = None if self.lookback is None else _positive(self.lookback, panel.freq)
        lagged = _RecursiveFeatures.prepare(panel, grid, self.features, h, lookback)
        if lagged is not None and not self.by and not quantiles and errors is None:
            model = fitted.models[1, ()]
            if not model.encoder.categories and model.encoder.names == fitted.names:
                return self._recursive_numeric(fitted, panel, lagged, h, model)
        for s in range(1, h + 1):
            if lagged is not None:
                frame = lagged.rows(names, s)
            else:
                working = grid
                if lookback is not None:
                    keep = lookback
                    if self.observed == "hold":
                        keep += s - 1
                    history = grid.filter(pl.col("__step") < s).group_by(panel.keys).tail(keep)
                    working = pl.concat([history, grid.filter(pl.col("__step") >= s)]).sort(ids)
                p = panel.replace(frame=working.drop("__step").lazy())
                # featurize and _indexed both guarantee key/time ordering.
                positions = (working["__step"] == s).arg_true()
                frame = (
                    featurize(p, self.features, observed_step=s, ordered=True)
                    .select(names)
                    .gather(positions)
                    .collect()
                )
            preds = fitted._run(frame, ids, 1, quantiles)
            if errors is not None:
                preds = (
                    preds.join(errors, on=ids, how="left", nulls_equal=True, maintain_order="left")
                    .with_columns((pl.col("pred") + pl.col("error").fill_null(0)).alias("pred"))
                    .drop("error")
                )
            if self.by:
                preds = preds.sort(ids)
            parts.append(preds)
            if lagged is not None:
                lagged.update(s, h, preds["pred"])
            elif s < h:
                target = grid[panel.target].scatter((grid["__step"] == s).arg_true(), preds["pred"])
                grid = grid.with_columns(target)
        return fitted._finish(panel, parts)

    def _sample_paths(self, sampler: _PathSampler, leaf: Leaf, base: pl.DataFrame) -> pl.DataFrame:
        samples = sampler.innovations(leaf, base)
        p, h = sampler.panel, sampler.h
        ids = _id(p)
        chunks = []
        for i, e in enumerate(samples.sort("sample").partition_by("sample")):
            y = leaf.predict(p, h, (), sampler.update, errors=e.drop("sample"))
            chunks.append(
                base.drop("pred")
                .join(y, on=ids, nulls_equal=True)
                .with_columns(sample=pl.lit(i, pl.UInt32))
            )
        return pl.concat(chunks)


@dataclass(frozen=True, kw_only=True)
class MultiOutput(Tabular):
    """Fit a single regressor with a matrix of targets.

    Parameters
    ----------
    estimator
        A regressor accepting a two-dimensional target.
    features
        Derived inputs evaluated in order on the available history.
    transforms
        Ordered transformations applied before fitting and reversed after
        prediction.
    by
        Key or static columns defining estimator groups.
    min_series
        Minimum series per group. Smaller groups share a pooled estimator.
    history
        Limit training rows per series after building features.
    exclude
        Omit the named columns from the estimator input.
    dropna
        Drop training rows with null inputs. Rows with missing targets are always
        removed.
    weight
        Weight expression multiplied by any sample weights on the panel.
    early_stopping
        Optional holdout split for selecting the number of boosting rounds.
    refit_full
        Refit on all eligible rows after choosing an iteration count.
    monotone
        Feature names mapped to decreasing (-1), unrestricted (0) or increasing (1)
        effects.
    fit_kwargs
        Extra keyword arguments passed to the estimator's fit method.
    dtype
        Numeric type of the estimator matrix.

    Returns
    -------
    MultiOutput
        Estimator strategy for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> from importlib.util import find_spec
    >>> if find_spec("sklearn"):
    ...     from sklearn.linear_model import Ridge
    ...     model = zk.models.MultiOutput(Ridge(), features=zk.lags("sales", 1, 7))
    """

    def _importance_steps(self, fitted: _Fitted, clamp: int) -> Sequence[int]:
        return range(1, fitted.h + 1)

    def _targets(self, p: Panel, h: int) -> list[str]:
        return [p.target, *(f"_zk_target_{i}" for i in range(1, h))]

    def _labels(self, df: pl.DataFrame, targets: list[str]) -> np.ndarray:
        # Keep a two-dimensional array even for a horizon of one.
        return df.select(targets).to_numpy()

    def _predict(
        self,
        fitted: _Fitted,
        panel: Panel,
        h: int,
        quantiles: Sequence[float],
        errors: pl.DataFrame | None,
    ) -> pl.DataFrame:
        ids = _id(panel)
        names = fitted._columns(panel)
        parts = []
        index = panel._indexed()
        future = index.filter(pl.col("__step").is_between(1, h))
        bounded = panel.replace(frame=index.filter(pl.col("__step") <= h).drop("cutoff", "__step"))
        frame = (
            featurize(bounded, self.features, ordered=True)
            .select(names)
            .join(
                future.filter(pl.col("__step") == 1).select(ids),
                on=ids,
                how="semi",
                nulls_equal=True,
            )
            .collect()
        )
        _clean(frame, fitted.names)
        times = future.select(*ids, "__step").collect()
        for group, df in _groups(frame, self.by or (), fitted.merged).items():
            if (1, group) not in fitted.models:
                raise ValueError(f"No fitted estimator for group {group}, refit the model")
            model = fitted.models[1, group]
            X, unseen = model.encoder.encode(df)
            values = np.asarray(model.point.predict(X), dtype=float)
            if values.size != len(df) * fitted.h:
                raise ValueError(f"MultiOutput estimator must predict {fitted.h} values per row")
            values = values.reshape(len(df), fitted.h)[:, :h]
            wide = df.select(panel.keys).with_columns(
                unseen,
                pl.Series("pred", values).arr.to_list(),
                pl.int_ranges(1, h + 1).alias("__step"),
            )
            long = wide.explode("pred", "__step")
            parts.append(
                times.join(long, on=[*panel.keys, "__step"], nulls_equal=True).drop("__step")
            )
        return fitted._finish(panel, parts)


@dataclass
class _EstimatorSet:
    encoder: Encoder
    point: Any
    quantiles: dict[float, Any]

    def predict(self, frame: pl.DataFrame, qs: Sequence[float], index: int = 0) -> pl.DataFrame:
        X, unseen = self.encoder.encode(frame)

        def values(model: Any) -> np.ndarray:
            result = predict_estimator(model, X)
            return result if result.ndim == 1 else result[:, index]

        result = pl.DataFrame({"pred": values(self.point), "unseen": unseen})
        for q in qs:
            if q not in self.quantiles:
                raise ValueError(f"Quantile {q} was not fitted, include it during fit")
            result = result.with_columns(pl.Series(f"q{round(q, 4)}", values(self.quantiles[q])))
        return result


@dataclass
class _Fitted:
    spec: Tabular
    h: int
    names: tuple[str, ...]
    plan: dict[int, list[int]]
    merged: set[tuple[Any, ...]]
    training: Panel = field(repr=False)
    models: dict[tuple[int, tuple[Any, ...]], _EstimatorSet] = field(default_factory=dict)
    history: pl.DataFrame | None = field(default=None, repr=False)
    tail: pl.DataFrame | None = field(default=None, repr=False)
    future_rows: dict[int, pl.DataFrame] = field(default_factory=dict, repr=False)
    unseen: pl.DataFrame | None = None

    def insample(self) -> pl.DataFrame:
        # Forecasts do not need a second inference pass over the entire
        # training matrix. Rebuild that matrix once, only for diagnostics,
        # residual-based methods or transforms that request fitted values.
        if self.history is None:
            clamp = min(self.plan)
            rows = self.spec._frame(self.training, self.names, clamp, self.h).collect()
            self.history = self._run(rows, _id(self.training), clamp, ()).drop("unseen")
        return self.history.clone()

    def importance(self) -> pl.DataFrame:
        rows = []
        for (clamp, _), m in self.models.items():
            value = getattr(m.point, "feature_importances_", getattr(m.point, "coef_", None))
            if value is None:
                continue
            coeff = np.abs(np.atleast_2d(value))
            for i, step in enumerate(self.spec._importance_steps(self, clamp)):
                for name, score in zip(
                    m.encoder.columns, coeff[min(i, len(coeff) - 1)], strict=True
                ):
                    rows.append((step, name, float(score)))
        raw = pl.DataFrame(
            rows,
            schema={"step": pl.UInt32, "feature": pl.String, "importance": pl.Float64},
            orient="row",
        )
        return (
            raw.group_by("step", "feature").agg(pl.col("importance").sum()).sort("step", "feature")
        )

    def _run(
        self, frame: pl.DataFrame, ids: list[str], clamp: int, qs: Sequence[float], index: int = 0
    ) -> pl.DataFrame:
        _clean(frame, self.names)
        rows = []
        for group, df in _groups(frame, self.spec.by or (), self.merged).items():
            if (clamp, group) not in self.models:
                raise ValueError(f"No fitted estimator for group {group}, refit the model")
            model = self.models[clamp, group]
            rows.append(df[ids].hstack(model.predict(df, qs, index)))
        return rows[0] if len(rows) == 1 else pl.concat(rows)

    def _columns(self, panel: Panel) -> list[str]:
        return list(dict.fromkeys([*_id(panel), *self.names, *(self.spec.by or ())]))

    def _finish(self, panel: Panel, parts: list[pl.DataFrame]) -> pl.DataFrame:
        result = pl.concat(parts)
        self.unseen = result.group_by(panel.keys).agg(pl.col("unseen").sum())
        return result.drop("unseen").sort(_id(panel))

    def predict(
        self,
        panel: Panel,
        h: int,
        quantiles: Sequence[float] | None = None,
        *,
        errors: pl.DataFrame | None = None,
    ) -> pl.DataFrame:
        if self.spec.capabilities.requires_h and h > self.h:
            raise ValueError("Requested horizon exceeds fitted horizon, increase h during fit")
        return self.spec._predict(self, panel, h, quantiles or (), errors)
