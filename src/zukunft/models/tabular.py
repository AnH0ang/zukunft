"""Global tabular forecasting strategies."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Any, Self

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


def _training_grid(panel: Panel, fields: list[str], h: int) -> pl.DataFrame:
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
        if isinstance(self, Recursive) and self.observed not in (None, "hold"):
            raise ValueError("Recursive observed must be 'hold' or None")

    @property
    def capabilities(self) -> Capabilities:
        """Return the input and uncertainty capabilities."""
        return Capabilities(
            requires_h=not isinstance(self, Recursive), sampling=isinstance(self, Recursive)
        )

    def replace(self, **changes: Any) -> Self:
        """Create a new model with selected options changed."""
        return replace(self, **changes)

    def inputs(self, panel: Panel) -> tuple[str, ...]:
        """Resolve input columns and validate the feature plan without reading data."""
        if set(self.by or ()) - set((*panel.keys, *panel.static)):
            raise ValueError("by must use only key or static columns")
        if isinstance(self, Recursive) and self.observed != "hold":
            if any(col in panel.observed for col, _ in lag_names(self.features).values()):
                raise ValueError(
                    'Recursive observed lags require observed="hold" or zk.models.Direct'
                )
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
        if not isinstance(self, Direct):
            return {1: [1]}
        if self.steps:
            chosen = sorted(_positive(x, p.freq) for x in self.steps)
            if chosen[-1] > h or len(set(chosen)) != len(chosen):
                raise ValueError("Direct steps must be distinct and inside h")
            return {n: [n] for n in chosen}
        width = h if self.block == "all" else _positive(self.block, p.freq)
        return {
            min(i + width, h): list(range(i + 1, min(i + width, h) + 1)) for i in range(0, h, width)
        }

    def training_frame(self, panel: Panel, step: int = 1, *, h: int | None = None) -> pl.LazyFrame:
        """Build the training matrix including targets and keys for inspection."""
        if step < 1:
            raise ValueError("step must be at least one")
        names = self.inputs(panel)
        clamp = step if isinstance(self, Direct) else 1
        if isinstance(self, Direct) and h:
            clamp = next(n for n, ss in self._plan(panel, h).items() if step in ss)
        df = self._frame(panel, names, clamp, h or (step if isinstance(self, Direct) else 1))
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
            stop = 0 if isinstance(self, Recursive) else h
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
        if not isinstance(self, Recursive):
            frame = frame.filter(pl.col("__step") <= 0)
        if self.history is not None:
            frame = frame.filter(pl.col("__step") > -_positive(self.history, p.freq))
        targets = [p.target]
        if isinstance(self, MultiOutput):
            targets.extend(f"_zk_target_{i}" for i in range(1, h))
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

    def fit(self, panel: Panel, h: int, quantiles: Sequence[float] | None = None) -> _Fitted:
        """Clone, partition, and train the estimators required by this strategy."""
        names = self.inputs(panel)
        if quantiles:
            if not isinstance(self, Direct):
                raise ValueError("quantile_regression requires a Direct model")
            quantile_params(self.estimator, quantiles[0])
        plan = self._plan(panel, h)
        merged: set[tuple[Any, ...]] = set()
        by = self.by or ()
        if self.min_series > 1 and by:
            counts = panel.frame.group_by(by).agg(pl.struct(panel.keys).n_unique().alias("_n"))
            merged = set(
                counts.filter(pl.col("_n") < self.min_series).select(by).collect().iter_rows()
            )
        payload = _Fitted(self, h, names, plan, merged, panel)
        target_names = [panel.target]
        if isinstance(self, MultiOutput):
            target_names.extend(f"_zk_target_{i}" for i in range(1, h))
        indexed = len(plan) > 1 or (isinstance(self, Recursive) and self.lookback is not None)
        training = panel
        future_steps = None
        if indexed:
            # Direct horizons and recursive lookback checks can reuse an
            # ordered source. Each model recomputes its own scale and features.
            columns = [*_id(panel), panel.target, *panel.static, *panel.known, *panel.observed]
            if panel.weight:
                columns.append(panel.weight)
            columns.extend(c for c in panel.frame.collect_schema() if c.startswith("_zk_"))
            fields = list(dict.fromkeys([*columns, "__step"]))
            grid = _training_grid(panel, fields, h)
            training = panel.replace(frame=grid)
            if (
                isinstance(self, Direct)
                and panel.known
                and panel._masked is not None
                and _rolling_source(panel) is None
            ):
                future_steps = grid["__step"]
        features = None
        if isinstance(self, Recursive) and self.lookback is not None:
            n = _positive(self.lookback, panel.freq)
            training, features, payload.tail = self._checked_history(
                training, names, n, h, complete=panel._starts is not None
            )
        for clamp in plan:
            if future_steps is not None:
                # The feature pass for training already evaluated the future
                # covariates on the masked panel. Keep only the rows assigned
                # to this estimator, never the full training matrix.
                matrix = self._inputs(training, names, clamp).collect()
                payload.future_rows[clamp] = matrix[future_steps.is_in(plan[clamp]).arg_true()]
                features = matrix.lazy()
            frame = self._frame(
                training, names, clamp, h, indexed=indexed, features=features
            ).collect()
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
                # Direct horizons rebuild whole matrices. Preserve their
                # column layout for backends that accept it. Recursive calls
                # repeatedly score small batches of individual feature rows.
                encoder = Encoder.fit(
                    df,
                    tuple(n for n in names if n not in excluded),
                    self,
                    column_major=isinstance(self, Direct),
                )
                X, _ = encoder.encode(df)
                y = (
                    df.select(target_names).to_numpy()
                    if isinstance(self, MultiOutput)
                    else df[panel.target].to_numpy()
                )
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

    def __post_init__(self) -> None:
        """Validate estimator options and normalize feature settings."""
        super().__post_init__()
        if self.steps is not None:
            if self.block != 1 or not self.steps or len(set(self.steps)) != len(self.steps):
                raise ValueError("Direct steps must be nonempty and unique, with no block")
            object.__setattr__(self, "steps", tuple(self.steps))
        if isinstance(self.block, int) and self.block < 1:
            raise ValueError("Direct block must be positive or 'all'")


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
            step_ids = (
                list(range(1, self.h + 1))
                if isinstance(self.spec, MultiOutput)
                else self.plan[clamp]
            )
            for i, step in enumerate(step_ids):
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

    def _recursive_numeric(
        self, panel: Panel, lagged: _RecursiveFeatures, h: int, model: _EstimatorSet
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
        self.unseen = ids_frame[list(panel.keys)][lagged.first].with_columns(
            pl.lit(0, pl.UInt32).alias("unseen")
        )
        positions = pl.int_ranges(lagged.first, lagged.first + h, eager=True).explode()
        return ids_frame[positions].with_columns(pl.Series("pred", forecast.ravel()))

    def predict(
        self,
        panel: Panel,
        h: int,
        quantiles: Sequence[float] | None = None,
        *,
        errors: pl.DataFrame | None = None,
    ) -> pl.DataFrame:
        if not isinstance(self.spec, Recursive) and h > self.h:
            raise ValueError("Requested horizon exceeds fitted horizon, increase h during fit")
        ids = _id(panel)
        names = list(dict.fromkeys([*ids, *self.names, *(self.spec.by or ())]))
        parts = []
        if isinstance(self.spec, Recursive):
            # Only the target changes as each new step feeds the following
            # lag expressions. A panel update rebuilds the ordered grid.
            if panel is self.training and self.tail is not None and h == self.h:
                grid = self.tail.clone()
            else:
                grid = panel._indexed().filter(pl.col("__step") <= h).drop("cutoff").collect()
            if grid[panel.target].dtype != pl.Float64:
                grid = grid.with_columns(pl.col(panel.target).cast(pl.Float64))
            lookback = (
                None if self.spec.lookback is None else _positive(self.spec.lookback, panel.freq)
            )
            lagged = _RecursiveFeatures.prepare(panel, grid, self.spec.features, h, lookback)
            if lagged is not None and not self.spec.by and not quantiles and errors is None:
                model = self.models[1, ()]
                if not model.encoder.categories and model.encoder.names == self.names:
                    return self._recursive_numeric(panel, lagged, h, model)
            for s in range(1, h + 1):
                if lagged is not None:
                    frame = lagged.rows(names, s)
                else:
                    working = grid
                    if self.spec.lookback is not None:
                        keep = _positive(self.spec.lookback, panel.freq)
                        if self.spec.observed == "hold":
                            keep += s - 1
                        history = grid.filter(pl.col("__step") < s).group_by(panel.keys).tail(keep)
                        working = pl.concat([history, grid.filter(pl.col("__step") >= s)]).sort(ids)
                    p = panel.replace(frame=working.drop("__step").lazy())
                    # featurize and _indexed both guarantee key/time ordering.
                    positions = (working["__step"] == s).arg_true()
                    frame = (
                        featurize(p, self.spec.features, observed_step=s, ordered=True)
                        .select(names)
                        .gather(positions)
                        .collect()
                    )
                preds = self._run(frame, ids, 1, quantiles or ())
                if errors is not None:
                    preds = (
                        preds.join(
                            errors, on=ids, how="left", nulls_equal=True, maintain_order="left"
                        )
                        .with_columns((pl.col("pred") + pl.col("error").fill_null(0)).alias("pred"))
                        .drop("error")
                    )
                if self.spec.by:
                    preds = preds.sort(ids)
                parts.append(preds)
                if lagged is not None:
                    lagged.update(s, h, preds["pred"])
                elif s < h:
                    target = grid[panel.target].scatter(
                        (grid["__step"] == s).arg_true(), preds["pred"]
                    )
                    grid = grid.with_columns(target)
        elif isinstance(self.spec, MultiOutput):
            index = panel._indexed()
            future = index.filter(pl.col("__step").is_between(1, h))
            bounded = panel.replace(
                frame=index.filter(pl.col("__step") <= h).drop("cutoff", "__step")
            )
            frame = (
                featurize(bounded, self.spec.features, ordered=True)
                .select(names)
                .join(
                    future.filter(pl.col("__step") == 1).select(ids),
                    on=ids,
                    how="semi",
                    nulls_equal=True,
                )
                .collect()
            )
            _clean(frame, self.names)
            times = future.select(*ids, "__step").collect()
            for group, df in _groups(frame, self.spec.by or (), self.merged).items():
                if (1, group) not in self.models:
                    raise ValueError(f"No fitted estimator for group {group}, refit the model")
                model = self.models[1, group]
                X, unseen = model.encoder.encode(df)
                values = np.asarray(model.point.predict(X), dtype=float)
                if values.size != len(df) * self.h:
                    raise ValueError(f"MultiOutput estimator must predict {self.h} values per row")
                values = values.reshape(len(df), self.h)[:, :h]
                wide = df.select(panel.keys).with_columns(
                    unseen,
                    pl.Series("pred", values).arr.to_list(),
                    pl.int_ranges(1, h + 1).alias("__step"),
                )
                long = wide.explode("pred", "__step")
                parts.append(
                    times.join(long, on=[*panel.keys, "__step"], nulls_equal=True).drop("__step")
                )
        elif panel is self.training and h == self.h and self.future_rows:
            for clamp, frame in self.future_rows.items():
                parts.append(self._run(frame, ids, clamp, quantiles or ()))
        else:
            # All horizon models use the same time-ordered input. Materialize
            # the grid once so each clamp only rebuilds the features.
            grid = panel._indexed().filter(pl.col("__step") <= h).drop("cutoff").collect()
            offsets = grid["__step"]
            p = panel.replace(frame=grid.drop("__step"))
            for clamp, forecast_steps in self.plan.items():
                selected = [s for s in forecast_steps if s <= h]
                if not selected:
                    continue
                positions = offsets.is_in(selected).arg_true()
                frame = (
                    featurize(p, self.spec.features, step=clamp, ordered=True)
                    .select(names)
                    .gather(positions)
                    .collect()
                )
                parts.append(self._run(frame, ids, clamp, quantiles or ()))
        if not parts:
            raise ValueError("No requested Direct steps inside this horizon")
        result = pl.concat(parts)
        self.unseen = result.group_by(panel.keys).agg(pl.col("unseen").sum())
        return result.drop("unseen").sort(ids)
