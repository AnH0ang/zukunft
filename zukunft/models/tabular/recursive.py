"""Feed each prediction back into the feature plan for the next step."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from attrs import field, frozen, validators

from zukunft.features import RecursiveFeatures, featurize, lag_names
from zukunft.models.capabilities import Capabilities
from zukunft.panel import Panel

from .base import Tabular
from .estimators import adapter
from .fitted import EstimatorSet, FittedTabular
from .frames import positive_steps, training_grid, validate_finite

if TYPE_CHECKING:
    from zukunft.forecaster.engine import FittedModel
    from zukunft.uncertainty.sampling import PathSampler


def _same_values(full: pl.Series, tail: pl.Series) -> bool:
    if full.equals(tail):
        return True
    if not full.dtype.is_float() or not full.is_null().equals(tail.is_null()):
        return False
    # Floating rolling sums can differ by a few rounding units when
    # an earlier value enters and leaves the full-history window.
    eps = np.finfo(np.float32 if full.dtype == pl.Float32 else np.float64).eps
    return full.is_close(tail, rel_tol=float(16 * eps), nans_equal=True).all()


@frozen(kw_only=True, slots=False)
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
    """

    lookback: int | str | None = None
    observed: str | None = field(default=None, validator=validators.in_((None, "hold")))

    _capabilities = Capabilities(requires_h=False, sampling=True)
    _history_only = True
    _split_paths = False

    def validate_roles(self, panel: Panel) -> None:
        """Check group keys and require a hold policy for lagged observations."""
        super().validate_roles(panel)
        if self.observed != "hold" and any(
            col in panel.observed for col, _ in lag_names(self.features).values()
        ):
            raise ValueError('Recursive observed lags require observed="hold" or zk.models.Direct')

    def training_frames(self, fitted: FittedTabular) -> Iterator[tuple[int, pl.DataFrame]]:
        """Build one-step training rows and validate any lookback limit."""
        if self.lookback is None:
            yield from super().training_frames(fitted)
            return
        panel, names, h = fitted.training, fitted.names, fitted.h
        indexed = panel.replace(frame=training_grid(panel, h))
        n = positive_steps(self.lookback, panel.freq)
        training, features, fitted.tail = self.checked_history(
            indexed, names, n, h, complete=panel._starts is not None
        )
        yield (
            1,
            self.training_rows(training, names, 1, h, indexed=True, features=features).collect(),
        )

    def checked_history(
        self, p: Panel, names: tuple[str, ...], n: int, h: int, *, complete: bool
    ) -> tuple[Panel, pl.LazyFrame, pl.DataFrame]:
        """Verify that truncating history preserves the final feature row per series."""
        history = p.frame.filter(pl.col("__step") <= 0).collect()
        training = p.replace(frame=history)
        matrix = self.feature_inputs(training, names, 1).collect(engine="in-memory")

        if complete:
            # Validated expanding histories have one observation at each
            # timestamp through step zero, including shorter series.
            ends = (history["__step"] == 0).arg_true()
            bounded = p.frame.filter(pl.col("__step") >= -n).collect()
            retained = bounded.filter(pl.col("__step") <= 0)
            last = (retained["__step"] == 0).arg_true()
        else:
            # A series may end before the cutoff. Find its last actual row.
            key = pl.col(p.keys[0]) if len(p.keys) == 1 else pl.struct(p.keys)
            ends = history.select(
                key.rle().struct.field("len").cast(pl.Int64).cum_sum() - 1
            ).to_series()
            starts = (ends - n).clip(lower_bound=(ends + 1).shift(1, fill_value=0))
            rows = pl.int_ranges(starts, ends + 1, eager=True).explode()
            retained = history[rows]
            last = (ends + 1 - starts).cum_sum() - 1
            future = p.frame.filter(pl.col("__step").is_between(1, h)).collect()
            bounded = pl.concat([retained, future]).sort([*p.keys, p.time])

        full = matrix[ends]
        tail = (
            self.feature_inputs(p.replace(frame=retained), names, 1)
            .gather(last)
            .collect(engine="in-memory")
        )
        if not all(_same_values(full[c], tail[c]) for c in full.columns):
            raise ValueError(
                "Recursive lookback changes the last feature row, increase lookback or use None"
            )

        # These rows were already gathered for validation. Retain the
        # bounded grid so prediction on the same panel avoids collecting
        # the full history again. Updates always use their new panel.
        return training, matrix.lazy(), bounded

    def predict_numeric(
        self,
        fitted: FittedTabular,
        panel: Panel,
        lagged: RecursiveFeatures,
        h: int,
        model: EstimatorSet,
    ) -> pl.DataFrame:
        """Forecast from numeric inputs by updating the target lags at each step."""
        ids = [*panel.keys, panel.time]
        names = list(model.encoder.names)
        backend = adapter(model.point)
        series = len(lagged.first)
        forecast = np.empty((series, h))

        def matrix(frame: pl.DataFrame) -> np.ndarray:
            if all(dtype.is_float() for dtype in frame.dtypes):
                values = frame.to_numpy(order="c", writable=True)
                if not np.isfinite(values).all():
                    # Preserve permitted nulls and reject explicit NaN / inf.
                    validate_finite(frame, names)
                return values.astype(model.encoder.dtype, copy=False)
            validate_finite(frame, names)
            return model.encoder.encode(frame)[0]

        inputs = None
        feedback: list[tuple[int, int]] = []
        # Float matrices can hold null placeholders until predictions arrive.
        if (
            lagged.pointwise
            and not lagged.expressions
            and np.dtype(model.encoder.dtype).kind == "f"
        ):
            # One row per forecast, with only target lags left to update.
            # Encode the matrix once and fill those columns in place.
            inputs = matrix(lagged.frame[names]).reshape(series, h, len(names))
            feedback = [
                (i, lagged.distances[name])
                for i, name in enumerate(names)
                if name in lagged.distances
            ]
        for s in range(1, h + 1):
            if inputs is not None:
                X = np.ascontiguousarray(inputs[:, s - 1])
            else:
                X = matrix(lagged.rows(names, s))
            values = backend.predict(X)
            predicted = values if values.ndim == 1 else values[:, 0]
            if predicted.shape != (series,):
                raise ValueError("Recursive estimator must return one prediction per series")
            forecast[:, s - 1] = predicted
            if inputs is None:
                lagged.update(s, h, pl.Series("pred", predicted))
            else:
                if not np.isfinite(predicted).all() and any(s + k <= h for _, k in feedback):
                    raise ValueError("A recursive prediction used as an input is not finite")
                for i, lag in feedback:
                    if s + lag <= h:
                        inputs[:, s + lag - 1, i] = predicted

        ids_frame = lagged.frame[ids]
        fitted.unseen = ids_frame[list(panel.keys)][lagged.first].with_columns(
            pl.lit(0, pl.UInt32).alias("unseen")
        )
        if not lagged.pointwise:
            positions = pl.int_ranges(lagged.first, lagged.first + h, eager=True).explode()
            ids_frame = ids_frame[positions]
        return ids_frame.with_columns(pl.Series("pred", forecast.ravel()))

    def _step_features(
        self,
        panel: Panel,
        grid: pl.DataFrame,
        names: list[str],
        step: int,
        lookback: int | None,
    ) -> pl.DataFrame:
        """Rebuild the feature grid for plans that cannot update lags in place."""
        if lookback is not None:
            keep = lookback + step - 1 if self.observed == "hold" else lookback
            history = grid.filter(pl.col("__step") < step).group_by(panel.keys).tail(keep)
            future = grid.filter(pl.col("__step") >= step)
            grid = pl.concat([history, future]).sort(*panel.keys, panel.time)
        # Both plans order rows by key and time.
        positions = (grid["__step"] == step).arg_true()
        current = panel.replace(frame=grid.drop("__step"))
        return (
            featurize(current, self.features, observed_step=step, ordered=True)
            .select(names)
            .gather(positions)
            .collect()
        )

    def predict_steps(
        self,
        fitted: FittedTabular,
        panel: Panel,
        h: int,
        quantiles: Sequence[float],
        errors: pl.DataFrame | None,
    ) -> pl.DataFrame:
        """Feed each prediction and any supplied error into the next step's features."""
        ids = [*panel.keys, panel.time]
        names = fitted.prediction_columns(panel)
        parts = []
        # Only the target changes as each new step feeds the following
        # lag expressions. A panel update rebuilds the ordered grid.
        if panel is fitted.training and fitted.tail is not None and h == fitted.h:
            grid = fitted.tail.clone()
        else:
            grid = panel.indexed().filter(pl.col("__step") <= h).drop("cutoff").collect()
        if grid[panel.target].dtype != pl.Float64:
            grid = grid.with_columns(pl.col(panel.target).cast(pl.Float64))
        lookback = None if self.lookback is None else positive_steps(self.lookback, panel.freq)
        lagged = RecursiveFeatures.prepare(panel, grid, self.features, h, lookback)
        if lagged is not None and not self.by and not quantiles and errors is None:
            model = fitted.models[1, ()]
            if not model.encoder.categories and model.encoder.names == fitted.names:
                return self.predict_numeric(fitted, panel, lagged, h, model)
        for s in range(1, h + 1):
            if lagged is not None:
                frame = lagged.rows(names, s)
            else:
                frame = self._step_features(panel, grid, names, s, lookback)
            preds = fitted.predict_groups(frame, ids, 1, quantiles)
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
        return fitted.combine_predictions(panel, parts)

    def sample_paths(
        self, sampler: PathSampler, fit: FittedModel, base: pl.DataFrame
    ) -> pl.DataFrame:
        """Simulate forecast paths by feeding sampled innovations back into the model."""
        samples = sampler.innovations(fit, base)
        p, h = sampler.panel, sampler.h
        ids = [*p.keys, p.time]
        chunks = []
        for i, e in enumerate(samples.sort("sample").partition_by("sample")):
            y = fit.predict(p, h, (), sampler.update, errors=e.drop("sample"))
            chunks.append(
                base.drop("pred")
                .join(y, on=ids, nulls_equal=True)
                .with_columns(sample=pl.lit(i, pl.UInt32))
            )
        return pl.concat(chunks)
