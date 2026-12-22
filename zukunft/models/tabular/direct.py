"""Fit one independent regressor per horizon step or block."""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import polars as pl
from attrs import converters, field, frozen

from zukunft.features import iter_features, rolling_source
from zukunft.features.plan import reusable_expr
from zukunft.panel import Panel

from .base import Tabular
from .estimators import adapter
from .fitted import FittedTabular
from .frames import forecast_positions, positive_steps, shared_features, training_grid


@frozen(kw_only=True, slots=False)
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
    """

    block: int | str = 1
    steps: tuple[int | str, ...] | None = field(default=None, converter=converters.optional(tuple))

    # Horizon models consume whole matrices. Preserve column layout for
    # backends that accept it.
    _column_major = True

    def __attrs_post_init__(self) -> None:
        """Check the selected steps and block width."""
        super().__attrs_post_init__()
        if self.steps is not None and (
            self.block != 1 or not self.steps or len(set(self.steps)) != len(self.steps)
        ):
            raise ValueError("Direct steps must be nonempty and unique, with no block")
        if isinstance(self.block, int) and self.block < 1:
            raise ValueError("Direct block must be positive or 'all'")

    def plan(self, p: Panel, h: int) -> dict[int, list[int]]:
        """Group horizon steps by the last step in each estimator's block."""
        if self.steps:
            chosen = sorted(positive_steps(x, p.freq) for x in self.steps)
            if chosen[-1] > h or len(set(chosen)) != len(chosen):
                raise ValueError("Direct steps must be distinct and inside h")
            return {n: [n] for n in chosen}
        width = h if self.block == "all" else positive_steps(self.block, p.freq)
        return {
            min(i + width, h): list(range(i + 1, min(i + width, h) + 1)) for i in range(0, h, width)
        }

    def clamp(self, panel: Panel, step: int, h: int | None) -> int:
        """Return the last step of the block that contains the requested step."""
        if not h:
            return step
        return next(end for end, block in self.plan(panel, h).items() if step in block)

    def check_quantile(self, q: float) -> None:
        """Check that the estimator can optimize the requested quantile."""
        adapter(self.estimator).quantile_params(q)

    def training_frames(self, fitted: FittedTabular) -> Iterator[tuple[int, pl.DataFrame]]:
        """Build each block's training rows and cache reusable future features."""
        if len(fitted.plan) == 1:
            yield from super().training_frames(fitted)
            return
        panel, names, h = fitted.training, fitted.names, fitted.h
        grid = training_grid(panel, h)
        training = panel.replace(frame=grid)
        shared = shared_features(training, self.features, names, fitted.plan)
        positions = None
        cache_future = bool(panel.known and panel._masked is not None)
        if not cache_future and grid["__step"].max() == h:
            cache_future = all(reusable_expr(expr) for expr, _ in iter_features(self.features))
        if cache_future and rolling_source(panel) is None:
            positions = forecast_positions(grid, fitted.plan)
        for clamp in fitted.plan:
            features = None
            if positions is not None:
                # The feature pass for training already evaluated the future
                # covariates on this grid. Keep only the rows assigned
                # to this estimator, never the full training matrix.
                matrix = self.feature_inputs(training, names, clamp, shared=shared).collect(
                    engine="in-memory"
                )
                fitted.future_rows[clamp] = matrix[positions[clamp]]
                features = matrix.lazy()
            elif shared is not None:
                features = self.feature_inputs(training, names, clamp, shared=shared)
            rows = self.training_rows(training, names, clamp, h, indexed=True, features=features)
            yield clamp, rows.collect(engine="in-memory")

    def predict_steps(
        self,
        fitted: FittedTabular,
        panel: Panel,
        h: int,
        quantiles: Sequence[float],
        errors: pl.DataFrame | None,
    ) -> pl.DataFrame:
        """Predict each block, reusing cached features for the original horizon."""
        if panel is fitted.training and h == fitted.h and fitted.future_rows:
            parts = [
                fitted.predict_groups(frame, [*panel.keys, panel.time], clamp, quantiles)
                for clamp, frame in fitted.future_rows.items()
            ]
            return fitted.combine_predictions(panel, parts)
        return super().predict_steps(fitted, panel, h, quantiles, errors)
