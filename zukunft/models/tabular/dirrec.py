"""Fit a separate regressor for each step and feed predictions forward."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import polars as pl
from attrs import frozen

from zukunft.panel import Panel

from .estimators import adapter
from .fitted import FittedTabular
from .frames import GroupKey
from .window import HorizonWindow


@frozen(kw_only=True, slots=False)
class DirRec(HorizonWindow):
    """Train one regressor per horizon step with all earlier steps as inputs.

    All regressors start with the same features and known columns evaluated
    for step one. During fitting, later regressors also receive the actual
    targets from earlier steps in the same complete window. During prediction
    they receive the preceding regressors' forecasts in chronological order.

    Parameters
    ----------
    estimator
        A regressor with fit and predict methods.
    features
        Derived inputs evaluated at the first step of each window.
    transforms
        Ordered transformations applied before fitting and reversed after prediction.
    by
        Key or static columns defining estimator groups.
    min_series
        Minimum series per group. Smaller groups share a pooled estimator.
    history
        Limit training rows per series before forming complete target windows.
    exclude
        Omit the named columns from the estimator input.
    dropna
        Drop rows with null inputs. Incomplete target windows are always removed.
    weight
        Weight expression multiplied by any sample weights at the first step.
    early_stopping
        Optional validation split. Each full window stays on one side of the gap.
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
    DirRec
        Estimator strategy for a Forecaster.

    References
    ----------
    [Antti Sorjamaa and Amaury Lendasse (2006). "Time Series Prediction using
    DirRec Strategy"](https://www.esann.org/sites/default/files/proceedings/legacy/es2006-77.pdf).
    """

    _column_major = True

    def plan(self, p: Panel, h: int) -> dict[int, list[int]]:
        """Allocate a separate estimator for each step."""
        return {step: [step] for step in range(1, h + 1)}

    def estimator_columns(
        self, panel: Panel, names: tuple[str, ...], targets: list[str], step: int
    ) -> tuple[tuple[str, ...], list[str]]:
        """Append one training input for each preceding step."""
        return (*names, *targets[1:step]), targets[:1]

    @staticmethod
    def _step_columns(targets: list[str], step: int) -> list[pl.Expr]:
        # The complete window has the first target under its original name.
        # Give that name to the current label and number all previous targets.
        return [
            pl.exclude(targets),
            *(pl.col(targets[i - 1]).alias(targets[i]) for i in range(1, step)),
            pl.col(targets[step - 1]).alias(targets[0]),
        ]

    def training_frame(self, panel: Panel, step: int = 1, *, h: int | None = None) -> pl.LazyFrame:
        """Inspect one estimator's rows, dated at the first step of the window.

        Set h to the fitted horizon to match the complete training windows.
        It defaults to step. The target column holds the label at step, and
        ``_zk_target_1`` through ``_zk_target_{step-1}`` hold earlier labels.
        """
        horizon = step if h is None else h
        if not 1 <= step <= horizon:
            raise ValueError("DirRec step must be between 1 and h")
        rows = super().training_frame(panel, h=horizon)
        return rows.select(self._step_columns(self.targets(panel, horizon), step))

    def training_frames(self, fitted: FittedTabular) -> Iterator[tuple[int, pl.DataFrame]]:
        """Build the complete windows once and expose only each estimator's prefix."""
        panel, h = fitted.training, fitted.h
        targets = self.targets(panel, h)
        rows = self.training_rows(panel, fitted.names, 1, h).collect()
        for step in fitted.plan:
            yield step, rows.select(self._step_columns(targets, step))

    def predict_window(
        self, fitted: FittedTabular, group: GroupKey, frame: pl.DataFrame, h: int
    ) -> tuple[np.ndarray, pl.Series]:
        """Append preceding forecasts to the first-step features for this group."""
        targets = self.targets(fitted.training, h)
        forecasts = np.empty((len(frame), h))
        model = fitted.models[1, group]
        X, unseen = model.encoder.encode(frame)
        for i in range(h):
            if i:
                # Only numeric columns are appended. All steps see the same categories.
                frame = frame.with_columns(pl.Series(targets[i], forecasts[:, i - 1]))
                model = fitted.models[i + 1, group]
                X, _ = model.encoder.encode(frame)
            prediction = adapter(model.point).predict(X)
            if prediction.shape not in ((len(frame),), (len(frame), 1)):
                raise ValueError("DirRec estimator must return one prediction per series")
            forecasts[:, i] = prediction.ravel()
        return forecasts, unseen
