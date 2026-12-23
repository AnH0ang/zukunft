"""Fit a single regressor with a matrix of targets."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import polars as pl
from attrs import frozen

from .fitted import FittedTabular
from .frames import GroupKey
from .window import HorizonWindow


@frozen(kw_only=True, slots=False)
class MultiOutput(HorizonWindow):
    """Fit a single regressor with a matrix of targets.

    Each training row pairs the features at the first forecast step with
    a complete window of future targets, one column per step. The fitted
    regressor predicts all steps in one call. Shorter forecasts keep only
    the requested prefix of the output.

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

    References
    ----------
    [Souhaib Ben Taieb et al. (2010). "Multiple-output modeling for
    multi-step-ahead time series forecasting"](https://doi.org/10.1016/j.neucom.2009.11.030).
    """

    def importance_steps(self, fitted: FittedTabular, clamp: int) -> Sequence[int]:
        """Report feature importance for every output of the fitted regressor."""
        return range(1, fitted.h + 1)

    def labels(self, df: pl.DataFrame, targets: list[str]) -> np.ndarray:
        """Extract a target matrix with one column per horizon step."""
        # Keep a two-dimensional array even for a horizon of one.
        return df.select(targets).to_numpy()

    def predict_window(
        self, fitted: FittedTabular, group: GroupKey, frame: pl.DataFrame, h: int
    ) -> tuple[np.ndarray, pl.Series]:
        """Predict the full horizon once and keep the requested steps."""
        model = fitted.models[1, group]
        X, unseen = model.encoder.encode(frame)
        values = np.asarray(model.point.predict(X), dtype=float)
        if values.size != len(frame) * fitted.h:
            raise ValueError(f"MultiOutput estimator must predict {fitted.h} values per row")
        return values.reshape(len(frame), fitted.h)[:, :h], unseen
