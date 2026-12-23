"""Fit estimators for each tabular horizon and series group."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from zukunft.features import select_relevant
from zukunft.panel import steps

from .estimators import Encoder, fit_estimator
from .fitted import EstimatorSet, FittedTabular
from .frames import partition_groups, positive_steps, validate_finite

if TYPE_CHECKING:
    from zukunft.splits import Split


def _validation_masks(
    split: Split | None, freq: str, frame: pl.DataFrame, outputs: int
) -> tuple[np.ndarray, np.ndarray] | None:
    """Keep the entire target window on one side of the holdout gap."""
    if split is None:
        return None
    holdout = positive_steps(split.h, freq)
    gap = steps(split.gap, freq)
    first = frame["__step"].to_numpy()
    last = first + outputs - 1
    return last <= -(holdout + gap), first > -holdout


def _fit_group(
    fitted: FittedTabular,
    inputs: tuple[str, ...],
    labels: list[str],
    outputs: int,
    quantiles: Sequence[float],
    frame: pl.DataFrame,
) -> EstimatorSet:
    """Learn a group's feature encoding once for its point and quantile estimators."""
    spec, panel = fitted.spec, fitted.training
    excluded = select_relevant(spec.features, frame, panel.target)
    names = tuple(name for name in inputs if name not in excluded)
    encoder = Encoder.fit(frame, names, spec, column_major=spec._column_major)
    X, _ = encoder.encode(frame)
    y = spec.labels(frame, labels)
    weights = frame["_zk_weight"].to_numpy() if "_zk_weight" in frame else None
    validation = _validation_masks(spec.early_stopping, panel.freq, frame, outputs)
    fit = partial(fit_estimator, spec, encoder, X, y, weights, validation)
    return EstimatorSet(encoder, fit(), {q: fit(q=q) for q in quantiles})


def fit_groups(fitted: FittedTabular, quantiles: Sequence[float]) -> None:
    """Train independent groups in parallel, one horizon block at a time."""
    spec = fitted.spec
    targets = spec.targets(fitted.training, fitted.h)
    for clamp, frame in spec.training_frames(fitted):
        if frame.is_empty():
            raise ValueError(
                f"No training rows for step {clamp}, check lags, history and missing values"
            )
        inputs, labels = spec.estimator_columns(fitted.training, fitted.names, targets, clamp)
        train = partial(_fit_group, fitted, inputs, labels, len(targets), quantiles)
        columns = [*inputs, *labels]
        if "_zk_weight" in frame:
            columns.append("_zk_weight")
        validate_finite(frame, columns)
        groups = partition_groups(frame, spec.by, fitted.merged)
        if len(groups) == 1:
            # Preserve the original training order when all series share one fit.
            trained = [train(frame)]
        else:
            with ThreadPoolExecutor() as pool:
                trained = list(pool.map(train, groups.values()))
        for key, model in zip(groups, trained, strict=True):
            fitted.models[clamp, key] = model
