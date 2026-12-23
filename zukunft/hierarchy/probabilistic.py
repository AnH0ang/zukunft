"""Simulate joint forecast distributions before enforcing aggregation constraints."""

from __future__ import annotations

from statistics import NormalDist
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from zukunft import _kernels
from zukunft.panel import Panel, step_distance

from .forecasts import SummingMatrix
from .projection import shrink_covariance
from .reconciliation import Reconciliation

if TYPE_CHECKING:
    from zukunft.forecaster import Fitted


def _correlate(draws: np.ndarray, errors: np.ndarray, shrink: bool) -> np.ndarray:
    # Preserve the model's horizon-specific marginal scales. Zero-variance
    # errors supply no evidence of correlation with any other node.
    covariance = shrink_covariance(errors) if shrink else np.atleast_2d(np.cov(errors))
    scale = np.sqrt(np.diag(covariance))
    scale[scale == 0] = 1
    correlation = covariance / np.outer(scale, scale)
    np.fill_diagonal(correlation, 1)
    # Eigenvectors also handle singular covariances from coherent residuals.
    values, vectors = np.linalg.eigh(correlation)
    # The symmetric root is invariant to arbitrary eigenvector sign changes.
    root = (vectors * np.sqrt(np.maximum(values, 0))) @ vectors.T
    return (root @ draws.reshape(len(draws), -1)).reshape(draws.shape)


def _bootstrap(
    errors: np.ndarray,
    dates: pl.DataFrame,
    panel: Panel,
    h: int,
    n: int,
    rng: np.random.Generator,
    joint: bool,
) -> np.ndarray:
    time = pl.col(panel.time)
    span = step_distance(time, time.shift(1 - h), panel.freq, panel.dtype)
    valid = dates.select((span == h - 1).arg_true()).to_series().to_numpy()
    if not len(valid):
        raise ValueError("bootstrap requires a complete residual block of length h")
    starts = rng.choice(valid, (1 if joint else len(errors), n))
    positions = starts[:, None, :] + np.arange(h)[None, :, None]
    return errors[np.arange(len(errors))[:, None, None], positions]


def _permbu(
    stage: Reconciliation,
    index: SummingMatrix,
    draws: np.ndarray,
    errors: np.ndarray,
    rng: np.random.Generator,
) -> None:
    n = draws.shape[2]
    leaves = index.leaves["_i"].to_numpy()
    bottom = draws[leaves]
    dates = rng.choice(errors.shape[1], n, replace=n > errors.shape[1])
    # At each higher level reorder whole subtrees by their aggregate
    # ranks, preserving dependence already established among descendants.
    for level in reversed(stage.hier.levels):
        rows = index.rows(level)
        if len(rows) == 1:
            break
        groups = index.matrix[rows, :].tocsc().indices
        ranks = errors[rows][:, dates]
        result = _kernels.permute_samples(
            bottom.ravel().tolist(), ranks.ravel().tolist(), groups.tolist(), n
        )
        bottom = np.asarray(result).reshape(bottom.shape)
    draws[leaves] = bottom


def reconcile_paths(
    stage: Reconciliation,
    fitted: Fitted,
    panel: Panel,
    n: int,
    h: int,
    rng: np.random.Generator,
    joint: bool,
    update: bool,
) -> pl.DataFrame:
    """Draw on the original target scale, then apply all adjustments to each path."""
    method = stage.intervals_method
    if not joint and method == "permbu":
        raise ValueError("permbu requires joint sampling")
    quantiles = () if method == "bootstrap" else (0.1, 0.9)
    point = fitted.predict_raw(panel, h, quantiles, update)
    if point.is_empty():
        return point.drop("q0.1", "q0.9", strict=False).with_columns(sample=pl.lit(0, pl.UInt32))
    index = SummingMatrix.from_frame(stage.hier, point, ["model", "cutoff", panel.time, "step"])
    m = len(index.nodes)
    correlated = joint and stage.covariance_type != "diagonal"
    residuals = None
    if method != "normality" or correlated:
        residuals = (
            fitted.residuals()
            .join(index.nodes, on=index.keys, nulls_equal=True)
            .filter(pl.col("residual").is_finite())
            .filter(pl.len().over("model", panel.time) == m)
            .sort(panel.time, "_i")
        )
    parts = []
    for block in point.partition_by("model"):
        block = block.join(index.nodes, on=index.keys, nulls_equal=True).sort("_i", "step")
        aligned = errors = None
        if residuals is not None:
            aligned = residuals.filter(pl.col("model") == block["model"][0])
            errors = aligned["residual"].to_numpy().reshape(-1, m).T
            if method != "bootstrap" and errors.shape[1] < 2:
                raise ValueError(f"{method} requires at least two aligned residual dates")
        if method == "bootstrap":
            assert aligned is not None and errors is not None
            dates = aligned.select(panel.time).gather_every(m)
            draws = _bootstrap(errors, dates, panel, h, n, rng, joint)
        else:
            width = (block["q0.9"] - block["q0.1"]).to_numpy()
            if not np.isfinite(width).all() or np.any(width < 0):
                raise ValueError(f"{method} requires finite ordered native interval bounds")
            scale = width.reshape(m, h, 1) / (2 * NormalDist().inv_cdf(0.9))
            draws = rng.standard_normal((m, h, n))
            if correlated:
                assert errors is not None
                draws = _correlate(draws, errors, stage.covariance_type == "shrink")
            draws *= scale
            if method == "permbu":
                assert errors is not None
                _permbu(stage, index, draws, errors, rng)
            block = block.drop("q0.1", "q0.9")
        samples = pl.DataFrame({"sample": np.arange(n, dtype=np.uint32)})
        paths = block.drop("_i").join(samples, how="cross")
        parts.append(paths.with_columns((pl.col("pred") + pl.Series(draws.ravel())).alias("pred")))
    return fitted.adjust(pl.concat(parts), panel)
