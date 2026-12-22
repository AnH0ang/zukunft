"""Forecast trajectories on the fitted scale and restore the target scale."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import polars as pl

from zukunft.frames.batches import history, restrict
from zukunft.transforms import apply_transforms, invert_transforms

from .kernels import Settings, kernel_expr

if TYPE_CHECKING:
    from zukunft.forecaster.engine import FittedModel
    from zukunft.uncertainty.sampling import PathSampler

    from .base import Statistical


def sample_paths(
    model: Statistical, sampler: PathSampler, fit: FittedModel, base: pl.DataFrame
) -> pl.DataFrame:
    """Generate forecast trajectories from the fitted states and sampled errors."""
    innovations = sampler.innovations(fit, base)
    panel = restrict(sampler.panel, fit.keys)
    h = sampler.h
    ids = [*panel.keys, panel.time]
    scaled = fit.panel
    state = fit.data
    if sampler.update:
        scaled = apply_transforms(model.transforms, panel, fit.states)
        training = history(scaled, model.inputs(scaled))
        state = model.update_frame(state, training, panel.keys, panel.time, panel.target)
    if model.transforms:
        future = (
            scaled.extend(h)
            .indexed()
            .filter(pl.col("__step").is_between(1, h))
            .select(*ids, *model.known)
            .collect()
        )
        point = model.predict_frame(state, future, panel.keys, panel.time)
        base = base.drop("pred").join(point, on=ids, nulls_equal=True)
    offsets = model.propagate(state, innovations, panel.keys, panel.time, h)
    paths = (
        base.join(offsets, on=ids, nulls_equal=True)
        .with_columns((pl.col("pred") + pl.col("error")).alias("pred"))
        .drop("error")
    )
    return invert_transforms(model.transforms, paths, fit.states, panel)


def propagate(
    settings: Settings,
    state: pl.DataFrame,
    innovations: pl.DataFrame,
    keys: Sequence[str],
    time: str,
    h: int,
) -> pl.DataFrame:
    """Restart the fitted recursion for each sample of h ordered innovations."""
    args = [pl.col("__state"), pl.col("error")]
    expr = kernel_expr("propagate", args, {**settings, "horizon": h})
    return (
        innovations.lazy()
        .join(state.lazy().select(*keys, "__state"), on=keys, how="left", nulls_equal=True)
        .with_columns(expr.over(keys, order_by=["sample", time]).alias("error"))
        .drop("__state")
        .collect()
    )
