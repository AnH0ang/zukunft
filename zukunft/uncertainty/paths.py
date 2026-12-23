"""Simulate bounded batches of forecasts and summarize them as quantiles."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, get_args

import numpy as np
import polars as pl

from zukunft.frames import identity, qname
from zukunft.frames.batches import series_batches
from zukunft.models.combined import BaseNamedModel

from .sampling import Dependence, ErrorDistribution, PathSampler

if TYPE_CHECKING:
    from zukunft.forecaster import Fitted
    from zukunft.panel import Panel


def path_quantiles(pred: pl.DataFrame, paths: pl.DataFrame, q: tuple[float, ...]) -> pl.DataFrame:
    """Attach empirical quantiles from the simulated paths to each forecast."""
    on = identity(pred)
    dist = paths.group_by(on).agg(
        [pl.col("pred").quantile(v, interpolation="linear").alias(qname(v)) for v in q]
    )
    return pred.join(dist, on=on, how="left", nulls_equal=True)


def sample(
    fitted: Fitted,
    panel: Panel,
    n: int,
    h: int,
    seed: int | None,
    dependence: Dependence,
    errors: ErrorDistribution,
    update: bool,
) -> Iterator[pl.DataFrame]:
    """Yield forecast trajectories in bounded batches."""
    if n < 1 or dependence not in get_args(Dependence):
        raise ValueError("sample requires positive n and joint or independent dependence")
    if panel.roles != fitted.panel.roles or panel.freq != fitted.panel.freq:
        raise ValueError("sample data must have the fitted panel roles and frequency")
    if errors not in get_args(ErrorDistribution) or (
        errors != "bootstrap"
        and any(
            not getattr(fit.model, "_parametric_errors", False)
            for fits in fitted._fits.values()
            for fit in fits
        )
    ):
        raise ValueError(
            "parametric errors require statistical models and a supported distribution"
        )
    method = fitted.spec.uncertainty
    method.check_request(fitted, h, ())
    seed = method.seed if seed is None else seed
    rng = np.random.default_rng(seed)
    if fitted.spec.reconciles:
        stage = fitted.spec.adjustments[-1]
        if stage.reconciles is True and stage.intervals_method is not None:
            from zukunft.hierarchy.probabilistic import reconcile_paths

            if not method._native or errors != "bootstrap":
                raise ValueError("intervals_method requires the default uncertainty and errors")
            yield reconcile_paths(stage, fitted, panel, n, h, rng, dependence == "joint", update)
            return
    point = fitted.predict_raw(panel, h, (), update).sort(*panel.keys, "model", "step")
    joint = dependence == "joint"
    if not len(point):
        yield point.with_columns(sample=pl.lit(0, pl.UInt32))
        return
    sample_batch = getattr(method, "sample_batch", None)
    can_split = not fitted.spec.uses_multiple_series and (
        sample_batch is not None
        or all(
            getattr(fit.model, "_split_paths", False)
            for fits in fitted._fits.values()
            for fit in fits
        )
    )
    batches = series_batches(point, panel) if can_split else iter([point])
    if sample_batch is not None:
        for batch in batches:
            stream = np.random.default_rng(seed) if joint else rng
            yield sample_batch(fitted, panel, fitted.adjust(batch, panel), n, stream, joint).select(
                *point.columns, "sample"
            )
        return

    # A joint draw indexes the same dates for every batch. Each independent
    # model has its own stream so interleaving batches never changes its draws.
    common = rng.random((n, h))
    samplers = {
        name: PathSampler(
            fitted=fitted,
            name=name,
            panel=panel,
            errors=errors,
            update=update,
            joint=joint,
            common=common,
            rng=np.random.default_rng(rng.integers(2**63)),
        )
        for name in fitted._fits
    }
    for batch in batches:
        yield simulate_batch(fitted, panel, batch, samplers)


def simulate_batch(
    fitted: Fitted,
    panel: Panel,
    point: pl.DataFrame,
    samplers: dict[str, PathSampler],
) -> pl.DataFrame:
    """Simulate one batch of paths and apply the fitted forecast adjustments."""
    paths: dict[str, pl.DataFrame] = {}
    for name, model in fitted.spec.models.items():
        if isinstance(model, BaseNamedModel):
            members = pl.concat([paths[key] for key in model.members])
            paths[name] = fitted.combine_members(name, model, members, panel)
            continue

        selected = point.filter(pl.col("model") == name)
        chunks = [
            chunk.select(*point.columns, "sample")
            for fit in fitted._fits[name]
            for chunk in samplers[name].simulate(fit, selected)
        ]
        if chunks:
            paths[name] = pl.concat(chunks)
    return fitted.adjust(pl.concat(list(paths.values())), panel)
