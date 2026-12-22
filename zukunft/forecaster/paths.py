"""Shared sampling, trajectories and forecast distributions."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Literal, get_args

import numpy as np
import polars as pl
from attrs import define, field

from ..base.batches import series_batches
from ..base.frames import identity, qname
from ..models.combined import BaseNamedModel
from ..panel import Panel
from . import engine

if TYPE_CHECKING:
    from .fitted import Fitted


Dependence = Literal["joint", "independent"]
ErrorDistribution = Literal["bootstrap", "normal", "t", "laplace", "skew_normal", "ged"]


def path_quantiles(pred: pl.DataFrame, paths: pl.DataFrame, q: tuple[float, ...]) -> pl.DataFrame:
    """Attach empirical quantiles from the simulated paths to each forecast."""
    on = identity(pred)
    dist = paths.group_by(on).agg(
        [pl.col("pred").quantile(v, interpolation="linear").alias(qname(v)) for v in q]
    )
    return pred.join(dist, on=on, how="left", nulls_equal=True)


def draw_errors(x: np.ndarray, kind: ErrorDistribution, uniform: np.ndarray) -> np.ndarray:
    """Turn uniform draws into errors sampled from the fitted distribution."""
    if not len(x):
        raise ValueError("sample needs residuals. Provide more history or use conformal")
    if kind == "bootstrap":
        return x[np.minimum((uniform * len(x)).astype(int), len(x) - 1)]
    if not np.ptp(x):
        return np.full_like(uniform, x[0])
    from scipy import stats

    dist = {
        "normal": stats.norm,
        "t": stats.t,
        "laplace": stats.laplace,
        "skew_normal": stats.skewnorm,
        "ged": stats.gennorm,
    }[kind]
    return dist.ppf(np.clip(uniform, np.finfo(float).eps, 1 - np.finfo(float).eps), *dist.fit(x))


def sample_frame(part: pl.DataFrame, errors: np.ndarray) -> pl.DataFrame:
    """Add one trajectory of errors per sample to a point forecast."""
    return (
        pl.DataFrame({"sample": np.arange(len(errors), dtype=np.uint32)})
        .join(part, how="cross")
        .with_columns((pl.col("pred") + pl.Series(errors.ravel())).alias("pred"))
    )


def fitted_residuals(fit: engine.FittedModel, joint: bool) -> pl.DataFrame:
    """Collect training innovations on the model scale, aligning dates for joint draws."""
    p = fit.panel
    ids = [*p.keys, p.time]
    predictions = fit.raw_insample()
    actual = p.frame.select(*ids, pl.col(p.target).cast(pl.Float64).alias("actual"))
    errors = (
        predictions.lazy()
        .join(actual, on=ids, nulls_equal=True)
        .select(*ids, (pl.col("actual") - pl.col("pred")).alias("error"))
        .filter(pl.col("error").is_finite())
        .sort(ids)
        .collect()
    )
    if joint:
        count = predictions.select(pl.struct(*p.keys).n_unique()).item()
        errors = errors.filter(pl.len().over(p.time) == count)
        if not len(errors):
            raise ValueError(
                "joint sampling needs common residual dates. Try dependence='independent'"
            )
    return errors


@define(eq=False)
class PathSampler:
    """One model's random stream and residual pools, reused across series batches."""

    name: str
    fitted: Fitted
    panel: Panel
    errors: ErrorDistribution
    update: bool
    joint: bool
    common: np.ndarray
    rng: np.random.Generator
    residuals: dict[int, dict[tuple[object, ...], pl.DataFrame]] = field(factory=dict)

    @property
    def n(self) -> int:
        """Number of trajectories in the batch."""
        return self.common.shape[0]

    @property
    def h(self) -> int:
        """Number of steps per trajectory."""
        return self.common.shape[1]

    def innovations(self, fit: engine.FittedModel, base: pl.DataFrame) -> pl.DataFrame:
        """Draw one innovation per series, sample and step."""
        p = self.panel
        ids = [*p.keys, p.time]
        if id(fit) not in self.residuals:
            self.residuals[id(fit)] = fitted_residuals(
                fit, self.joint and self.errors == "bootstrap"
            ).partition_by(p.keys, as_dict=True)
        pools = self.residuals[id(fit)]
        draws = []
        for key, part in base.sort(ids).partition_by(p.keys, as_dict=True).items():
            if key not in pools:
                raise ValueError(
                    f"{self.name} sample has no residuals for {key}. Use conformal transfer or refit"
                )
            udraw = self.common if self.joint else self.rng.random(self.common.shape)
            innovations = draw_errors(pools[key]["error"].to_numpy(), self.errors, udraw)
            draws.append(
                sample_frame(part.with_columns(pred=pl.lit(0.0)), innovations).select(
                    *ids, "sample", pl.col("pred").alias("error")
                )
            )
        return pl.concat(draws)

    def resample(self, point: pl.DataFrame, scores: pl.DataFrame) -> pl.DataFrame:
        """Add entire backtest error paths to the requested point forecasts."""
        p = self.panel
        if self.joint:
            complete = (
                scores.group_by("fold")
                .agg(pl.col("error").is_finite().fill_null(False).all().alias("_valid"))
                .filter("_valid")
            )
            scores = scores.join(complete, on="fold", how="semi")
        groups = scores.partition_by(p.keys, as_dict=True)
        results = []
        for key, part in point.partition_by(p.keys, as_dict=True).items():
            if key not in groups:
                raise ValueError(f"{self.name} needs complete backtest error paths for {key}")
            part = part.sort("step")
            matrix = groups[key].pivot(on="step", index="fold", values="error").sort("fold")
            errors = matrix.select([str(step) for step in part["step"]]).drop_nulls().to_numpy()
            if not len(errors):
                raise ValueError(f"{self.name} sample needs complete residual paths")
            draw = self.common[:, 0] if self.joint else self.rng.random(self.n)
            results.append(sample_frame(part, errors[(draw * len(errors)).astype(int)]))
        return pl.concat(results)


def sample(
    f: Fitted,
    p: Panel,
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
    if p.roles != f.panel.roles or p.freq != f.panel.freq:
        raise ValueError("sample data must have the fitted panel roles and frequency")
    if errors not in get_args(ErrorDistribution) or (
        errors != "bootstrap"
        and any(
            not getattr(fit.model, "_parametric_errors", False)
            for fits in f._fits.values()
            for fit in fits
        )
    ):
        raise ValueError(
            "parametric errors require statistical models and a supported distribution"
        )
    u = f.spec.uncertainty
    u.check_request(f, h, ())
    seed = u.seed if seed is None else seed
    rng = np.random.default_rng(seed)
    point = f.predict_raw(p, h, (), update).sort(*p.keys, "model", "step")
    joint = dependence == "joint"
    if not len(point):
        yield point.with_columns(sample=pl.lit(0, pl.UInt32))
        return
    sample_batch = getattr(u, "sample_batch", None)
    can_split = not f.spec.uses_multiple_series and (
        sample_batch is not None
        or all(
            getattr(fit.model, "_split_paths", False) for fits in f._fits.values() for fit in fits
        )
    )
    batches = series_batches(point, p) if can_split else iter([point])
    if sample_batch is not None:
        for batch in batches:
            stream = np.random.default_rng(seed) if joint else rng
            yield sample_batch(f, p, f.adjust(batch, p), n, stream, joint).select(
                *point.columns, "sample"
            )
        return

    # A joint draw indexes the same dates for every batch. Each independent
    # model has its own stream so interleaving batches never changes its draws.
    common = rng.random((n, h))
    samplers = {
        name: PathSampler(
            fitted=f,
            name=name,
            panel=p,
            errors=errors,
            update=update,
            joint=joint,
            common=common,
            rng=np.random.default_rng(rng.integers(2**63)),
        )
        for name in f._fits
    }
    for batch in batches:
        yield simulate_batch(f, p, batch, samplers)


def simulate_batch(
    f: Fitted,
    p: Panel,
    point: pl.DataFrame,
    samplers: dict[str, PathSampler],
) -> pl.DataFrame:
    """Simulate one batch of paths and apply the fitted forecast adjustments."""
    out: dict[str, pl.DataFrame] = {}
    ids = [*p.keys, p.time]
    for name, model in f.spec.models.items():
        if isinstance(model, BaseNamedModel):
            frame = pl.concat([out[k] for k in model.members])
            out[name] = f.combine_members(name, model, frame, p)
            continue
        sampler = samplers[name]
        selected = point.filter(pl.col("model") == name)
        chunks = []
        for fit in f._fits[name]:
            m = fit.model
            base = (
                selected
                if fit.keys is None
                else selected.join(fit.keys, on=p.keys, how="semi", nulls_equal=True)
            )
            if not len(base):
                continue
            if getattr(getattr(m, "capabilities", None), "sampling", False) and hasattr(
                fit.data, "draw"
            ):
                for i in range(sampler.n):
                    draw = fit.predict(
                        p, sampler.h, (), sampler.update, seed=int(sampler.rng.integers(2**31))
                    )
                    chunks.append(
                        base.drop("pred")
                        .join(draw, on=ids, nulls_equal=True)
                        .with_columns(sample=pl.lit(i, pl.UInt32))
                    )
            elif hasattr(m, "sample_paths"):
                chunks.append(m.sample_paths(sampler, fit, base))
            else:
                raise ValueError(
                    f"{name} sample requires conformal or a model with a sampling distribution"
                )
        if chunks:
            out[name] = pl.concat([c.select(*point.columns, "sample") for c in chunks])
    return f.adjust(pl.concat(list(out.values())), p)
