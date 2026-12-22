"""Residual distributions and random draws for one fitted model."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Literal

import numpy as np
import polars as pl
from attrs import define, field

from zukunft.panel import Panel

if TYPE_CHECKING:
    from zukunft.forecaster import Fitted
    from zukunft.forecaster.engine import FittedModel


Dependence = Literal["joint", "independent"]
ErrorDistribution = Literal["bootstrap", "normal", "t", "laplace", "skew_normal", "ged"]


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


def fitted_residuals(fit: FittedModel, joint: bool) -> pl.DataFrame:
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

    def simulate(self, fit: FittedModel, point: pl.DataFrame) -> Iterator[pl.DataFrame]:
        """Draw trajectories for the series handled by one fit or fallback."""
        if fit.keys is not None:
            point = point.join(fit.keys, on=self.panel.keys, how="semi", nulls_equal=True)
        if point.is_empty():
            return

        capabilities = getattr(fit.model, "capabilities", None)
        if getattr(capabilities, "sampling", False) and hasattr(fit.data, "draw"):
            ids = [*self.panel.keys, self.panel.time]
            grid = point.drop("pred")
            for index in range(self.n):
                seed = int(self.rng.integers(2**31))
                draw = fit.predict(self.panel, self.h, (), self.update, seed=seed)
                yield grid.join(draw, on=ids, nulls_equal=True).with_columns(
                    sample=pl.lit(index, pl.UInt32)
                )
        elif hasattr(fit.model, "sample_paths"):
            yield fit.model.sample_paths(self, fit, point)
        else:
            raise ValueError(
                f"{self.name} sample requires conformal or a model with a sampling distribution"
            )

    def innovations(self, fit: FittedModel, base: pl.DataFrame) -> pl.DataFrame:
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
                    f"{self.name} sample has no residuals for {key}. "
                    "Use conformal transfer or refit"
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
