"""Calibrate forecast intervals and trajectories from held-out residuals."""

from __future__ import annotations

from collections.abc import Sequence
from math import ceil
from typing import TYPE_CHECKING, Literal

import numpy as np
import polars as pl
from attrs import field, frozen, validators

from zukunft.frames import Names, name_tuple, qname

from .base import Uncertainty, point_only
from .sampling import sample_frame

if TYPE_CHECKING:
    from zukunft.forecaster import Fitted, Forecaster
    from zukunft.panel import Panel
    from zukunft.splits import Split


def series_scales(p: Panel) -> pl.DataFrame:
    """Compute a scale for each series from its available history."""
    hist = p.with_cutoff().filter(pl.col(p.time) <= pl.col("cutoff"))
    return (
        hist.group_by(p.keys)
        .agg(
            pl.col(p.target).abs().mean().replace(0, 1).fill_null(1).alias("_scale"),
            *[pl.col(s).drop_nulls().first() for s in p.static],
        )
        .collect()
    )


@frozen(kw_only=True)
class Conformal(Uncertainty):
    """Pool scaled backtest errors by model, forecast step and optional groups."""

    kind = "conformal"
    cv: int | Split = 4
    by: tuple[str, ...] = field(default=(), converter=name_tuple)
    method: Literal["distribution", "error"] = field(
        default="distribution", validator=validators.in_(("distribution", "error"))
    )
    transfer: bool | None = None

    def check_request(self, fitted: Fitted, h: int, q: tuple[float, ...]) -> None:
        """Require calibration data through the requested horizon."""
        if h > fitted.h:
            raise ValueError("conformal calibration needs a larger fit horizon")

    def calibration(self, fc: Forecaster) -> Forecaster:
        """Generate point forecasts for the inner backtest."""
        return fc.replace(uncertainty=point_only())

    def fit(self, bt: pl.DataFrame, panel: Panel) -> pl.DataFrame:
        """Store the raw and scaled forecast errors for each calibration row."""
        error = pl.col("actual") - pl.col("pred")
        return bt.join(series_scales(panel), on=panel.keys, nulls_equal=True).with_columns(
            error=error, score=error / pl.col("_scale")
        )

    def _offset(self, level: float) -> pl.Expr:
        score = pl.col("score")
        if self.method == "distribution":
            return score.quantile(level, interpolation="linear")
        # A lower/upper endpoint at level has central coverage |2 * level - 1|.
        radius = score.abs().quantile(abs(2 * level - 1), interpolation="linear")
        return ((level > 0.5) - (level < 0.5)) * radius

    def intervals(
        self, f: Fitted, p: Panel, pred: pl.DataFrame, q: Sequence[float]
    ) -> pl.DataFrame:
        """Add calibrated quantiles to point forecasts and enforce constraints."""
        scores = f.state[self.kind]
        groups = list(dict.fromkeys(["model", "step", *self.by]))
        required = ceil(max(1 / min(v, 1 - v) for v in q) - 1e-8)
        counts = scores.group_by(groups).len()
        if not len(counts) or counts.select(pl.col("len").min()).item() < required:
            raise ValueError(
                f"conformal needs at least {required} residuals per pool and step. "
                "Increase cv or pool more series"
            )
        if self.method == "distribution":
            scores = pl.concat([scores, scores.with_columns(-pl.col("score"))])

        offsets = [self._offset(v).alias(qname(v)) for v in q]

        joined = pred.join(series_scales(p), on=p.keys, how="left", nulls_equal=True).join(
            scores.group_by(groups).agg(offsets), on=groups, how="left", nulls_equal=True
        )
        if joined[qname(q[0])].null_count():
            if not self.transfer:
                raise ValueError(
                    "conformal scores missing for new series or steps. Set transfer= or refit"
                )
            joined = joined.join(
                scores.group_by("model", "step").agg(offsets),
                on=["model", "step"],
                how="left",
                suffix="_pool",
            )
            joined = joined.with_columns(
                pl.col(qname(v)).fill_null(pl.col(qname(v) + "_pool")) for v in q
            )
        result = joined.select(
            *pred.columns,
            *[(pl.col("pred") + pl.col("_scale") * pl.col(qname(v))).alias(qname(v)) for v in q],
        )
        return f.adjust(result, p, constraints_only=True)

    def sample_batch(
        self,
        f: Fitted,
        p: Panel,
        point: pl.DataFrame,
        count: int,
        rng: np.random.Generator,
        joint: bool,
    ) -> pl.DataFrame:
        """Draw whole error paths from the relevant calibration pool."""
        scores = f.state[self.kind]

        symmetric = self.method == "distribution"
        signs = rng.choice([-1.0, 1.0], count) if symmetric and joint else np.ones(count)
        ids = list(p.keys)
        idx = [*ids, "model"]
        by = [c for c in self.by if c != "step"]
        groups = idx if joint else [*by, "model"]
        pools = scores.partition_by(groups, as_dict=True)
        scales = series_scales(p).partition_by(ids, as_dict=True)
        common = rng.random(count) if joint else np.empty(0)
        chunks = []
        for key, part in point.partition_by(idx, as_dict=True).items():
            info = scales[key[:-1]]
            group = key if joint else (*[info[c][0] for c in by], key[-1])
            pool = pools.get(group)
            if pool is None and self.transfer:
                pool = scores.filter(pl.col("model") == key[-1])
            if pool is None:
                raise ValueError("sample lacks conformal errors for a series")
            part = part.sort("step")
            matrix = pool.pivot(on="step", index=[*ids, "fold"], values="score").sort("fold", *ids)
            mat = matrix.select([str(v) for v in part["step"]]).drop_nulls().to_numpy()
            if not len(mat):
                raise ValueError("conformal sample requires at least one complete error path")
            draws = common if joint else rng.random(count)
            if symmetric and not joint:
                signs = rng.choice([-1.0, 1.0], count)
            errors = mat[(draws * len(mat)).astype(int)] * info["_scale"][0] * signs[:, None]
            chunks.append(sample_frame(part, errors))
        return f.adjust(pl.concat(chunks), p, constraints_only=True)


def conformal(
    cv: int | Split = 4,
    method: Literal["distribution", "error"] = "distribution",
    by: Names = None,
    transfer: bool | None = None,
) -> Conformal:
    """Calibrate per-step intervals using inner backtest residuals.

    Parameters
    ----------
    cv
        Inner split or number of expanding validation folds.
    method
        Use distribution for quantiles of symmetric forecast paths or error
        for intervals whose radii are quantiles of absolute errors.
    by
        Additional columns defining which series share a calibration pool.
    transfer
        If true, use pooled scores for groups missing from calibration.

    Returns
    -------
    Uncertainty
        An interval method for a forecaster.

    Examples
    --------
    >>> conformal(cv=5, by="region").by
    ('region',)
    """
    return Conformal(cv=cv, by=by, method=method, transfer=transfer)
