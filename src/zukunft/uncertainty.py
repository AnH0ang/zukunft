"""Interval estimation, calibration and sample paths."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import TYPE_CHECKING, Any, ClassVar, Sequence

import numpy as np
import polars as pl

from ._utils import Names, Spec, names, qname, quantiles
from .panel import Panel

if TYPE_CHECKING:
    from .forecaster import Fitted, Forecaster

__all__ = ["native", "conformal", "bootstrap", "quantile_regression"]


def interval(*widths: float) -> list[float]:
    """Convert central interval probabilities to sorted quantile levels.

    Parameters
    ----------
    *widths
        Central probability widths, strictly between zero and one.

    Returns
    -------
    list of float
        Lower and upper probabilities sorted in ascending order.

    Examples
    --------
    >>> interval(0.8, 0.95)
    [0.025, 0.1, 0.9, 0.975]
    """
    return list(quantiles([(1 + s * w) / 2 for w in widths for s in (-1, 1)]))


@dataclass(frozen=True, kw_only=True)
class Uncertainty(Spec):
    """Common behavior for interval strategies and point-only validation runs."""

    kind: ClassVar[str] = "_point"
    _native: ClassVar[bool] = False
    _model_intervals: ClassVar[bool] = False
    _path_intervals: ClassVar[bool] = False
    n: int = 500
    seed: int = 0

    def _check_model(self, name: str, model: Any) -> None:
        """Validate model requirements that are independent of the panel."""

    def _check_fit(self, q: tuple) -> None:
        """Validate quantiles that have to be fixed before fitting."""

    def _check_request(self, fitted: Fitted, h: int, q: tuple) -> None:
        """Validate prediction options against the fitted procedure."""

    def _model_q(self, q: tuple) -> tuple:
        return q if self._model_intervals else ()

    def _intervals(
        self, f: Fitted, p: Panel, pred: pl.DataFrame, q: Sequence[float]
    ) -> pl.DataFrame:
        return pred


def _point() -> Uncertainty:
    return Uncertainty()


@dataclass(frozen=True)
class _Native(Uncertainty):
    kind = "native"
    _native = True
    _model_intervals = True


def native() -> _Native:
    """Ask each fitted model for its own quantiles.

    Parameters
    ----------
    None

    Returns
    -------
    Uncertainty
        An interval method for a forecaster.

    Examples
    --------
    >>> native().kind
    'native'
    """
    return _Native()


@dataclass(frozen=True)
class _QuantileRegression(Uncertainty):
    kind = "quantile_regression"
    _model_intervals = True

    def _check_model(self, name: str, model: Any) -> None:
        from .models.tabular import Direct
        from .models.tabular._estimators import quantile_params

        if not isinstance(model, Direct):
            raise ValueError(f"{name} quantile_regression requires Direct")
        quantile_params(model.estimator, 0.5)

    def _check_fit(self, q: tuple) -> None:
        if not q:
            raise ValueError("quantile_regression requires quantiles= at fit")

    def _check_request(self, fitted: Fitted, h: int, q: tuple) -> None:
        if not set(q) <= set(fitted.quantiles):
            raise ValueError("fit the requested quantiles first")


def quantile_regression() -> _QuantileRegression:
    """Train a separate direct estimator for each quantile.

    Parameters
    ----------
    None

    Returns
    -------
    Uncertainty
        An interval method for a forecaster.

    Examples
    --------
    >>> quantile_regression().kind
    'quantile_regression'
    """
    return _QuantileRegression()


def _scales(p: Panel) -> pl.DataFrame:
    hist = p._with_cutoff().filter(pl.col(p.time) <= pl.col("cutoff"))
    return (
        hist.group_by(p.keys)
        .agg(
            pl.col(p.target).abs().mean().replace(0, 1).fill_null(1).alias("_scale"),
            *[pl.col(s).drop_nulls().first() for s in p.static],
        )
        .collect()
    )


@dataclass(frozen=True, kw_only=True)
class _Conformal(Uncertainty):
    kind = "conformal"
    cv: Any = 4
    by: tuple[str, ...] = ()
    method: str = "distribution"
    transfer: Any = None

    def __post_init__(self) -> None:
        if self.method not in ("distribution", "error"):
            raise ValueError("conformal method must be 'distribution' or 'error'")

    def _check_request(self, fitted: Fitted, h: int, q: tuple) -> None:
        if h > fitted.h:
            raise ValueError("conformal calibration needs a larger fit horizon")

    def _calibration(self, fc: Forecaster) -> Forecaster:
        return fc.replace(uncertainty=_point())

    def _fit(self, bt: pl.DataFrame, panel: Panel) -> pl.DataFrame:
        info = _scales(panel)
        bt = bt.join(info, on=panel.keys, nulls_equal=True)
        return bt.with_columns(
            error=pl.col("actual") - pl.col("pred"),
            score=(pl.col("actual") - pl.col("pred")) / pl.col("_scale"),
        )

    def _intervals(
        self, f: Fitted, p: Panel, pred: pl.DataFrame, q: Sequence[float]
    ) -> pl.DataFrame:
        scores = f.state[self.kind]
        groups = list(dict.fromkeys(["model", "step", *self.by]))
        required = ceil(max(1 / min(v, 1 - v) for v in q) - 1e-8)
        counts = scores.group_by(groups).len()
        if not len(counts) or counts.select(pl.col("len").min()).item() < required:
            raise ValueError(
                f"conformal needs at least {required} residuals per pool and step. Increase cv or pool more series"
            )
        if self.method == "distribution":
            scores = pl.concat([scores, scores.with_columns(-pl.col("score"))])

        def offset(v: float) -> pl.Expr:
            score = pl.col("score")
            if self.method == "distribution":
                return score.quantile(v, interpolation="linear")
            # A lower/upper endpoint at v has central coverage |2v - 1|.
            # Error intervals use that quantile of absolute errors as a radius.
            radius = score.abs().quantile(abs(2 * v - 1), interpolation="linear")
            return ((v > 0.5) - (v < 0.5)) * radius

        def pool(by: list[str]) -> pl.DataFrame:
            return scores.group_by(by).agg([offset(v).alias(qname(v)) for v in q])

        joined = pred.join(_scales(p), on=p.keys, how="left", nulls_equal=True).join(
            pool(groups), on=groups, how="left", nulls_equal=True
        )
        if joined[qname(q[0])].null_count():
            if not self.transfer:
                raise ValueError(
                    "conformal scores missing for new series or steps. Set transfer= or refit"
                )
            joined = joined.join(
                pool(["model", "step"]), on=["model", "step"], how="left", suffix="_pool"
            )
            joined = joined.with_columns(
                pl.col(qname(v)).fill_null(pl.col(qname(v) + "_pool")) for v in q
            )
        result = joined.select(
            *pred.columns,
            *[(pl.col("pred") + pl.col("_scale") * pl.col(qname(v))).alias(qname(v)) for v in q],
        )
        return f._adjust(result, p, constraints_only=True)

    def _sample_batch(
        self,
        f: Fitted,
        p: Panel,
        point: pl.DataFrame,
        count: int,
        rng: np.random.Generator,
        joint: bool,
    ) -> pl.DataFrame:
        from ._paths import _paths

        scores = f.state[self.kind]

        symmetric = self.method == "distribution"
        signs = rng.choice([-1.0, 1.0], count) if symmetric and joint else np.ones(count)
        ids = list(p.keys)
        idx = [*ids, "model"]
        by = [c for c in self.by if c != "step"]
        groups = idx if joint else [*by, "model"]
        pools = scores.partition_by(groups, as_dict=True)
        scales = _scales(p).partition_by(ids, as_dict=True)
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
            chunks.append(_paths(part, errors))
        return f._adjust(pl.concat(chunks), p, constraints_only=True)


def conformal(
    cv: Any = 4, method: str = "distribution", by: Names = None, transfer: Any = None
) -> _Conformal:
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
    return _Conformal(cv=cv, by=tuple(names(by)), method=method, transfer=transfer)


@dataclass(frozen=True)
class _Bootstrap(Uncertainty):
    kind = "bootstrap"
    _path_intervals = True

    def __post_init__(self) -> None:
        if self.n < 1:
            raise ValueError("bootstrap requires n >= 1")

    def _check_model(self, name: str, model: Any) -> None:
        from ._engine import local
        from .models.tabular import Recursive

        if not (local(model) or isinstance(model, Recursive)):
            raise ValueError(f"{name} bootstrap requires a statistical or Recursive model")


def bootstrap(n: int = 500, seed: int = 0) -> _Bootstrap:
    """Estimate forecast quantiles from n simulated paths.

    Parameters
    ----------
    n
        Number of simulated paths.
    seed
        Random seed for reproducible simulations.

    Returns
    -------
    Uncertainty
        An interval method for a forecaster.

    Examples
    --------
    >>> bootstrap(n=100, seed=7).n
    100
    """
    return _Bootstrap(n=n, seed=seed)
