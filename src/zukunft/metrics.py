"""Forecast scores expressed as ordinary Polars aggregations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import polars as pl

from ._utils import Spec, qname, quantiles

__all__ = [
    "Metric",
    "custom",
    "mae",
    "mse",
    "rmse",
    "bias",
    "mape",
    "smape",
    "wape",
    "mase",
    "rmsse",
    "pinball",
    "crps",
    "coverage",
    "winkler",
    "cost",
    "skill",
]
_y, _p = pl.col("actual"), pl.col("pred")
_e = _y - _p


@dataclass(frozen=True)
class Metric(Spec):
    """A named aggregate expression and its optimization direction.

    Parameters
    ----------
    name
        Output column name.
    expr
        A Polars aggregation over forecast rows.
    lower_is_better
        Minimize the score when true, maximize it otherwise.
    season
        Historical lag used to compute a scale for relative errors.
    vs
        Optional model name to align as a benchmark.
    infer_quantiles
        Read the quantile levels from the forecast schema.

    Returns
    -------
    Metric
        A named score suitable for evaluation, routing and tuning.

    Examples
    --------
    >>> score = Metric("maximum", (pl.col("actual") - pl.col("pred")).abs().max())
    >>> score.direction
    'minimize'
    """

    name: str
    expr: pl.Expr
    lower_is_better: bool = True
    season: int | str | None = None
    vs: str | None = None
    infer_quantiles: bool = False

    @property
    def direction(self) -> Literal["minimize", "maximize"]:
        """Direction used by Optuna and model selection.

        Returns
        -------
        str
            Either minimize or maximize.

        Examples
        --------
        >>> coverage(0.1, 0.9).direction
        'maximize'
        """
        return "minimize" if self.lower_is_better else "maximize"


def custom(expr: pl.Expr, lower_is_better: bool = True) -> Metric:
    """Name a score with a Polars alias and set its direction.

    Parameters
    ----------
    expr
        A Polars aggregation with a unique alias for the output column.
    lower_is_better
        Whether lower values rank ahead of higher ones.

    Returns
    -------
    Metric
        A score named after the expression's alias.

    Examples
    --------
    >>> custom(pl.col("pred").max().alias("peak")).name
    'peak'
    """
    return Metric(expr.meta.output_name(), expr, lower_is_better)


def mae() -> Metric:
    """Mean absolute error.

    Parameters
    ----------
    None

    Returns
    -------
    Metric
        A score named mae to minimize.

    Examples
    --------
    >>> data = pl.DataFrame({"actual": [2., 4.], "pred": [3., 3.]})
    >>> data.select(mae().expr).item()
    1.0
    """
    return custom(_e.abs().mean().alias("mae"))


def mse() -> Metric:
    """Mean squared error.

    Parameters
    ----------
    None

    Returns
    -------
    Metric
        A score named mse to minimize.

    Examples
    --------
    >>> data = pl.DataFrame({"actual": [2., 4.], "pred": [3., 3.]})
    >>> data.select(mse().expr).item()
    1.0
    """
    return custom(_e.pow(2).mean().alias("mse"))


def rmse() -> Metric:
    """Root mean squared error.

    Parameters
    ----------
    None

    Returns
    -------
    Metric
        A score named rmse to minimize.

    Examples
    --------
    >>> data = pl.DataFrame({"actual": [2., 4.], "pred": [3., 3.]})
    >>> data.select(rmse().expr).item()
    1.0
    """
    return custom(_e.pow(2).mean().sqrt().alias("rmse"))


def bias() -> Metric:
    """Mean signed overprediction.

    Parameters
    ----------
    None

    Returns
    -------
    Metric
        A score named bias to minimize.

    Examples
    --------
    >>> data = pl.DataFrame({"actual": [2., 4.], "pred": [3., 3.]})
    >>> data.select(bias().expr).item()
    0.0
    """
    return custom((-_e).mean().alias("bias"))


def mape() -> Metric:
    """Mean absolute percentage error as a fraction, excluding zero actuals.

    Parameters
    ----------
    None

    Returns
    -------
    Metric
        A score named mape to minimize.

    Examples
    --------
    >>> data = pl.DataFrame({"actual": [2., 4.], "pred": [3., 3.]})
    >>> data.select(mape().expr).item()
    0.375
    """
    return custom((_e / _y.replace(0, None)).abs().mean().alias("mape"))


def smape() -> Metric:
    """Symmetric mean absolute percentage error on the M4 scale.

    Each term divides the absolute error by the mean absolute magnitude of
    prediction and observation. The score ranges from zero to two. A pair
    of zeros contributes zero.

    Parameters
    ----------
    None

    Returns
    -------
    Metric
        A score named smape to minimize.

    Examples
    --------
    >>> data = pl.DataFrame({"actual": [2., 4.], "pred": [3., 3.]})
    >>> round(data.select(smape().expr).item(), 6)
    0.342857
    """
    return custom((2 * _e.abs() / (_y.abs() + _p.abs())).fill_nan(0).mean().alias("smape"))


def wape() -> Metric:
    """Total absolute error divided by total absolute demand.

    Parameters
    ----------
    None

    Returns
    -------
    Metric
        A score named wape to minimize.

    Examples
    --------
    >>> data = pl.DataFrame({"actual": [2., 4.], "pred": [3., 3.]})
    >>> data.select(wape().expr).item()
    0.3333333333333333
    """
    return custom((_e.abs().sum() / _y.abs().sum().replace(0, None)).alias("wape"))


def mase(season: int | str = 1) -> Metric:
    """Mean absolute error scaled by historical seasonal differences.

    Parameters
    ----------
    season
        Lag used to compute the mean absolute seasonal change from the panel.

    Returns
    -------
    Metric
        A score named mase to minimize. Pass panel to evaluate to supply the historical scale.

    Examples
    --------
    >>> data = pl.DataFrame({"actual": [2., 4.], "pred": [3., 3.], "scale": [2., 2.]})
    >>> data.select(mase(season=7).expr).item()
    0.5
    """
    return Metric(
        "mase", (_e.abs() / pl.col("scale").replace(0, None)).mean().alias("mase"), season=season
    )


def rmsse(season: int | str = 1) -> Metric:
    """Root mean squared error relative to seasonal naive squared error.

    Parameters
    ----------
    season
        Lag used to compute the mean squared seasonal change from the panel.

    Returns
    -------
    Metric
        A score named rmsse to minimize. Pass panel to evaluate to supply the historical scale.

    Examples
    --------
    >>> data = pl.DataFrame({"actual": [2., 4.], "pred": [3., 3.], "scale": [4., 4.]})
    >>> data.select(rmsse(season=7).expr).item()
    0.5
    """
    return Metric(
        "rmsse",
        (_e.pow(2) / pl.col("scale").replace(0, None)).mean().sqrt().alias("rmsse"),
        season=season,
    )


def _loss(q: float) -> pl.Expr:
    e = _y - pl.col(qname(q))
    return pl.when(e >= 0).then(q * e).otherwise((q - 1) * e)


def pinball(q: float | Sequence[float] | None = None) -> Metric:
    """Average asymmetric absolute loss over the indicated quantiles or all present.

    Parameters
    ----------
    q
        One probability or a sequence of probabilities. Omit to use all quantile columns.

    Returns
    -------
    Metric
        A score named pinball to minimize.

    Examples
    --------
    >>> data = pl.DataFrame({"actual": [2., 4.], "q0.5": [3., 3.]})
    >>> data.select(pinball(0.5).expr).item()
    0.5
    """
    levels = quantiles([q] if isinstance(q, (int, float)) else q)
    losses = [_loss(v) for v in levels] if levels else [pl.col("_zk_pinball")]
    return Metric(
        "pinball", pl.mean_horizontal(losses).mean().alias("pinball"), infer_quantiles=not levels
    )


def crps(q: Sequence[float] | None = None) -> Metric:
    """Approximate the continuous ranked probability score by twice mean pinball loss.

    Parameters
    ----------
    q
        Ordered quantile probabilities. Omit to use all available levels.

    Returns
    -------
    Metric
        A score named crps to minimize.

    Examples
    --------
    >>> data = pl.DataFrame({"actual": [2., 4.], "q0.5": [3., 3.]})
    >>> data.select(crps([0.5]).expr).item()
    1.0
    """
    m = pinball(q)
    return Metric("crps", (2 * m.expr).alias("crps"), infer_quantiles=m.infer_quantiles)


def _bounds(lo: float, hi: float) -> tuple[pl.Expr, pl.Expr]:
    quantiles([lo, hi])
    if lo >= hi:
        raise ValueError("lower quantile must precede upper quantile")
    return pl.col(qname(lo)), pl.col(qname(hi))


def coverage(lower: float, upper: float) -> Metric:
    """Share of observations inside an inclusive prediction interval.

    Parameters
    ----------
    lower
        Probability of the lower prediction quantile.
    upper
        Probability of the upper prediction quantile.

    Returns
    -------
    Metric
        A score named coverage to maximize.

    Examples
    --------
    >>> data = pl.DataFrame({"actual": [2., 4.], "q0.1": [2., 2.], "q0.9": [4., 4.]})
    >>> data.select(coverage(0.1, 0.9).expr).item()
    1.0
    """
    a, b = _bounds(lower, upper)
    return custom(_y.is_between(a, b).mean().alias("coverage"), False)


def winkler(lower: float, upper: float) -> Metric:
    """Interval width plus asymmetric penalties for missed observations.

    Parameters
    ----------
    lower
        Probability of the lower prediction quantile.
    upper
        Probability of the upper prediction quantile.

    Returns
    -------
    Metric
        A score named winkler to minimize.

    Examples
    --------
    >>> data = pl.DataFrame({"actual": [2., 4.], "q0.1": [2., 2.], "q0.9": [4., 4.]})
    >>> data.select(winkler(0.1, 0.9).expr).item()
    2.0
    """
    a, b = _bounds(lower, upper)
    return custom(
        (b - a + (a - _y).clip(0) / lower + (_y - b).clip(0) / (1 - upper)).mean().alias("winkler")
    )


def cost(under: float, over: float) -> Metric:
    """Average linear shortage and surplus cost.

    Parameters
    ----------
    under
        Cost per unit when the forecast falls short of demand.
    over
        Cost per unit when the forecast exceeds demand.

    Returns
    -------
    Metric
        A score named cost to minimize.

    Examples
    --------
    >>> data = pl.DataFrame({"actual": [2., 4.], "pred": [3., 3.]})
    >>> data.select(cost(under=3, over=1).expr).item()
    2.0
    """
    return custom((_e.clip(0) * under + (-_e).clip(0) * over).mean().alias("cost"))


def skill(vs: str) -> Metric:
    """Proportional improvement in MAE relative to a named model.

    Parameters
    ----------
    vs
        Name of the reference forecast in the model column.

    Returns
    -------
    Metric
        One minus the ratio of model MAE to benchmark MAE. Higher values win.

    Examples
    --------
    >>> import zukunft as zk
    >>> data = pl.DataFrame({"t": [1, 1], "actual": [1., 1.],
    ...                      "pred": [3., 2.], "model": ["last", "test"]})
    >>> zk.evaluate(data, skill(vs="last")).sort("model")["skill"].to_list()
    [0.0, 0.5]
    """
    return Metric(
        "skill",
        (1 - _e.abs().mean() / (_y - pl.col("_benchmark")).abs().mean().replace(0, None)).alias(
            "skill"
        ),
        False,
        vs=vs,
    )
