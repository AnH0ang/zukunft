"""Forecast scores expressed as ordinary Polars aggregations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, fields, replace
from typing import TYPE_CHECKING, Any, Literal, Sequence

import polars as pl

from ._utils import qcols, qname, quantiles

if TYPE_CHECKING:
    from .evaluation import _MetricInputs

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
class Metric:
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

    def replace(self, **changes: Any) -> Metric:
        """Return a variant, using a custom metric when replacing the formula."""
        if "expr" in changes:
            values = {f.name: getattr(self, f.name) for f in fields(Metric)}
            return Metric(**{**values, **changes})
        return replace(self, **changes)

    def _levels(self, inputs: _MetricInputs) -> tuple[float, ...]:
        levels = quantiles([float(c[1:]) for c in qcols(inputs.source)])
        if not levels:
            raise ValueError(f"{self.name} needs quantile columns")
        return levels

    def _bind(self, inputs: _MetricInputs) -> tuple[_MetricInputs, pl.Expr]:
        """Resolve fixed column names in a user-supplied expression."""
        if self.season is None and self.vs is None and not self.infer_quantiles:
            return inputs, self.expr
        # Custom expressions can refer to literal names such as "scale".
        # Bind these locally so two expressions can use different lags.
        inputs = inputs.fork()
        columns = []
        if self.season is not None:
            if inputs.panel is None:
                raise ValueError(f"{self.name} requires panel= to compute historical scale")
            columns.append(inputs.scale(self.season, pl.Expr.abs).alias("scale"))
        if self.vs is not None:
            columns.append(inputs.benchmark(self.vs).alias("_benchmark"))
        if self.infer_quantiles:
            levels = self._levels(inputs)
            if "_zk_pinball" in self.expr.meta.root_names():
                columns.append(_pinball_loss(levels).alias("_zk_pinball"))
        inputs.frame = inputs.frame.with_columns(columns)
        return inputs, self.expr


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


@dataclass(frozen=True)
class _ScaledMetric(Metric, ABC):
    expr: pl.Expr = field(init=False)
    season: int | str = 1

    def __post_init__(self) -> None:
        object.__setattr__(self, "expr", self._score(pl.col("scale")).alias(self.name))

    def _bind(self, inputs: _MetricInputs) -> tuple[_MetricInputs, pl.Expr]:
        if inputs.panel is None:
            raise ValueError(f"{self.name} requires panel= to compute historical scale")
        return inputs, self._score(inputs.scale(self.season, self._scale_error))

    @abstractmethod
    def _scale_error(self, diff: pl.Expr) -> pl.Expr: ...

    @abstractmethod
    def _score(self, scale: pl.Expr) -> pl.Expr: ...


@dataclass(frozen=True)
class _MASE(_ScaledMetric):
    name: str = "mase"

    def _scale_error(self, diff: pl.Expr) -> pl.Expr:
        return diff.abs()

    def _score(self, scale: pl.Expr) -> pl.Expr:
        return (_e.abs() / scale.replace(0, None)).mean()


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
    return _MASE(season=season)


@dataclass(frozen=True)
class _RMSSE(_ScaledMetric):
    name: str = "rmsse"

    def _scale_error(self, diff: pl.Expr) -> pl.Expr:
        return diff.pow(2)

    def _score(self, scale: pl.Expr) -> pl.Expr:
        return (_e.pow(2) / scale.replace(0, None)).mean().sqrt()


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
    return _RMSSE(season=season)


def _pinball_loss(levels: tuple[float, ...]) -> pl.Expr:
    losses = []
    for q in levels:
        e = _y - pl.col(qname(q))
        losses.append(pl.when(e >= 0).then(q * e).otherwise((q - 1) * e))
    return pl.mean_horizontal(losses)


@dataclass(frozen=True)
class _Pinball(Metric):
    name: str = "pinball"
    expr: pl.Expr = field(init=False)
    infer_quantiles: bool = field(init=False)
    q: float | Sequence[float] | None = None

    def __post_init__(self) -> None:
        levels = quantiles([self.q] if isinstance(self.q, (int, float)) else self.q)
        object.__setattr__(self, "q", levels)
        object.__setattr__(self, "infer_quantiles", not levels)
        object.__setattr__(self, "expr", self._score(levels).alias(self.name))

    def _score(self, levels: tuple[float, ...]) -> pl.Expr:
        loss = _pinball_loss(levels) if levels else pl.col("_zk_pinball")
        return loss.mean()

    def _bind(self, inputs: _MetricInputs) -> tuple[_MetricInputs, pl.Expr]:
        return inputs, self._score(self._levels(inputs)) if self.infer_quantiles else self.expr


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
    return _Pinball(q=q)


@dataclass(frozen=True)
class _CRPS(_Pinball):
    name: str = "crps"

    def _score(self, levels: tuple[float, ...]) -> pl.Expr:
        return 2 * super()._score(levels)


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
    return _CRPS(q=q)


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


@dataclass(frozen=True)
class _Skill(Metric):
    name: str = "skill"
    expr: pl.Expr = field(init=False)
    lower_is_better: bool = False
    vs: str = field(kw_only=True)

    def __post_init__(self) -> None:
        object.__setattr__(self, "expr", self._score(pl.col("_benchmark")).alias(self.name))

    def _score(self, benchmark: pl.Expr) -> pl.Expr:
        return 1 - _e.abs().mean() / (_y - benchmark).abs().mean().replace(0, None)

    def _bind(self, inputs: _MetricInputs) -> tuple[_MetricInputs, pl.Expr]:
        return inputs, self._score(inputs.benchmark(self.vs))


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
    return _Skill(vs=vs)
