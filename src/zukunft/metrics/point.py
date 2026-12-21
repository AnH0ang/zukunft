"""Point forecast errors and asymmetric cost."""

from __future__ import annotations

import polars as pl

from .base import Metric, custom

_actual, _predicted = pl.col("actual"), pl.col("pred")
_error = _actual - _predicted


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
    return custom(_error.abs().mean().alias("mae"))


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
    return custom(_error.pow(2).mean().alias("mse"))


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
    return custom(_error.pow(2).mean().sqrt().alias("rmse"))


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
    return custom((-_error).mean().alias("bias"))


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
    return custom((_error / _actual.replace(0, None)).abs().mean().alias("mape"))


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
    return custom(
        (2 * _error.abs() / (_actual.abs() + _predicted.abs())).fill_nan(0).mean().alias("smape")
    )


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
    return custom((_error.abs().sum() / _actual.abs().sum().replace(0, None)).alias("wape"))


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
    return custom((_error.clip(0) * under + (-_error).clip(0) * over).mean().alias("cost"))
