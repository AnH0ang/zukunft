"""Point forecast errors and asymmetric cost."""

from __future__ import annotations

from sys import float_info

import polars as pl

from .base import Metric, custom

_actual, _predicted = pl.col("actual").cast(pl.Float64), pl.col("pred").cast(pl.Float64)
_error = _actual - _predicted
_log_error = _actual.clip(0).log1p() - _predicted.clip(0).log1p()
_mean_log_absolute = _error.abs().replace(0.0, float_info.epsilon).log().mean()


def _percentage(symmetric: bool) -> pl.Expr:
    if symmetric:
        return (2 * _error.abs() / (_actual.abs() + _predicted.abs())).fill_nan(0)
    return (_error / _actual.replace(0, None)).abs()


def mae() -> Metric:
    """Mean absolute error.

    Returns
    -------
    Metric
        A score named mae to minimize.
    """
    return custom(_error.abs().mean().alias("mae"))


def mse() -> Metric:
    """Mean squared error.

    Returns
    -------
    Metric
        A score named mse to minimize.
    """
    return custom(_error.pow(2).mean().alias("mse"))


def rmse() -> Metric:
    """Root mean squared error.

    Returns
    -------
    Metric
        A score named rmse to minimize.
    """
    return custom(_error.pow(2).mean().sqrt().alias("rmse"))


def mdae() -> Metric:
    """Median absolute error, measured in the units of the target.

    Returns
    -------
    Metric
        A score named mdae to minimize.
    """
    return custom(_error.abs().median().alias("mdae"))


def mdse() -> Metric:
    """Median of the squared forecast errors.

    Returns
    -------
    Metric
        A score named mdse to minimize.
    """
    return custom(_error.pow(2).median().alias("mdse"))


def rmdse() -> Metric:
    """Square root of the median squared error.

    Returns
    -------
    Metric
        A score named rmdse to minimize.
    """
    return custom(_error.pow(2).median().sqrt().alias("rmdse"))


def gmae() -> Metric:
    """Geometric mean absolute error, replacing exact zeros with float64 epsilon.

    Returns
    -------
    Metric
        A score named gmae to minimize.
    """
    return custom(_mean_log_absolute.exp().alias("gmae"))


def gmse() -> Metric:
    """Geometric mean squared error, replacing zero errors with float64 epsilon before squaring.

    Returns
    -------
    Metric
        A score named gmse to minimize.
    """
    return custom((2 * _mean_log_absolute).exp().alias("gmse"))


def msle() -> Metric:
    """Mean squared error on log(1 + value) after clipping negative values to zero.

    Returns
    -------
    Metric
        A score named msle to minimize.
    """
    return custom(_log_error.pow(2).mean().alias("msle"))


def rmsle() -> Metric:
    """Root mean squared logarithmic error after clipping negative values to zero.

    Returns
    -------
    Metric
        A score named rmsle to minimize.
    """
    return custom(_log_error.pow(2).mean().sqrt().alias("rmsle"))


def bias() -> Metric:
    """Mean signed overprediction.

    Returns
    -------
    Metric
        A score named bias to minimize.
    """
    return custom((-_error).mean().alias("bias"))


def mape() -> Metric:
    """Mean absolute percentage error as a fraction, excluding zero actuals.

    Returns
    -------
    Metric
        A score named mape to minimize.
    """
    return custom(_percentage(False).mean().alias("mape"))


def smape() -> Metric:
    """Symmetric mean absolute percentage error on the M4 scale.

    Each term divides the absolute error by the mean absolute magnitude of
    prediction and observation. The score ranges from zero to two. A pair
    of zeros contributes zero.

    Returns
    -------
    Metric
        A score named smape to minimize.
    """
    return custom(_percentage(True).mean().alias("smape"))


def mdape(*, symmetric: bool = False) -> Metric:
    """Median absolute percentage error as a fraction.

    Parameters
    ----------
    symmetric
        Use the SMAPE denominator and count a pair of zeros as zero.
        By default, exclude zero actuals as in MAPE.

    Returns
    -------
    Metric
        A score named mdape or smdape to minimize.
    """
    return custom(_percentage(symmetric).median().alias("smdape" if symmetric else "mdape"))


def mspe(*, symmetric: bool = False) -> Metric:
    """Mean squared percentage error.

    Parameters
    ----------
    symmetric
        Square the SMAPE terms, including zero pairs. The default squares
        the MAPE terms and excludes zero actuals.

    Returns
    -------
    Metric
        A score named mspe or smspe to minimize.
    """
    return custom(_percentage(symmetric).pow(2).mean().alias("smspe" if symmetric else "mspe"))


def rmspe(*, symmetric: bool = False) -> Metric:
    """Root mean squared percentage error.

    Parameters
    ----------
    symmetric
        Use symmetric MSPE, including zero pairs. The default excludes zero actuals.

    Returns
    -------
    Metric
        A score named rmspe or srmspe to minimize.
    """
    score = _percentage(symmetric).pow(2).mean().sqrt()
    return custom(score.alias("srmspe" if symmetric else "rmspe"))


def mdspe(*, symmetric: bool = False) -> Metric:
    """Median squared percentage error.

    Parameters
    ----------
    symmetric
        Square the SMAPE terms, including zero pairs. The default squares
        the MAPE terms and excludes zero actuals.

    Returns
    -------
    Metric
        A score named mdspe or smdspe to minimize.
    """
    score = _percentage(symmetric).pow(2).median()
    return custom(score.alias("smdspe" if symmetric else "mdspe"))


def rmdspe(*, symmetric: bool = False) -> Metric:
    """Root median squared percentage error.

    Parameters
    ----------
    symmetric
        Use symmetric MdSPE, including zero pairs. The default excludes zero actuals.

    Returns
    -------
    Metric
        A score named rmdspe or srmdspe to minimize.
    """
    score = _percentage(symmetric).pow(2).median().sqrt()
    return custom(score.alias("srmdspe" if symmetric else "rmdspe"))


def maape() -> Metric:
    """Mean arctangent absolute percentage error, in radians from zero to pi/2.

    The denominator is at least float64 epsilon. A pair of zeros contributes
    zero and large errors at zero actuals contribute close to pi/2.

    Returns
    -------
    Metric
        A score named maape to minimize.
    """
    ratio = _error.abs() / _actual.abs().clip(float_info.epsilon)
    return custom(ratio.arctan().mean().alias("maape"))


def wape() -> Metric:
    """Total absolute error divided by total absolute demand.

    Returns
    -------
    Metric
        A score named wape to minimize.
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
    """
    return custom((_error.clip(0) * under + (-_error).clip(0) * over).mean().alias("cost"))
