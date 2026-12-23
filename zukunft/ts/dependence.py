"""Lagged dependence, stationarity and time reversal."""

from __future__ import annotations

from collections.abc import Mapping

import polars as pl

from .expressions import Column, Params, calculate, feature_alias, input_expr, kernel_expr


def agg_autocorrelation(
    x: Column, param: Params[int | str] = None, **kwargs: int | str
) -> pl.Expr | list[pl.Expr]:
    """Summarize autocorrelations across positive lags.

    Compute each covariance over the overlapping pairs and scale it by the full
    population variance. With no available lags the result is NaN.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    param
        One settings mapping or a sequence of mappings. Set `maxlag` to the largest
        positive lag. The series length minus one caps the search. Choose the
        reduction with `f_agg`. Options include `mean`, `median`, `min`, `max`,
        `var`, `std`, `25%` and `75%`.
    **kwargs
        Shared settings. Keys in each mapping override these values.

    Returns
    -------
    pl.Expr | list[pl.Expr]
        One named reduction for a single configuration or a list in the supplied
        order.
    """
    return kernel_expr(x, "agg_autocorrelation", param, **kwargs)


def ar_coefficient(x: Column, param: Params[int] = None, **kwargs: int) -> pl.Expr | list[pl.Expr]:
    """Extract one coefficient from a least-squares autoregression.

    The design includes an intercept and all lags from one through the chosen order. A
    singular system or unavailable coefficient gives NaN.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    param
        One settings mapping or a sequence of mappings. Set `k` to the model order
        and `coeff` to zero for the intercept or to a lag from one through `k`.
    **kwargs
        Shared settings. Keys in each mapping override these values.

    Returns
    -------
    pl.Expr | list[pl.Expr]
        One named reduction for a single configuration or a list in the supplied
        order.
    """
    return kernel_expr(x, "ar_coefficient", param, **kwargs)


def augmented_dickey_fuller(
    x: Column, param: Params[str] = None, **kwargs: str
) -> pl.Expr | list[pl.Expr]:
    """Run an augmented Dickey–Fuller unit-root test with an intercept.

    Lag selection compares regressions on a common sample and refits the winning order.
    The p-value uses the MacKinnon approximation. Constant series and histories shorter
    than four observations give NaN.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    param
        One settings mapping or a sequence of mappings. Set `attr` to `teststat`,
        `pvalue` or `usedlag`. Choose `autolag='AIC'` (default) or `autolag='BIC'`
        for lag selection.
    **kwargs
        Shared settings. Keys in each mapping override these values.

    Returns
    -------
    pl.Expr | list[pl.Expr]
        One named reduction for a single configuration or a list in the supplied
        order.
    """
    return kernel_expr(x, "augmented_dickey_fuller", param, **kwargs)


def autocorrelation(x: Column, lag: int) -> pl.Expr:
    """Measure correlation between observations separated by a fixed lag.

    Center both values at the full-series mean, average their products over overlapping
    pairs and divide by the population variance. Constant series give NaN and a lag with
    no overlapping pairs gives null.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    lag
        Separation between observations in rows after dropping nulls.

    Returns
    -------
    pl.Expr
        A named scalar reduction for each input group.
    """
    y = input_expr(x)
    return (((y - y.mean()) * (y.shift(lag) - y.mean())).mean() / y.var(ddof=0)).alias(
        feature_alias(x, "autocorrelation", lag=lag)
    )


def _diagnostic(
    x: Column, name: str, param: Params[int | str], defaults: Mapping[str, int | str]
) -> pl.Expr | list[pl.Expr]:
    def one(opts: Mapping[str, int | str]) -> pl.Expr:
        args = {**defaults, **opts}
        keys = {"regression", "nlags"} if name == "kpss" else {"lag", "model_df"}
        if unknown := args.keys() - keys - {"attr"}:
            raise ValueError(f"{name} has no settings named {sorted(unknown)}")
        attrs = ("teststat", "pvalue", "usedlag") if name == "kpss" else ("teststat", "pvalue")
        if args.get("attr", "teststat") not in attrs:
            raise ValueError(f"{name} requires attr in {attrs}")
        if name == "kpss":
            nlags = args.get("nlags", "auto")
            if nlags not in ("auto", "legacy") and (type(nlags) is not int or nlags < 0):
                raise ValueError("nlags must be 'auto', 'legacy' or a non-negative integer")
            if args.get("regression", "c") not in ("c", "ct"):
                raise ValueError("regression must be 'c' or 'ct'")
        else:
            lag = args.get("lag")
            model_df = args.get("model_df", 0)
            if "lag" in args and (type(lag) is not int or lag < 1):
                raise ValueError("lag must be a positive integer")
            if type(model_df) is not int or model_df < 0:
                raise ValueError("model_df must be a non-negative integer")
        return calculate(x, name, **args)

    if param is None or isinstance(param, Mapping):
        return one(param or {})
    return [one(opts) for opts in param]


def box_pierce(
    x: Column, param: Params[int | str] = None, **kwargs: int | str
) -> pl.Expr | list[pl.Expr]:
    """Test jointly for serial correlation using the Box–Pierce statistic.

    Multiply the sum of squared autocorrelations by the sample size. Use
    `ljung_box` for the finite-sample correction.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    param
        One settings mapping or a sequence of mappings. Set `lag` to the last
        lag tested (default is the smaller of 10 and one fifth of the series
        length, rounded down). Choose `attr="teststat"` (default) or `"pvalue"`.
        Set `model_df` to subtract fitted degrees of freedom from the lag.
    **kwargs
        Shared settings. Keys in each mapping override these values.

    Returns
    -------
    pl.Expr | list[pl.Expr]
        One named reduction per configuration. An unavailable lag, a constant
        series or a p-value with no remaining degrees of freedom gives NaN.
    """
    return _diagnostic(x, "box_pierce", param, kwargs)


def c3(x: Column, lag: int) -> pl.Expr:
    """Average products of three observations spaced one lag apart.

    Multiply the current value by its values one and two lags earlier. With no complete
    triplet the result is zero.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    lag
        Separation between observations in rows after dropping nulls.

    Returns
    -------
    pl.Expr
        A named scalar reduction for each input group.
    """
    y = input_expr(x)
    return (
        (y * y.shift(lag) * y.shift(2 * lag))
        .mean()
        .fill_null(0.0)
        .alias(feature_alias(x, "c3", lag=lag))
    )


def kpss(
    x: Column, param: Params[int | str] = None, **kwargs: int | str
) -> pl.Expr | list[pl.Expr]:
    """Test stationarity around a constant or a linear trend with KPSS.

    A small p-value is evidence against stationarity. Interpolation uses the
    critical values of Kwiatkowski et al. (1992) and clips p-values to [0.01, 0.1].

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    param
        One settings mapping or a sequence of mappings. Use `regression="c"`
        for a constant (default) or `"ct"` for a trend. Choose `attr="teststat"`
        (default), `"pvalue"` or `"usedlag"`. Set `nlags` to a non-negative
        integer, `"auto"` for a data-dependent bandwidth (default) or
        `"legacy"` for the sample-size rule.
    **kwargs
        Shared settings. Keys in each mapping override these values.

    Returns
    -------
    pl.Expr | list[pl.Expr]
        One named reduction per configuration. Constant series and series
        shorter than or equal to the selected lag give NaN.
    """
    return _diagnostic(x, "kpss", param, kwargs)


def ljung_box(
    x: Column, param: Params[int | str] = None, **kwargs: int | str
) -> pl.Expr | list[pl.Expr]:
    """Test whether residual autocorrelations through a given lag are zero.

    The Ljung–Box statistic weights squared autocorrelations by the number of
    pairs at each lag. Small p-values suggest remaining serial correlation.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    param
        One settings mapping or a sequence of mappings. Set `lag` to the last
        lag tested (default is the smaller of 10 and one fifth of the series
        length, rounded down). Choose `attr="teststat"` (default) or `"pvalue"`.
        Set `model_df` to subtract fitted degrees of freedom from the lag.
        For an ARMA model this is usually the sum of the AR and MA orders.
    **kwargs
        Shared settings. Keys in each mapping override these values.

    Returns
    -------
    pl.Expr | list[pl.Expr]
        One named reduction per configuration. An unavailable lag, a constant
        series or a p-value with no remaining degrees of freedom gives NaN.
    """
    return _diagnostic(x, "ljung_box", param, kwargs)


def partial_autocorrelation(
    x: Column, param: Params[int] = None, **kwargs: int
) -> pl.Expr | list[pl.Expr]:
    """Estimate the correlation at a lag after accounting for shorter lags.

    Solve the Yule–Walker equations using adjusted autocorrelations. A singular system,
    a zero lag or a lag above half the series length rounded down minus one gives NaN.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    param
        One settings mapping or a sequence of mappings. Set `lag` to a positive
        number of observation steps.
    **kwargs
        Shared settings. Keys in each mapping override these values.

    Returns
    -------
    pl.Expr | list[pl.Expr]
        One named reduction for a single configuration or a list in the supplied
        order.
    """
    return kernel_expr(x, "partial_autocorrelation", param, **kwargs)


def time_reversal_asymmetry_statistic(x: Column, lag: int) -> pl.Expr:
    """Measure time asymmetry using three observations spaced one lag apart.

    For each ordered triple a, b, c, average the quantity b times the difference c
    squared minus a squared. Return zero if no complete triple exists.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    lag
        Separation between observations in rows after dropping nulls.

    Returns
    -------
    pl.Expr
        A named scalar reduction for each input group.
    """
    y = input_expr(x)
    return (
        (y.shift(lag) * (y.pow(2) - y.shift(2 * lag).pow(2)))
        .mean()
        .fill_null(0.0)
        .alias(feature_alias(x, "time_reversal_asymmetry_statistic", lag=lag))
    )
