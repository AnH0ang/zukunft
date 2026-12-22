"""Lagged dependence, stationarity and time reversal."""

from __future__ import annotations

import polars as pl

from .expressions import Column, Params, feature_alias, input_expr, kernel_expr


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

    Examples
    --------
    >>> import polars as pl
    >>> from zukunft import ts
    >>> df = pl.DataFrame({"value": [2, 3, 1, 5, 4, 8, 7, 9, 6]})
    >>> feature = ts.agg_autocorrelation("value", maxlag=3, f_agg="mean")
    >>> round(df.select(feature).item(), 4)
    0.2896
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

    Examples
    --------
    >>> import polars as pl
    >>> from zukunft import ts
    >>> df = pl.DataFrame({"value": [2, 3, 1, 5, 4, 8, 7, 9, 6]})
    >>> round(df.select(ts.ar_coefficient("value", k=2, coeff=1)).item(), 4)
    0.0129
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

    Examples
    --------
    >>> import polars as pl
    >>> from zukunft import ts
    >>> df = pl.DataFrame({"value": [2, 3, 1, 5, 4, 8, 7, 9, 6]})
    >>> feature = ts.augmented_dickey_fuller("value", attr="teststat", autolag="AIC")
    >>> round(df.select(feature).item(), 4)
    -4.5649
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

    Examples
    --------
    >>> import polars as pl
    >>> from zukunft import ts
    >>> df = pl.DataFrame({"value": [1, 2, 3, 2, 1]})
    >>> round(df.select(ts.autocorrelation("value", lag=1)).item(), 4)
    0.0714
    """
    y = input_expr(x)
    return (((y - y.mean()) * (y.shift(lag) - y.mean())).mean() / y.var(ddof=0)).alias(
        feature_alias(x, "autocorrelation", lag=lag)
    )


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

    Examples
    --------
    >>> import polars as pl
    >>> from zukunft import ts
    >>> df = pl.DataFrame({"value": [1, 2, 3, 4]})
    >>> df.select(ts.c3("value", lag=1)).item()
    15.0
    """
    y = input_expr(x)
    return (
        (y * y.shift(lag) * y.shift(2 * lag))
        .mean()
        .fill_null(0.0)
        .alias(feature_alias(x, "c3", lag=lag))
    )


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

    Examples
    --------
    >>> import polars as pl
    >>> from zukunft import ts
    >>> df = pl.DataFrame({"value": [1, 2, 3, 2, 1]})
    >>> round(df.select(ts.partial_autocorrelation("value", lag=1)).item(), 4)
    0.0714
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

    Examples
    --------
    >>> import polars as pl
    >>> from zukunft import ts
    >>> df = pl.DataFrame({"value": [1, 2, 3, 4]})
    >>> df.select(ts.time_reversal_asymmetry_statistic("value", lag=1)).item()
    26.0
    """
    y = input_expr(x)
    return (
        (y.shift(lag) * (y.pow(2) - y.shift(2 * lag).pow(2)))
        .mean()
        .fill_null(0.0)
        .alias(feature_alias(x, "time_reversal_asymmetry_statistic", lag=lag))
    )
