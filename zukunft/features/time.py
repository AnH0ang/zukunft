"""Seasonal harmonics and holiday calendars."""

from __future__ import annotations

import math
from functools import lru_cache

import polars as pl


def fourier(time: str, season: float, order: int) -> list[pl.Expr]:
    """Construct sine and cosine harmonics on the ordered time grid.

    Parameters
    ----------
    time
        Timestamp column name.
    season
        Period in steps, including fractional periods.
    order
        Number of sine and cosine pairs.

    Returns
    -------
    list of pl.Expr
        Sine and cosine columns, starting at phase zero.

    Examples
    --------
    >>> len(fourier("date", season=365.25, order=3))
    6
    """
    if not math.isfinite(season) or season <= 0 or not isinstance(order, int) or order < 1:
        raise ValueError("fourier needs a positive period and a positive integer order.")
    phase = (pl.col(time).rank("dense") - 1) * (math.tau / season)
    return [
        expr
        for i in range(1, order + 1)
        for expr in (
            (phase * i).sin().alias(f"{time}_sin{i}"),
            (phase * i).cos().alias(f"{time}_cos{i}"),
        )
    ]


@lru_cache(maxsize=32)
def holiday_dates(country: str) -> pl.Series:
    """Return sorted holiday dates for the country from 1900 through 2200."""
    try:
        from holidays import country_holidays
    except ImportError as error:
        raise ImportError("Install zukunft[holidays] to build a holiday calendar.") from error
    days = country_holidays(country, years=range(1900, 2201))
    return pl.Series(sorted(days), dtype=pl.Date)


def holidays(time: str, country: str, distance: bool = False) -> list[pl.Expr]:
    """Look up country holidays on a calendar spanning 1900 to 2200.

    Parameters
    ----------
    time
        Date column name.
    country
        Country code understood by the holidays package.
    distance
        Include calendar days since the previous holiday and until the next.

    Returns
    -------
    list of pl.Expr
        A flag and optional distances to the next and from the previous holiday.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("holidays"):
    ...     assert len(holidays("date", "DE", distance=True)) == 3
    """
    calendar = holiday_dates(country)
    day = pl.col(time).cast(pl.Date)
    h = pl.lit(calendar)
    result = [day.is_in(h.implode()).alias("is_holiday")]
    if distance:
        next_idx = h.search_sorted(day, side="left")
        prev_idx = h.search_sorted(day, side="right").cast(pl.Int64) - 1
        after = h.gather(pl.when(next_idx < len(calendar)).then(next_idx))
        before = h.gather(pl.when(prev_idx >= 0).then(prev_idx))
        result.extend(
            [
                (after - day).dt.total_days().alias("to_holiday"),
                (day - before).dt.total_days().alias("since_holiday"),
            ]
        )
    return result
