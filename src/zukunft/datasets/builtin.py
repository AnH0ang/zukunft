"""Synthetic panels and monthly AirPassengers observations available offline."""

from __future__ import annotations

from datetime import date, datetime

import numpy as np
import polars as pl

from ..panel import offset
from .bundle import Dataset, make_bundle


def synthetic(
    n_series: int = 10,
    length: int = 100,
    h: int = 12,
    season: int = 7,
    freq: str = "1d",
    seed: int = 42,
    noise: float = 1.0,
) -> Dataset:
    """Generate seasonal signals with linear trends and independent noise.

    Parameters
    ----------
    n_series
        Number of distinct series.
    length
        Total observations per series, including the holdout.
    h
        Steps reserved for testing.
    season
        Period of the seasonal signal in steps.
    freq
        Polars interval between successive timestamps.
    seed
        Seed for the random number generator.
    noise
        Standard deviation of the innovations.

    Returns
    -------
    Dataset
        A synthetic forecasting benchmark.

    Examples
    --------
    >>> synthetic(2, 30, h=5).test.height
    10
    """
    if n_series < 1 or length <= h or h < 1 or season < 1:
        raise ValueError("synthetic requires positive counts and length greater than h.")
    times = np.arange(length)
    rng = np.random.default_rng(seed)
    y = (
        20
        + rng.uniform(0, 20, (n_series, 1))
        + times * rng.uniform(0.02, 0.2, (n_series, 1))
        + rng.uniform(2, 8, (n_series, 1)) * np.sin(2 * np.pi * times / season)
        + rng.normal(scale=noise, size=(n_series, length))
    )
    if freq.endswith("i"):
        grid = pl.Series(times * int(freq[:-1]))
    else:
        start = datetime(2000, 1, 1) if freq.endswith(("h", "s", "m")) else date(2000, 1, 1)
        end = pl.select(offset(pl.lit(start), length - 1, freq)).item()
        grid = (
            pl.datetime_range(start, end, freq, eager=True)
            if isinstance(start, datetime)
            else pl.date_range(start, end, freq, eager=True)
        )
    data = pl.DataFrame(
        {
            "id": np.repeat(np.arange(n_series), length),
            "time": pl.concat([grid] * n_series),
            "y": y.ravel(),
        }
    )
    return make_bundle(data, "synthetic", h, season, freq, seed=seed)


# Monthly AirPassengers observations from the R datasets package via Rdatasets.
# fmt: off
AIR = (
    112, 118, 132, 129, 121, 135, 148, 148, 136, 119, 104, 118,  # 1949
    115, 126, 141, 135, 125, 149, 170, 170, 158, 133, 114, 140,  # 1950
    145, 150, 178, 163, 172, 178, 199, 199, 184, 162, 146, 166,  # 1951
    171, 180, 193, 181, 183, 218, 230, 242, 209, 191, 172, 194,  # 1952
    196, 196, 236, 235, 229, 243, 264, 272, 237, 211, 180, 201,  # 1953
    204, 188, 235, 227, 234, 264, 302, 293, 259, 229, 203, 229,  # 1954
    242, 233, 267, 269, 270, 315, 364, 347, 312, 274, 237, 278,  # 1955
    284, 277, 317, 313, 318, 374, 413, 405, 355, 306, 271, 306,  # 1956
    315, 301, 356, 348, 355, 422, 465, 467, 404, 347, 305, 336,  # 1957
    340, 318, 362, 348, 363, 435, 491, 505, 404, 359, 310, 337,  # 1958
    360, 342, 406, 396, 420, 472, 548, 559, 463, 407, 362, 405,  # 1959
    417, 391, 419, 461, 472, 535, 622, 606, 508, 461, 390, 432,  # 1960
)
# fmt: on


def air_passengers() -> Dataset:
    """Return monthly international air passengers in thousands, 1949 to 1960.

    Parameters
    ----------
    None

    Returns
    -------
    Dataset
        The 144 monthly counts with the final year held out.

    Examples
    --------
    >>> air_passengers().train.cutoff
    datetime.date(1959, 12, 1)
    """
    data = pl.DataFrame(
        {
            "id": ["AirPassengers"] * len(AIR),
            "time": pl.date_range(date(1949, 1, 1), date(1960, 12, 1), "1mo", eager=True),
            "y": pl.Series(AIR, dtype=pl.Float64),
        }
    )
    return make_bundle(data, "air_passengers", 12, 12, "1mo", source="R datasets, AirPassengers")
