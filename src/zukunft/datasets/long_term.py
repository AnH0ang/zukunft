"""Load long-horizon targets with the published sampling frequency."""

from __future__ import annotations

from zipfile import ZipFile

import polars as pl

from .archives import Cache, cached_file, lookup_dataset
from .bundle import Dataset, make_bundle
from .sources import SOURCES

GROUPS = {
    "ETTh1": ("1h", 24),
    "ETTh2": ("1h", 24),
    "ETTm1": ("15m", 96),
    "ETTm2": ("15m", 96),
    "weather": ("10m", 144),
    "traffic": ("1h", 24),
    "Exchange": ("1d", 7),
    "ili": ("1w", 52),
    "ECL": ("1h", 24),
}


def long_horizon(group: str = "ETTh1", *, h: int = 96, cache_dir: Cache = None) -> Dataset:
    """Load long-horizon targets from the N-HiTS benchmark.

    Parameters
    ----------
    group
        Name of the dataset group.
    h
        Forecast horizon in steps.
    cache_dir
        Optional directory for downloaded files and cached panels.

    Returns
    -------
    Dataset
        Time-indexed targets using the multivariate edition when published.

    Examples
    --------
    >>> data = long_horizon("ETTh1")
    >>> data.h
    96
    """
    key = lookup_dataset(group, GROUPS)
    freq, season = GROUPS[key]

    def read(z: ZipFile) -> pl.DataFrame:
        entry = next(
            f"{key}/{k}/df_y.csv" for k in ("M", "S") if f"{key}/{k}/df_y.csv" in z.namelist()
        )
        raw = pl.read_csv(z.read(entry), try_parse_dates=True)
        return raw.select(
            pl.col("unique_id").cast(pl.String).alias("id"),
            pl.col("ds").alias("time"),
            pl.col("y").cast(pl.Float64),
        )

    return make_bundle(
        cached_file("long", cache_dir, read, key),
        "long_horizon",
        h,
        season,
        freq,
        group=key,
        source=SOURCES["long"][0],
    )
