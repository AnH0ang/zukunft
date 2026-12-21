"""Read Monash TSF collections and their competition holdouts."""

from __future__ import annotations

from zipfile import ZipFile

import polars as pl

from .archives import Cache, cached_file
from .bundle import Dataset, make_bundle
from .sources import SOURCES


def read_tsf(archive: ZipFile) -> pl.DataFrame:
    """Parse the TSF file and align the final observation of every series at step zero."""
    member = next(path for path in archive.namelist() if path.lower().endswith(".tsf"))
    text = archive.read(member).decode("latin-1").splitlines()
    start = next(i + 1 for i, line in enumerate(text) if line.strip().lower() == "@data")
    meta = dict(
        line.split(maxsplit=1) for line in text[:start] if line.startswith("@") and " " in line
    )
    series = []
    for row in text[start:]:
        if row and not row.startswith("#"):
            fields = row.split(":")
            series.append((fields[0], fields[-1]))
    # Align competition horizons at zero even when start dates differ or are absent.
    data = pl.DataFrame(series, schema=["id", "values"], orient="row")
    return (
        data.with_columns(pl.col("values").str.split(",").alias("y"))
        .select(
            "id",
            pl.int_ranges(1 - pl.col("y").list.len().cast(pl.Int64), 1).alias("time"),
            pl.col("y").list.eval(pl.element().replace("?", None).cast(pl.Float64)),
            pl.lit(int(meta.get("@horizon", "0"))).alias("_h"),
            pl.lit(meta.get("@frequency", "other")).alias("_freq"),
        )
        .explode("y", "time")
    )


def monash(name: str, *, h: int | None = None, cache_dir: Cache = None) -> Dataset:
    """Load a pinned Monash archive series collection.

    Parameters
    ----------
    name
        Monash collection identifier.
    h
        Optional override for the holdout length.
    cache_dir
        Optional directory for downloaded files and cached panels.

    Returns
    -------
    Dataset
        An integer panel aligned at each series' final observation.

    Examples
    --------
    >>> data = monash("tourism_monthly")
    >>> data.h
    24
    """
    name = name.lower()
    if name in {
        "hierarchy",
        "long",
        "m5",
        "vn1-forecasting-competition",
        "vn2-inventory-competition",
    }:
        raise ValueError(f"{name!r} is not a Monash collection. Use its dedicated dataset loader.")
    data = cached_file(name, cache_dir, read_tsf)
    horizon, freq = data.select("_h", "_freq").head(1).collect().row(0)
    season = {
        "yearly": 1,
        "quarterly": 4,
        "monthly": 12,
        "weekly": 52,
        "daily": 7,
        "hourly": 24,
        "half_hourly": 48,
        "10_minutes": 144,
        "minutely": 60,
    }.get(freq, 1)
    if name in {"m4_weekly", "m4_daily"}:
        # The competition scales errors by one-step naive differences here.
        season = 1
    return make_bundle(
        data.drop("_h", "_freq"),
        name,
        h if h is not None else (horizon or season),
        season,
        source=SOURCES[name][0],
        frequency=freq,
    )


def m1(group: str = "monthly", *, cache_dir: Cache = None) -> Dataset:
    """Load a group from the M1 forecasting competition.

    Parameters
    ----------
    group
        Name of the dataset group.
    cache_dir
        Optional directory for downloaded files and cached panels.

    Returns
    -------
    Dataset
        Competition panel and prescribed holdout.

    Examples
    --------
    >>> data = m1("monthly")
    >>> data.h
    18
    """
    return monash("m1_" + group.lower(), cache_dir=cache_dir)


def m3(group: str = "monthly", *, cache_dir: Cache = None) -> Dataset:
    """Load a group from the M3 forecasting competition.

    Parameters
    ----------
    group
        Name of the dataset group.
    cache_dir
        Optional directory for downloaded files and cached panels.

    Returns
    -------
    Dataset
        Competition panel and prescribed holdout.

    Examples
    --------
    >>> data = m3("yearly")
    >>> data.h
    6
    """
    return monash("m3_" + group.lower(), cache_dir=cache_dir)


def m4(group: str = "monthly", *, cache_dir: Cache = None) -> Dataset:
    """Load a group from the M4 forecasting competition.

    Parameters
    ----------
    group
        Name of the dataset group.
    cache_dir
        Optional directory for downloaded files and cached panels.

    Returns
    -------
    Dataset
        Competition panel and prescribed holdout.

    Examples
    --------
    >>> data = m4("daily")
    >>> data.h
    14
    """
    return monash("m4_" + group.lower(), cache_dir=cache_dir)


def tourism(group: str = "monthly", *, cache_dir: Cache = None) -> Dataset:
    """Load a tourism competition panel from Monash.

    Parameters
    ----------
    group
        Name of the dataset group.
    cache_dir
        Optional directory for downloaded files and cached panels.

    Returns
    -------
    Dataset
        Monthly, quarterly or yearly tourism series.

    Examples
    --------
    >>> data = tourism("monthly")
    >>> data.h
    24
    """
    return monash("tourism_" + group.lower(), cache_dir=cache_dir)
