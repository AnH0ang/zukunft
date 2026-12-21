"""Standard benchmark panels, complete with holdouts and scoring rules."""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import polars as pl

from . import metrics
from .panel import Panel, offset
from .sources import AIR, SOURCES

__all__ = [
    "Dataset",
    "catalog",
    "synthetic",
    "air_passengers",
    "m1",
    "m3",
    "m4",
    "m5",
    "vn1",
    "vn2",
    "hierarchical",
    "long_horizon",
    "monash",
    "tourism",
]


@dataclass(frozen=True)
class Dataset:
    """A benchmark with its training view and held-out observations.

    Parameters
    ----------
    panel
        Full panel including held-out observations.
    train
        Training view with unavailable values masked.
    test
        Raw held-out observations.
    h
        Number of held-out steps.
    season
        Seasonal period used to scale errors.
    metrics
        Recommended forecast scores.
    info
        Dataset source and metadata.

    Returns
    -------
    Dataset
        A ready-to-use train and test split.

    Examples
    --------
    >>> air_passengers().test.height
    12
    """

    panel: Panel
    train: Panel
    test: pl.DataFrame
    h: int
    season: int
    metrics: tuple[metrics.Metric, ...]
    info: dict[str, Any]


def make_bundle(
    frame: pl.LazyFrame | pl.DataFrame,
    name: str,
    h: int,
    season: int,
    freq: str = "1i",
    **metadata: Any,
) -> Dataset:
    if h < 1 or season < 1:
        raise ValueError("Dataset horizon and season must be positive.")
    p = Panel(frame, keys="id", time="time", target="y", freq=freq)
    cutoff = p.frame.select(offset(pl.col("time").max(), -h, freq)).collect().item()
    if cutoff is None:
        raise ValueError(f"{name} contains no usable series.")
    test = p.frame.filter(pl.col("time") > cutoff).sort("id", "time").collect()
    return Dataset(
        p,
        p.as_of(cutoff),
        test,
        h,
        season,
        (metrics.mase(season), metrics.smape()),
        {"name": name, **metadata},
    )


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


def read_archive(name: str, root: Path) -> Path:
    url, digest = SOURCES[name]
    archive = root / f"{name}.zip"
    if not archive.exists():
        temp = tempfile.NamedTemporaryFile(dir=root, delete=False)
        try:
            with temp, urlopen(url, timeout=120) as response:
                shutil.copyfileobj(response, temp)
            verify_checksum(Path(temp.name), digest)
            os.replace(temp.name, archive)
        finally:
            Path(temp.name).unlink(missing_ok=True)
    else:
        verify_checksum(archive, digest)
    return archive


def verify_checksum(path: Path, digest: str) -> None:
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(
                f"Dataset checksum mismatch for {path.name}. Check the source and remove the corrupt archive."
            )


Cache = Path | str | None


def cached_file(
    name: str, cache_dir: Cache, read: Callable[[ZipFile], pl.DataFrame], suffix: str = ""
) -> pl.LazyFrame:
    if name not in SOURCES:
        raise ValueError(f"Unknown dataset {name!r}. Check datasets.catalog().")
    if not suffix.replace("_", "").isalnum() and suffix:
        raise ValueError("Invalid dataset group.")
    root = Path(cache_dir or os.environ.get("ZUKUNFT_CACHE", Path.home() / ".cache" / "zukunft"))
    root.mkdir(exist_ok=True, parents=True)
    path = root / f"{name}{suffix}-{SOURCES[name][1][:10]}.parquet"
    if not path.exists():
        with ZipFile(read_archive(name, root)) as z:
            frame = read(z)
        with tempfile.NamedTemporaryFile(dir=root, delete=False) as temp:
            temporary = Path(temp.name)
        try:
            frame.write_parquet(temporary)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    return pl.scan_parquet(path)


def read_tsf(archive: ZipFile) -> pl.DataFrame:
    member = next(path for path in archive.namelist() if path.lower().endswith(".tsf"))
    text = archive.read(member).decode("latin-1").splitlines()
    start = next(i + 1 for i, line in enumerate(text) if line.strip().lower() == "@data")
    meta = dict(
        line.split(maxsplit=1) for line in text[:start] if line.startswith("@") and " " in line
    )
    series = [
        (fields[0], fields[-1])
        for row in text[start:]
        if row and not row.startswith("#")
        for fields in [row.split(":")]
    ]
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


def read_sales(z: ZipFile) -> pl.DataFrame:
    parts = [f for f in z.namelist() if f.endswith("Sales.csv")]
    if "Week" in parts[0]:
        parts = [parts[-1]]
    data = []
    for path in parts:
        frame = pl.read_csv(z.read(path))
        keys = [c for c in frame.columns if "-" not in c]
        data.append(
            frame.with_columns(pl.concat_str(keys, separator="/").alias("id"))
            .drop(keys)
            .unpivot(index="id", variable_name="time", value_name="y")
            .with_columns(pl.col("time").str.to_date(), pl.col("y").cast(pl.Float64))
        )
    return pl.concat(data).sort("id", "time")


def vn1(*, cache_dir: Cache = None) -> Dataset:
    """Load weekly sales from all three VN1 competition phases.

    Parameters
    ----------
    cache_dir
        Optional local cache location.

    Returns
    -------
    Dataset
        Sales by client, warehouse and product with phase 2 held out.

    Examples
    --------
    >>> data = vn1()
    >>> data.h
    13
    """
    return make_bundle(
        cached_file("vn1-forecasting-competition", cache_dir, read_sales), "vn1", 13, 52, "1w"
    )


def vn2(*, cache_dir: Cache = None) -> Dataset:
    """Load weekly VN2 sales, holding out the eight competition weeks.

    Parameters
    ----------
    cache_dir
        Optional local cache location.

    Returns
    -------
    Dataset
        Store and product histories.

    Examples
    --------
    >>> data = vn2()
    >>> data.h
    8
    """
    return make_bundle(
        cached_file("vn2-inventory-competition", cache_dir, read_sales), "vn2", 8, 52, "1w"
    )


def m5(*, cache_dir: Cache = None) -> Dataset:
    """Load store-item daily sales with the 28-day M5 evaluation split.

    Parameters
    ----------
    cache_dir
        Optional cache location for the complete daily panel.

    Returns
    -------
    Dataset
        Sales units with one series per item and store combination.

    Examples
    --------
    >>> data = m5()
    >>> data.h
    28
    """

    def read(z: ZipFile) -> pl.DataFrame:
        pieces = []
        for split in ("train", "test"):
            frame = pl.read_csv(z.read(f"sales_{split}_evaluation.csv"))
            cols = [col for col in frame.columns if col.startswith("d_")]
            x = frame.select(
                pl.concat_str("store_id", "item_id", separator="/").alias("id"),
                pl.concat_list(cols).alias("y"),
            )
            start = int(cols[0][2:])
            grid = pl.date_range(date(2011, 1, 29), date(2016, 6, 19), "1d", eager=True)
            selected = grid.slice(start - 1, len(cols))
            pieces.append(
                x.explode("y").with_columns(
                    pl.Series("time", np.tile(selected.to_numpy(), x.height)),
                    pl.col("y").cast(pl.Float64),
                )
            )
        return pl.concat(pieces).select("id", "time", "y")

    return make_bundle(
        cached_file("m5", cache_dir, read), "m5", 28, 7, "1d", source=SOURCES["m5"][0]
    )


_HIER = {
    "TourismSmall": (4, 4),
    "TourismLarge": (12, 12),
    "Labour": (8, 12),
    "Traffic": (14, 7),
    "Wiki2": (14, 7),
}
_LONG = {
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


def lookup_dataset(name: str, groups: dict[str, Any]) -> str:
    for key in groups:
        if name.lower() == key.lower():
            return key
    raise ValueError(f"Unknown group {name!r}. Choose from {list(groups)}.")


def hierarchical(group: str = "TourismSmall", *, cache_dir: Cache = None) -> Dataset:
    """Load a published hierarchical benchmark.

    Parameters
    ----------
    group
        Name of the dataset group.
    cache_dir
        Optional directory for downloaded files and cached panels.

    Returns
    -------
    Dataset
        All published nodes on a common step index, with the summing matrix in info.

    Examples
    --------
    >>> data = hierarchical("TourismSmall")
    >>> data.h
    4
    """
    key = lookup_dataset(group, _HIER)
    h, season = _HIER[key]

    def read(z: ZipFile) -> pl.DataFrame:
        raw = pl.read_csv(z.read(f"{key}/data.csv"))
        return (
            raw.drop(raw.columns[0])
            .with_row_index("time")
            .unpivot(index="time", variable_name="id", value_name="y")
            .select("id", pl.col("time").cast(pl.Int64), pl.col("y").cast(pl.Float64))
        )

    def matrix(z: ZipFile) -> pl.DataFrame:
        raw = pl.read_csv(z.read(f"{key}/agg_mat.csv"))
        return raw.rename({raw.columns[0]: "node"})

    source = cached_file("hierarchy", cache_dir, read, key)
    summing = cached_file("hierarchy", cache_dir, matrix, key + "_matrix")
    return make_bundle(
        source,
        "hierarchical",
        h,
        season,
        group=key,
        matrix=summing.collect(),
        source=SOURCES["hierarchy"][0],
    )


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
    key = lookup_dataset(group, _LONG)
    freq, season = _LONG[key]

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


def catalog() -> pl.DataFrame:
    """List dataset identifiers, origins and file checksums.

    Parameters
    ----------
    None

    Returns
    -------
    pl.DataFrame
        Catalogue metadata without downloading any datasets.

    Examples
    --------
    >>> "synthetic" in catalog()["name"]
    True
    """
    rows: list[tuple[str, str, str | None]] = [
        ("synthetic", "generated", None),
        ("air_passengers", "R datasets", None),
    ]
    for name, (url, digest) in SOURCES.items():
        name = {
            "long": "long_horizon",
            "hierarchy": "hierarchical",
            "vn1-forecasting-competition": "vn1",
            "vn2-inventory-competition": "vn2",
        }.get(name, name)
        rows.append((name, url, digest))
    return pl.DataFrame(
        rows, schema={"name": pl.String, "source": pl.String, "sha256": pl.String}, orient="row"
    ).sort("name")
