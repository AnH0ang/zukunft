"""Weekly VN sales and daily M5 store-item histories."""

from __future__ import annotations

from datetime import date
from zipfile import ZipFile

import numpy as np
import polars as pl

from .archives import Cache, cached_file
from .bundle import Dataset, make_bundle
from .sources import SOURCES


def read_sales(z: ZipFile) -> pl.DataFrame:
    """Combine the VN1 phases or read the last cumulative VN2 snapshot."""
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
        grid = pl.date_range(date(2011, 1, 29), date(2016, 6, 19), "1d", eager=True)
        pieces = []
        for split in ("train", "test"):
            frame = pl.read_csv(z.read(f"sales_{split}_evaluation.csv"))
            cols = [col for col in frame.columns if col.startswith("d_")]
            x = frame.select(
                pl.concat_str("store_id", "item_id", separator="/").alias("id"),
                pl.concat_list(cols).alias("y"),
            )
            start = int(cols[0][2:])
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
