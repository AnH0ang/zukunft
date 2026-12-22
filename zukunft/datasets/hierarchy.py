"""Load hierarchical series together with their summing matrices."""

from __future__ import annotations

from zipfile import ZipFile

import polars as pl

from .archives import Cache, cached_file, lookup_dataset
from .bundle import Dataset, make_bundle
from .sources import SOURCES

GROUPS = {
    "TourismSmall": (4, 4),
    "TourismLarge": (12, 12),
    "Labour": (8, 12),
    "Traffic": (14, 7),
    "Wiki2": (14, 7),
}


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
    key = lookup_dataset(group, GROUPS)
    h, season = GROUPS[key]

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
