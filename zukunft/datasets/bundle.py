"""Build a training panel and holdout from the same time series."""

from __future__ import annotations

from typing import TypedDict, Unpack

import polars as pl
from attrs import field, frozen

from zukunft import metrics
from zukunft.panel import Panel, offset


class Metadata(TypedDict, total=False):
    """Optional details supplied by a dataset loader."""

    source: str
    group: str
    frequency: str
    seed: int
    matrix: pl.DataFrame


class DatasetInfo(Metadata):
    """Dataset name and available metadata."""

    name: str


@frozen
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
    >>> from zukunft.datasets import air_passengers
    >>> air_passengers().test.height
    12
    """

    panel: Panel
    train: Panel
    test: pl.DataFrame = field(eq=id)
    h: int
    season: int
    metrics: tuple[metrics.Metric, ...]
    info: DatasetInfo


def make_bundle(
    frame: pl.LazyFrame | pl.DataFrame,
    name: str,
    h: int,
    season: int,
    freq: str = "1i",
    **metadata: Unpack[Metadata],
) -> Dataset:
    """Hold out the final h steps and attach seasonal scoring rules and metadata."""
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
