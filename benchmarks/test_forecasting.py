"""Benchmark one complete forecast, feature extraction or backtest per round."""

from importlib import import_module
from importlib.metadata import PackageNotFoundError, version

import polars as pl
import pytest

from .runners.common import accuracy, load
from .suites import Cell


@pytest.fixture
def cell(request) -> Cell:
    return Cell(**request.param)


def test_forecasting(benchmark, cell):
    assert pl.thread_pool_size() == cell.threads
    runner = import_module(f".runners.{cell.library}", package="benchmarks")
    data = load(cell)

    def setup():
        # Models can mutate during fit. Start each round with an unfitted instance.
        return (runner.prepare(cell, data),), {}

    result = benchmark.pedantic(lambda run: run(), setup=setup, warmup_rounds=1, rounds=cell.rounds)

    versions = {}
    for package in sorted({cell.library, "zukunft", "polars", "numpy", "torch", "lightgbm"}):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            continue
    benchmark.extra_info.update(
        series=data.all["unique_id"].n_unique(), h=data.h, season=data.season, versions=versions
    )
    if cell.suite != "features":
        benchmark.extra_info.update(accuracy(data, result, cell))
