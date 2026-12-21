"""Opt-in release comparisons. Run explicitly with pytest benchmarks/compare.py."""

from importlib.metadata import version
from pathlib import Path

import polars as pl
import pytest

from . import engines
from .data import accuracy, load

CASES = pl.read_csv(Path(__file__).with_name("comparisons.csv"))


@pytest.mark.parametrize(
    "suite,dataset,model,sample,library",
    [
        (suite, dataset, model, sample, library)
        for suite, dataset, model, sample, reference in CASES.iter_rows()
        for library in ("zukunft", reference)
    ],
)
def test_compare(benchmark, suite, dataset, model, sample, library):
    data = load(dataset, suite, sample)
    prepare = getattr(engines, library)

    def setup():
        # The fitted state belongs to one round. Exclude its construction from timing.
        return (prepare(data, model, suite),), {}

    result = benchmark.pedantic(lambda run: run(), setup=setup, warmup_rounds=1, rounds=3)
    packages = {library, "zukunft", "polars", "numpy"}
    if suite == "neural":
        packages.add("torch")
    if model in ("Direct", "Recursive"):
        packages.add("lightgbm")
    benchmark.extra_info.update(
        series=data.all["unique_id"].n_unique(),
        h=data.h,
        season=data.season,
        threads=pl.thread_pool_size(),
        versions={name: version(name) for name in sorted(packages)},
    )
    if suite != "features":
        benchmark.extra_info.update(accuracy(data, result))
