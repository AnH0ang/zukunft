"""Select matched workloads and set thread counts before importing numerical libraries."""

import os
from argparse import ArgumentTypeError
from dataclasses import asdict, replace

import pytest

from .suites import DATASETS, cells


def positive(value: str) -> int:
    if not value.isdecimal() or int(value) < 1:
        raise ArgumentTypeError("Expected a positive integer")
    return int(value)


def pytest_addoption(parser):
    group = parser.getgroup("forecasting")
    group.addoption("--suite", choices=["all", *DATASETS], default="all")
    group.addoption("--dataset", choices=sorted({"synthetic"}.union(*DATASETS.values())))
    group.addoption("--model")
    group.addoption("--library")
    group.addoption(
        "--sample",
        type=lambda value: value if value == "full" else positive(value),
        help="Override the matched sample size with a count or 'full'",
    )
    group.addoption("--threads", type=positive, default=1)


def pytest_configure(config):
    for name in (
        "POLARS_MAX_THREADS",
        "NUMBA_NUM_THREADS",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = str(config.option.threads)


def pytest_benchmark_update_machine_info(machine_info):
    # Reports are published. Retain the CPU description without the host name.
    machine_info.pop("node", None)


def pytest_generate_tests(metafunc):
    if "cell" not in metafunc.fixturenames:
        return
    options = metafunc.config.option
    suites = DATASETS if options.suite == "all" else [options.suite]
    cases = []
    for suite in suites:
        if options.dataset and options.dataset not in (*DATASETS[suite], "synthetic"):
            continue
        for cell in cells(
            suite,
            dataset=options.dataset,
            threads=options.threads,
            sample=None if options.sample == "full" else options.sample,
            library=options.library,
            model=options.model,
        ):
            if options.sample == "full":
                cell = replace(cell, sample=None)
            label = f"{cell.suite}-{cell.dataset}-{cell.model}-{cell.library}"
            if cell.smoke:
                label = f"smoke-{label}"
            cases.append(
                pytest.param(
                    asdict(cell),
                    id=f"{label}-{cell.sample or 'full'}-{cell.threads}t",
                    marks=pytest.mark.benchmark(group=suite),
                )
            )
    if not cases:
        raise pytest.UsageError("No benchmarks match the selected filters")
    metafunc.parametrize("cell", cases, indirect=True)
