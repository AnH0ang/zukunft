"""Shared inputs and reporting for the two benchmark suites."""

import os
from pathlib import Path

import pytest

import zukunft as zk


def pytest_runtest_setup(item):
    # pytest-codspeed 5.1 divides per-call times by the batch size again in
    # its terminal table. Use one call per round on every timer resolution.
    if item.config.getoption("--codspeed", default=False):
        item.add_marker(pytest.mark.codspeed_benchmark(min_time=0))


@pytest.fixture(scope="module", params=[10, 100], ids=lambda n: f"{n}-series")
def daily(request):
    return zk.datasets.synthetic(n_series=request.param, length=365, h=14, season=7, seed=82)


@pytest.fixture(scope="module", params=[10, 1000], ids=lambda n: f"{n}-series")
def panel(request):
    return zk.datasets.synthetic(n_series=request.param, length=365, seed=82).panel


def pytest_terminal_summary(config):
    """Show typical per-call timings alongside CodSpeed's best times in CI."""
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    codspeed = config.pluginmanager.get_plugin("codspeed_plugin")
    if not summary or not codspeed or not codspeed.is_codspeed_enabled:
        return

    results = codspeed.instrument.get_result_dict().get("benchmarks", [])
    if not results:
        return

    with Path(summary).open("a", encoding="utf-8") as report:
        report.write("### Wall time per call\n\n")
        report.write("| Benchmark | Median (ms) | Middle 50% (ms) | Target rounds |\n")
        report.write("| --- | ---: | ---: | ---: |\n")
        for result in results:
            stats = result["stats"]
            report.write(
                f"| `{result['name']}` | {stats['median_ns'] / 1e6:.3f} "
                f"| {stats['q1_ns'] / 1e6:.3f}–{stats['q3_ns'] / 1e6:.3f} "
                f"| {stats['rounds']} |\n"
            )
