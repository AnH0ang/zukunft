"""Time one execution of each benchmark, including expensive model fits."""

import os
from functools import cache, partial

import pytest


@pytest.fixture
def measure(benchmark, pytestconfig):
    mode = pytestconfig.getoption("codspeed_mode", default=None)
    if mode is None:
        if "CODSPEED_ENV" in os.environ:
            mode = os.getenv("CODSPEED_RUNNER_MODE")
        elif pytestconfig.getoption("codspeed", default=False):
            mode = "walltime"

    def once(target, /, *args, **kwargs):
        run = partial(target, *args, **kwargs)
        if mode == "walltime":
            # pytest-codspeed 5.1 calls the target again after timing to get its result.
            # Only reuse that result in walltime mode. Profiling modes warm up first.
            run = cache(run)
        return benchmark.pedantic(run, rounds=1, iterations=1, warmup_rounds=0)

    return once
