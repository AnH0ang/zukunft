"""Limit numerical libraries before pytest imports the workloads."""

import os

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
    os.environ[name] = "1"


def pytest_benchmark_update_machine_info(machine_info):
    # Reports are public.
    machine_info.pop("node", None)
