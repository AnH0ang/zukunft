"""Limit worker pools before pytest imports any optional model backends."""

import os

# Only collect performance tests when tests/benchmarks is requested explicitly.
collect_ignore = ["benchmarks"]

# Torch, sklearn and XGBoost can load separate OpenMP runtimes on macOS.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")
