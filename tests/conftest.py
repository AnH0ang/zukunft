"""Keep numerical-library thread counts deterministic across optional backends."""

import os

# Collect performance tests only when tests/benchmarks is requested explicitly.
collect_ignore = ["benchmarks"]

# The macOS wheels of Torch, sklearn and XGBoost can load distinct OpenMP
# runtimes. Running their worker pools together can crash the Python process.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
