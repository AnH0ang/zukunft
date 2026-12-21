"""Run cold and warm timings in a single fresh interpreter for one cell."""

from __future__ import annotations

import json
import sys
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .suites import Cell


def memory_mb() -> float:
    """Return high-water resident memory in MiB."""
    if sys.platform == "win32":
        import psutil

        return psutil.Process().memory_info().peak_wset / 2**20
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (2**20 if sys.platform == "darwin" else 1024)


def measure(cell: Cell) -> dict:
    import zukunft

    from .runners.common import accuracy, load

    runner = import_module(f".runners.{cell.library}", package="benchmarks")
    data = load(cell)
    versions = {"zukunft": zukunft.__version__}
    for library in sorted({cell.library, "polars", "numpy", "torch", "lightgbm", "zukunft"}):
        try:
            versions[library] = version(library)
        except PackageNotFoundError:
            continue
    cold = runner.run(cell, data)
    result = runner.run(cell, data)
    peak = memory_mb()
    metrics = accuracy(data, result.result, cell) if result.result is not None else {}
    return {
        "series": data.all["unique_id"].n_unique(),
        "h": data.h,
        "season": data.season,
        "versions": json.dumps(versions, sort_keys=True),
        "cold_fit": cold.fit,
        "cold_predict": cold.predict,
        "fit": result.fit,
        "predict": result.predict,
        "total": result.fit + result.predict,
        "peak_mb": peak,
        **metrics,
    }


if __name__ == "__main__":
    result = measure(Cell(**json.loads(sys.argv[1])))
    Path(sys.argv[2]).write_text(json.dumps(result, allow_nan=False))
