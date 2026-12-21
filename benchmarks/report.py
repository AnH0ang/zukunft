"""Read pytest-benchmark reports and the published historical JSON arrays."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

KEYS = [
    "machine",
    "threads",
    "suite",
    "model",
    "library",
    "dataset",
    "series",
    "h",
    "season",
    "smoke",
]


def _forecast_rows(report: dict) -> list[dict]:
    """Project native pytest-benchmark fields into the notebook's per-case columns."""
    host = report["machine_info"]
    cpu = host["cpu"].get("brand_raw") or host["processor"] or host["machine"]
    return [
        {
            **test["params"]["cell"],
            # A features-only run has no predictions to score.
            "mase": None,
            "smape": None,
            "owa": None,
            **test["extra_info"],
            "cpu": cpu,
            "cores": host["cpu"].get("count"),
            "machine": f"{host['system']}-{cpu}".replace(" ", "-").replace("/", "-"),
            "python": host["python_version"],
            "revision": report["commit_info"]["id"],
            "pytest_benchmark": report["version"],
            "repeats": test["stats"]["rounds"],
            # pytest-benchmark's "total" sums every round.
            "total": test["stats"]["median"],
        }
        for test in report["benchmarks"]
    ]


def read_results(path: Path) -> pl.DataFrame:
    """Load JSON records, preserving each environment's own set of packages."""
    records = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(records, dict) and "benchmarks" in records:
        records = _forecast_rows(records)
    if not isinstance(records, list) or not all(isinstance(row, dict) for row in records):
        raise ValueError(f"Expected a pytest-benchmark report or JSON array in {path}")
    for row in records:
        # A Polars struct would add null fields from unrelated environments.
        if "versions" in row:
            row["versions"] = json.dumps(row["versions"], sort_keys=True)
    return pl.DataFrame(records, infer_schema_length=None)


def write_results(data: pl.DataFrame, path: Path) -> None:
    """Write the separate, untimed reference diagnostics as strict UTF-8 JSON."""
    if path.suffix.lower() != ".json":
        raise ValueError("Benchmark results require a JSON file with a .json extension")
    records = data.to_dicts()
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        staging = Path(temp) / path.name
        with staging.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(records, stream, indent=2, allow_nan=False, ensure_ascii=False)
            stream.write("\n")
        staging.replace(path)
