"""Aggregate replicate measurements and compare compatible benchmark runs."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from statistics import median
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


def machine() -> dict:
    """Use a hardware label with no user name or host name."""
    cpu = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        cpu = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    elif Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    if platform.system() == "Windows":
        import psutil

        memory = psutil.virtual_memory().total
    else:
        memory = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    return {
        "cpu": cpu,
        "machine": f"{platform.system()}-{cpu}".replace(" ", "-").replace("/", "-"),
        "cores": os.cpu_count(),
        "memory_gib": round(memory / 2**30, 2),
        "python": platform.python_version(),
    }


def summarize(rows: Sequence[dict]) -> dict:
    """Take medians only over measurements from the same data and software."""
    if len({(r["series"], r["versions"], r["h"]) for r in rows}) != 1:
        raise ValueError("benchmark replicates must use identical versions and data")
    merged = dict(rows[0], repeats=len(rows))
    for column in (
        "cold_fit",
        "cold_predict",
        "fit",
        "predict",
        "total",
        "peak_mb",
        "mase",
        "smape",
        "owa",
    ):
        if merged.get(column) is not None:
            merged[column] = median(r[column] for r in rows)
    return merged


def regressions(
    current: pl.DataFrame, baseline: pl.DataFrame, threshold: float = 0.2
) -> pl.DataFrame:
    """Return warm timings exceeding the same cell's baseline by the supplied fraction."""
    ref = baseline.select(*KEYS, pl.col("total").alias("previous"))
    compared = current.join(ref, on=KEYS, validate="m:1")
    return compared.filter(pl.col("total") > pl.col("previous") * (1 + threshold))


def read_results(path: Path) -> pl.DataFrame:
    """Load JSON records, preserving each environment's own set of packages."""
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not all(isinstance(row, dict) for row in records):
        raise ValueError(f"Expected a JSON array of benchmark records in {path}")
    for row in records:
        # A Polars struct would add null fields from unrelated environments.
        if "versions" in row:
            row["versions"] = json.dumps(row["versions"], sort_keys=True)
    return pl.DataFrame(records, infer_schema_length=None)


def write_results(data: pl.DataFrame, path: Path) -> None:
    """Replace a result or diagnostic file atomically with strict UTF-8 JSON."""
    if path.suffix.lower() != ".json":
        raise ValueError("Benchmark results require a JSON file with a .json extension")
    records = data.to_dicts()
    for row in records:
        if isinstance(row.get("versions"), str):
            row["versions"] = json.loads(row["versions"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        staging = Path(temp) / path.name
        with staging.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(records, stream, indent=2, allow_nan=False, ensure_ascii=False)
            stream.write("\n")
        staging.replace(path)


def store(rows: list[dict], path: Path) -> pl.DataFrame:
    """Append a suite without erasing unrelated cells measured the same day."""
    fields = {name: pl.Float64 for name in ("fit", "predict", "total", "mase", "smape", "owa")}
    data = pl.DataFrame(rows, schema_overrides=fields, infer_schema_length=None)
    merged = data
    if path.exists():
        older = read_results(path).join(data, on=KEYS, how="anti")
        merged = pl.concat([older, data], how="diagonal_relaxed")
    write_results(merged.sort(KEYS), path)
    return data


def show_results(rows: list[dict], output: Path, baseline: Path | None) -> None:
    """Display and compare only the cells measured by this invocation."""
    data = pl.DataFrame(rows, infer_schema_length=None)
    metrics = [k for k in ("mase", "smape", "owa") if k in data]
    table = data.select("suite", "library", "model", "fit", "predict", "peak_mb", *metrics)
    sys.stdout.write(f"{table}\nSaved {output}\n")
    if baseline is None:
        if not rows[0]["smoke"]:
            return
        baseline = Path(__file__).parent / "baselines" / f"{rows[0]['machine']}.json"
        if not baseline.exists():
            sys.stderr.write(f"No baseline yet for this machine at {baseline}.\n")
            return
    reference = read_results(baseline)
    missing = data.join(reference, on=KEYS, how="anti")
    if len(missing):
        raise SystemExit(f"No matching baseline for {missing.select(KEYS)}")
    slow = regressions(data, reference)
    if len(slow):
        details = slow.select("suite", "dataset", "model", "library", "total", "previous")
        raise SystemExit(f"Benchmark regression exceeding 20%\n{details}")
