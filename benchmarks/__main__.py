"""Launch isolated benchmark processes and store JSON results."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import asdict, replace
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from .suites import DATASETS, Cell, cells

THREADS = (
    "POLARS_MAX_THREADS",
    "NUMBA_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
ROOT = Path(__file__).resolve().parents[1]


def execute(cell: Cell, timeout: float) -> dict:
    """Run one replicate in a clean process with all thread counts fixed before import."""
    env = dict(os.environ)
    env.update({k: str(cell.threads) for k in THREADS})
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), env.get("PYTHONPATH", "")])
    env["PYTHONHASHSEED"] = "82"
    with TemporaryDirectory() as work:
        result = Path(work) / "result.json"
        command = [
            sys.executable,
            "-m",
            "benchmarks._worker",
            json.dumps(asdict(cell)),
            str(result),
        ]
        subprocess.run(command, env=env, cwd=ROOT, timeout=timeout, check=True)
        return json.loads(result.read_text())


def benchmark(cell: Cell, timeout: float, repeats: int) -> dict:
    """Rerun the whole cell on a marked sample if the full dataset times out."""
    from .report import summarize

    try:
        results = [execute(cell, timeout) for _ in range(repeats)]
        timed_out = False
    except subprocess.TimeoutExpired:
        if cell.sample is not None:
            raise
        cell = replace(cell, sample=32)
        results = [execute(cell, timeout) for _ in range(repeats)]
        timed_out = True
    return {**asdict(cell), **summarize(results), "timed_out": timed_out}


def main(argv: list[str] | None = None) -> None:

    from .report import KEYS, machine, read_results, regressions, store

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=tuple(DATASETS))
    parser.add_argument(
        "--dataset", help="dataset name, e.g. m3.monthly, m4.hourly, vn1 or synthetic"
    )
    parser.add_argument("--library")
    parser.add_argument("--model")
    parser.add_argument("--sample", type=int)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=1800, help="seconds per replicate")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument(
        "--list", action="store_true", help="list benchmark cells without executing them"
    )
    args = parser.parse_args(argv)
    if args.repeats < 1 or args.timeout <= 0:
        parser.error("repeats and timeout must be positive")
    plan = cells(
        args.suite,
        dataset=args.dataset,
        library=args.library,
        model=args.model,
        threads=args.threads,
        sample=args.sample,
    )
    if not plan:
        parser.error("no benchmark cells match the selected filters")
    if args.list:
        for cell in plan:
            sys.stdout.write(json.dumps(asdict(cell)) + "\n")
        return
    host = machine()
    output = args.output or ROOT / "benchmarks/results" / f"{date.today()}-{host['machine']}.json"
    baseline = args.baseline or ROOT / "benchmarks/baselines" / f"{host['machine']}.json"
    rows = []
    for cell in plan:
        sys.stderr.write(f"{cell.dataset}  {cell.suite}  {cell.library}  {cell.model}\n")
        rows.append({**host, **benchmark(cell, args.timeout, args.repeats)})
    data = store(rows, output)
    sys.stdout.write(
        str(
            data.select(
                "suite",
                "library",
                "model",
                "fit",
                "predict",
                "peak_mb",
                *[k for k in ("mase", "smape", "owa") if k in data],
            )
        )
        + "\n"
    )
    sys.stdout.write(f"Saved {output}\n")
    if args.baseline or (args.suite == "smoke" and baseline.exists()):
        reference = read_results(baseline)
        missing = data.join(reference, on=KEYS, how="anti")
        if len(missing):
            raise SystemExit(f"No matching baseline for {missing.select(KEYS)}")
        slow = regressions(data, reference)
        if len(slow):
            raise SystemExit(f"Benchmark regression exceeding 20%\n{slow}")
    elif args.suite == "smoke":
        sys.stderr.write(f"No baseline yet for this machine at {baseline}.\n")


if __name__ == "__main__":
    main()
