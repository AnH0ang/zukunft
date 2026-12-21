"""Resumable release measurements with equal-size samples after timeouts.

Run from the reference environment with the release extension installed. Each
successful row is saved before starting the next cell. No measurements from
partial runs contribute to a median.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections import defaultdict
from dataclasses import asdict, replace
from datetime import date
from pathlib import Path

from .__main__ import ROOT, execute
from .report import machine, read_results, store, summarize
from .suites import DATASETS, Cell, cells

FALLBACK = (32, 8, 2, 1)
TERMINAL_TIMEOUT = 900


def measure(
    plan: list[Cell], output: Path, timeout: float, *, terminal_timeout: float = TERMINAL_TIMEOUT
) -> None:
    """Save three cold/warm runs per cell, retaining larger successful results."""
    host = machine()
    revision = os.environ.get("GITHUB_SHA")
    if revision:
        host["revision"] = revision
    previous = read_results(output).to_dicts() if output.exists() else []
    results = {}
    for row in previous:
        if (
            row["machine"] != host["machine"]
            or row["python"] != host["python"]
            or row["repeats"] != 3
            or row.get("revision") != revision
            or row.get("timeout_seconds", timeout) != timeout
        ):
            continue
        key = Cell(**{field: row[field] for field in Cell.__dataclass_fields__})
        results[key] = row

    def run(cell: Cell) -> Cell:
        if cell in results:
            return cell
        if cell.sample is None:
            for n in FALLBACK:
                sample = replace(cell, sample=n)
                if sample in results and results[sample]["timed_out"]:
                    return sample
        attempts = [cell.sample, *(n for n in FALLBACK if cell.sample is None or n < cell.sample)]
        for size in attempts:
            candidate = replace(cell, sample=size)
            if candidate in results:
                return candidate
            sys.stderr.write(f"{candidate}\n")
            budget = timeout
            try:
                rows = [execute(candidate, budget) for _ in range(3)]
            except subprocess.TimeoutExpired:
                if cell.suite == "neural" or cell.smoke:
                    raise
                if size != 1:
                    sys.stderr.write(
                        f"Timed out after {timeout:g}s per replicate. Retrying on a smaller sample.\n"
                    )
                    continue
                if terminal_timeout <= timeout:
                    raise
                # One series cannot be split. Restart all three runs at the same limit.
                budget = terminal_timeout
                sys.stderr.write(f"One series exceeded {timeout:g}s. Retrying at {budget:g}s.\n")
                rows = [execute(candidate, budget) for _ in range(3)]
            row = {
                **host,
                **asdict(candidate),
                **summarize(rows),
                "timed_out": size != cell.sample or budget != timeout,
                "sample_timeout_seconds": budget,
                "timeout_seconds": timeout,
            }
            store([row], output)
            results[candidate] = row
            return candidate
        raise RuntimeError(f"No measurement for {cell}")

    groups = defaultdict(list)
    for cell in plan:
        groups[(cell.suite, cell.dataset, cell.model, cell.threads, cell.smoke)].append(cell)
    failed = []
    for group in groups.values():
        finished = []
        for cell in group:
            try:
                finished.append(run(cell))
            except subprocess.SubprocessError as e:
                sys.stderr.write(f"Failed {cell}: {e}\n")
                failed.append(cell)
        # Compare zukunft to each upstream implementation at its largest common size.
        local = next((c for c in finished if c.library == "zukunft"), None)
        if local is None:
            continue
        for other in finished:
            if other.sample == local.sample:
                continue
            try:
                a, b = local, other
                while a.sample != b.sample:
                    size = min(n for n in (a.sample, b.sample) if n is not None)
                    a = run(replace(a, sample=size))
                    b = run(replace(b, sample=size))
            except subprocess.SubprocessError as e:
                sys.stderr.write(f"Failed matching sample for {other}: {e}\n")
                failed.append(other)
    if failed:
        raise RuntimeError(f"{len(failed)} incomplete measurements. Resume with the same command.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=list(DATASETS), action="append")
    parser.add_argument("--dataset", action="append")
    parser.add_argument("--model", action="append")
    parser.add_argument("--library", action="append")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument(
        "--terminal-timeout",
        type=float,
        default=TERMINAL_TIMEOUT,
        help="final limit for a single series after a timeout",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = (
        args.output or ROOT / "benchmarks/results" / f"{date.today()}-{machine()['machine']}.json"
    )
    plan = [
        cell
        for suite in (args.suite or DATASETS)
        for cell in cells(suite, threads=args.threads)
        if (not args.dataset or cell.dataset in args.dataset)
        and (not args.model or cell.model in args.model)
        and (not args.library or cell.library in args.library)
    ]
    if not plan or args.timeout <= 0:
        parser.error("Choose at least one benchmark and a positive timeout")
    measure(plan, output, args.timeout, terminal_timeout=args.terminal_timeout)


if __name__ == "__main__":
    main()
