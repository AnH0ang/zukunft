"""Isolated benchmarks for fresh suite runs and resumable release measurements.

Run from the reference environment with the release extension installed. Each
successful row is saved before starting the next cell. No measurements from
partial runs contribute to a median.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import defaultdict
from dataclasses import asdict, replace
from datetime import date
from pathlib import Path

from ._worker import ROOT, execute
from .report import machine, read_results, show_results, store, summarize
from .suites import DATASETS, Cell, cells

FALLBACK = (32, 8, 2, 1)
TERMINAL_TIMEOUT = 900


def _attempts(
    cell: Cell, timeout: float, terminal_timeout: float, *, fresh: bool
) -> list[tuple[int | None, float]]:
    """Plan sample sizes and per-replicate budgets in retry order."""
    attempts = [(cell.sample, timeout)]
    if cell.smoke or cell.suite == "neural":
        return attempts
    if fresh:
        # Keep explicit samples fixed. A full panel gets one retry.
        if cell.sample is None:
            attempts.append((FALLBACK[0], timeout))
        return attempts
    attempts.extend((n, timeout) for n in FALLBACK if cell.sample is None or n < cell.sample)
    if terminal_timeout > timeout:
        attempts.append((1, terminal_timeout))
    return attempts


def measure(
    plan: list[Cell],
    output: Path,
    timeout: float,
    *,
    repeats: int = 3,
    fresh: bool = False,
    terminal_timeout: float = TERMINAL_TIMEOUT,
) -> list[dict]:
    """Record isolated replicates, resuming only for the release protocol."""
    host = machine()
    revision = os.environ.get("GITHUB_SHA")
    if revision:
        host["revision"] = revision
    previous = read_results(output).to_dicts() if not fresh and output.exists() else []
    results = {}
    for row in previous:
        if (
            row["machine"] != host["machine"]
            or row["python"] != host["python"]
            or row["repeats"] != repeats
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
        attempts = _attempts(cell, timeout, terminal_timeout, fresh=fresh)
        for size, budget in attempts:
            candidate = replace(cell, sample=size)
            if candidate in results:
                return candidate
            sys.stderr.write(f"{candidate} ({budget:g}s per replicate)\n")
            try:
                rows = [execute(candidate, budget) for _ in range(repeats)]
            except subprocess.TimeoutExpired:
                if (size, budget) == attempts[-1]:
                    raise
                sys.stderr.write("Timed out. Restarting all replicates.\n")
                continue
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
        if fresh:
            continue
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
        message = f"{len(failed)} incomplete measurements."
        if not fresh:
            message += " Resume with the same command."
        raise RuntimeError(message)
    return list(results.values())


def main(argv: list[str] | None = None, *, fresh: bool = False) -> None:
    """Run a fresh suite or collect resumable release measurements."""
    parser = argparse.ArgumentParser(description="Run isolated cold and warm benchmarks.")
    if fresh:
        parser.add_argument("suite", nargs=1, choices=tuple(DATASETS))
        parser.add_argument("--sample", type=int)
        parser.add_argument("--repeats", type=int)
        parser.add_argument("--baseline", type=Path)
    else:
        parser.add_argument("--suite", choices=tuple(DATASETS), action="append")
        parser.add_argument(
            "--terminal-timeout",
            type=float,
            help="final limit for a single series after a timeout",
        )
    parser.add_argument("--dataset", action="append")
    parser.add_argument("--model", action="append")
    parser.add_argument("--library", action="append")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--timeout", type=float, default=1800 if fresh else 120, help="seconds per replicate"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--list", action="store_true", help="list cells without running them")
    parser.set_defaults(sample=None, repeats=3, terminal_timeout=TERMINAL_TIMEOUT)
    args = parser.parse_args(argv)
    if min(args.threads, args.timeout, args.repeats, args.terminal_timeout) <= 0:
        parser.error("threads, timeouts and repeats must be positive")
    if args.sample is not None and args.sample < 1:
        parser.error("sample must be positive")
    # Ad hoc runs allow dataset overrides, including the offline synthetic panel.
    datasets = args.dataset if fresh and args.dataset else [None]
    plan = [
        cell
        for suite in args.suite or DATASETS
        for dataset in datasets
        for cell in cells(suite, threads=args.threads, dataset=dataset, sample=args.sample)
        if (not args.dataset or cell.dataset in args.dataset)
        and (not args.model or cell.model in args.model)
        and (not args.library or cell.library in args.library)
    ]
    if not plan:
        parser.error("no benchmark cells match the selected filters")
    if args.list:
        for cell in plan:
            sys.stdout.write(json.dumps(asdict(cell)) + "\n")
        return
    output = (
        args.output or ROOT / "benchmarks/results" / f"{date.today()}-{machine()['machine']}.json"
    )
    rows = measure(
        plan,
        output,
        args.timeout,
        repeats=args.repeats,
        fresh=fresh,
        terminal_timeout=args.terminal_timeout,
    )
    if fresh:
        show_results(rows, output, args.baseline)


if __name__ == "__main__":
    main()
