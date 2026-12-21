"""Check release benchmark coverage, timing and accuracy thresholds."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import polars as pl

from .report import KEYS, read_results
from .suites import DATASETS, TABULAR, Cell, cells

ID = ["suite", "dataset", "model", "threads", "smoke", "library"]
MATCH = [k for k in KEYS if k != "library"]


def paired(data: pl.DataFrame) -> pl.DataFrame:
    """Compare the largest common series set for each engine and experiment."""
    local = data.filter(library="zukunft").select(*MATCH, "total", "mase")
    reference = data.filter(pl.col("library") != "zukunft").select(
        *MATCH, "library", reference_total="total", reference_mase="mase"
    )
    return (
        reference.join(local, on=MATCH, validate="m:1")
        .sort("series", descending=True)
        .unique(["machine", *ID], keep="first", maintain_order=True)
        .sort(ID)
    )


def timing_gate(suite: str, dataset: str, model: str, library: str) -> bool:
    """Return whether the release check compares warm runtimes for this case."""
    if suite == "statistical" and dataset == "m4.monthly":
        return library == "statsforecast"
    return (
        dataset == "m4.daily"
        and library == "mlforecast"
        and (
            (suite == "features" and model == "lags") or (suite == "backtest" and model in TABULAR)
        )
    )


def violations(data: pl.DataFrame, plan: list[Cell]) -> list[str]:
    """Report all absent, incompatible or failing measurements without averaging across cells."""
    problems = []
    if data.select("machine", "python").unique().height != 1:
        problems.append("expected one benchmark machine and Python version")
    if "revision" in data and data["revision"].n_unique() != 1:
        problems.append("measurements from different revisions")
    if data.select(KEYS).is_duplicated().any():
        return [*problems, "duplicate measurements for one experiment"]
    native = "pytest_benchmark" in data
    done = set(data.select(ID).iter_rows())
    comparisons = paired(data)
    matched = set(comparisons.select(ID).iter_rows())
    planned = {tuple(getattr(c, k) for k in ID): c for c in plan}
    for key, cell in planned.items():
        if key not in done:
            problems.append(f"missing {key}")
        elif cell.library != "zukunft" and key not in matched:
            problems.append(f"no matched series set for {key}")
    for row in data.iter_rows(named=True):
        label = f"{row['dataset']} {row['suite']} {row['model']} {row['library']}"
        expected = planned.get(tuple(row[k] for k in ID))
        if native and expected and row["sample"] != expected.sample:
            problems.append(f"{label} needs the planned sample {expected.sample or 'full'}")
        repeats = expected.rounds if native and expected else 3
        if row["repeats"] != repeats:
            problems.append(f"{label} needs {repeats} repeats")
        if row["suite"] == "neural" and not row["smoke"] and row["series"] != 128:
            problems.append(f"{label} needs the fixed 128 series sample")
        measures = ["total"]
        if not native:
            measures += ["cold_fit", "cold_predict", "fit", "predict", "peak_mb"]
        if row["suite"] != "features":
            measures += ["mase", "smape"]
            if row["dataset"].startswith("m4."):
                measures.append("owa")
        for field in measures:
            value = row.get(field)
            if value is None or not math.isfinite(value) or value < 0:
                problems.append(f"{label} invalid {field}")
    for row in comparisons.iter_rows(named=True):
        suite, dataset, model, _, _, library = (row[k] for k in ID)
        label = f"{dataset} {suite} {model} ({row['series']} series)"
        if timing_gate(suite, dataset, model, library):
            if row["total"] > row["reference_total"]:
                problems.append(
                    f"{label} slower than {library}: {row['total']:.6g} > {row['reference_total']:.6g}"
                )
        if suite == "neural" and row["mase"] is not None and row["reference_mase"] is not None:
            if not math.isclose(
                row["mase"],
                row["reference_mase"],
                rel_tol=0.0,
                abs_tol=0.05 * row["reference_mase"] + 1e-15,
            ):
                problems.append(f"{label} MASE outside 5% of {library}")
    return problems


def smoke_comparison(smoke: pl.DataFrame, prior: pl.DataFrame) -> pl.DataFrame:
    """Apply the published same-machine budget to stored release reports."""
    return smoke.join(
        prior.select(*KEYS, previous="total"), on=KEYS, how="left", validate="m:1"
    ).with_columns(within_budget=pl.col("total") <= 1.2 * pl.col("previous"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    data = read_results(args.path)
    plan = [cell for suite in DATASETS for cell in cells(suite)]
    problems = violations(data, plan)
    baseline = args.baseline or (Path(__file__).parent / "baselines" / f"{data['machine'][0]}.json")
    if not baseline.exists():
        problems.append(f"missing smoke baseline {baseline}")
    else:
        smoke = data.filter(pl.col("smoke"))
        prior = read_results(baseline)
        compared = smoke_comparison(smoke, prior)
        if compared["previous"].null_count():
            problems.append("unmatched smoke baseline")
        for row in compared.filter(~pl.col("within_budget")).iter_rows(named=True):
            problems.append(f"smoke regression >20% for {row['suite']} {row['model']}")
    if problems:
        raise SystemExit("\n".join(problems))
    sys.stdout.write(
        f"Passed all {len(plan)} cells, including {paired(data).height} matched comparisons.\n"
    )


if __name__ == "__main__":
    main()
