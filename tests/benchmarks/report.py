"""Print Markdown tables from a full pytest-benchmark JSON report."""

import json
import sys
from pathlib import Path

COMPARISONS = {
    "forecast": ("{model} forecast", "StatsForecast"),
    "backtest": ("{model} backtest", "StatsForecast"),
    "lightgbm": ("LightGBM forecast", "MLForecast"),
    "nhits": ("NHITS forecast", "NeuralForecast"),
    "lags": ("Four lags and a rolling mean", "MLForecast"),
    "minimal": ("Ten summary statistics", "tsfresh"),
}
TASKS = {
    "validate": "Validate the panel",
    "mask": "Hide the holdout",
    "featurize": "Build {width} lags",
    "fit": "Fit both models",
    "predict": "Predict with 80% intervals",
    "evaluate": "Score three folds",
}


def format_ms(value):
    return f"{value:.3f}" if abs(value) < 1 else f"{value:,.2f}"


def tables(benchmarks):
    comparisons = {}
    tasks = {}
    for case in benchmarks:
        params = case["params"]
        size = params.get("daily") or params["panel"]
        group = case["group"]
        time = case["stats"]["median"] * 1000
        if group in TASKS:
            task = TASKS[group].format(**params)
            tasks.setdefault(task, {})[size] = format_ms(time)
        else:
            label, library = COMPARISONS[group]
            key = (label.format(**params), library)
            implementation = case["name"].removeprefix("test_").partition("_")[0]
            comparisons.setdefault(size, {}).setdefault(key, {})[implementation] = time

    for size, workloads in sorted(comparisons.items()):
        yield f"### {size:,} series\n"
        yield from comparison_table(workloads)
        yield ""

    yield "## Forecasting tasks\n"
    yield from task_table(tasks)


def comparison_table(workloads):
    yield (
        "| Workload | Compared with | zukunft (ms) | Other (ms) | "
        "Difference (ms) | Change | Speedup |"
    )
    yield "| --- | --- | ---: | ---: | ---: | ---: | ---: |"
    rows = []
    for (workload, library), pair in workloads.items():
        if pair.keys() != {"zukunft", library.lower()}:
            raise ValueError(f"Expected both zukunft and {library} results for {workload}.")
        own, other = pair["zukunft"], pair[library.lower()]
        speedup = other / own
        row = (
            f"| {workload} | {library} | {format_ms(own)} | {format_ms(other)} | "
            f"{format_ms(own - other)} | {own / other - 1:+,.1%} | {speedup:.2f}\u00d7 |"
        )
        rows.append((speedup, row))
    for _, row in sorted(rows, reverse=True):
        yield row


def task_table(tasks):
    sizes = sorted({size for times in tasks.values() for size in times})
    yield "| Task | " + " | ".join(f"{size:,} series (ms)" for size in sizes) + " |"
    yield "| --- |" + " ---: |" * len(sizes)
    for task, times in tasks.items():
        cells = " | ".join(times.get(size, "—") for size in sizes)
        yield f"| {task} | {cells} |"


if __name__ == "__main__":
    report = json.loads(Path(sys.argv[1]).read_text())
    sys.stdout.write("\n".join(tables(report["benchmarks"])) + "\n")
