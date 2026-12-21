"""Measure paired M4 accuracy with the reference and torch groups on one CPU thread.

Use `python -m tools.reference.neural`. The two independent training runs per pair
share one immutable cohort. The diagnostics contain no timings. Use the benchmark
suite for warm timings.
"""

from __future__ import annotations

import json
from importlib.metadata import version
from pathlib import Path

import polars as pl
import torch

from benchmarks import engines
from benchmarks.data import accuracy, load

OUT = Path(__file__).resolve().parents[2] / "benchmarks/diagnostics/neural.json"


def compare(dataset: str, sample: int = 128) -> pl.DataFrame:
    torch.set_num_threads(1)
    data = load(dataset, "neural", sample)
    naive = engines.zukunft(data, "SeasonalNaive", "statistical")()
    baseline = accuracy(data, naive)
    records = []
    for model in ("NHITS", "NBEATS", "PatchTST", "TFT"):
        pred = engines.zukunft(data, model, "neural")().sort("unique_id", "ds")
        expected = engines.neuralforecast(data, model, "neural")().sort("unique_id", "ds")
        actual = accuracy(data, pred)
        target = accuracy(data, expected)
        record = dict(
            model=model,
            dataset=dataset,
            sample=data.all["unique_id"].n_unique(),
            season=data.season,
            h=data.h,
            context=2 * data.h,
            updates=100,
            seed=82,
            device="cpu",
            threads=torch.get_num_threads(),
            torch=version("torch"),
            selection="First eligible series in sorted key order",
            training_rows=len(data.train),
            test_rows=len(data.test),
            folds=1,
            windows_per_batch=32,
            series_per_batch=32,
            neuralforecast_num_lr_decays=1 if model in ("PatchTST", "TFT") else 3,
            zukunft=version("zukunft"),
            neuralforecast=version("neuralforecast"),
            max_abs_forecast_difference=(pred["pred"] - expected["pred"]).abs().max(),
        )
        for metric in ("mase", "smape", "owa"):
            record[metric] = actual[metric]
            record[f"reference_{metric}"] = target[metric]
            record[f"seasonal_naive_{metric}"] = baseline[metric]
        candidate, reference = actual["mase"], target["mase"]
        if candidate is None or reference is None or reference <= 0:
            raise ValueError("Both runners must report MASE with a positive reference")
        difference = candidate / reference - 1
        records.append(
            dict(
                record,
                relative_mase_difference=difference,
                within_five_percent=abs(difference) <= 0.05,
            )
        )
    return pl.DataFrame(records)


if __name__ == "__main__":
    torch.set_num_interop_threads(1)
    results = pl.concat([compare(dataset) for dataset in ("m4.hourly", "m4.monthly")])
    OUT.write_text(
        json.dumps(results.to_dicts(), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
