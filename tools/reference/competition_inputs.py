"""Rebuild the small statistical input panel from checksum-pinned competition files."""

import json
from pathlib import Path

import polars as pl

from zukunft import datasets
from zukunft.datasets.sources import SOURCES

PATH = Path(__file__).resolve().parents[2] / "tests/reference/data/competition_inputs.json"


def main() -> None:
    samples = {}
    for collection, groups in {
        "m3": ("yearly", "quarterly", "monthly", "other"),
        "m4": ("yearly", "quarterly", "monthly", "weekly", "daily", "hourly"),
    }.items():
        for group in groups:
            data = getattr(datasets, collection)(group)
            train = data.train.frame
            key = train.select("id").head(1).collect().item()
            history = (
                train.filter(pl.col("id") == key)
                .sort("time")
                .select(pl.col("y").drop_nulls().tail(72))
                .collect()
            )
            test = data.test.filter(pl.col("id") == key).sort("time")["y"]
            if len(test) != data.h:
                raise ValueError(f"{key} expected {data.h} observations in the holdout")
            name = f"{collection}_{group}"
            samples[f"{name}_{key}"] = {
                "sha256": SOURCES[name][1],
                "season": data.season,
                "train": history["y"].to_list(),
                "test": test.to_list(),
            }
    PATH.write_text(json.dumps(samples, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
