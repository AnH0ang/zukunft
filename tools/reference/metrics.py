"""Generate score fixtures for the public metrics using utilsforecast."""

from __future__ import annotations

import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import polars as pl
from utilsforecast import losses

DATA = Path(__file__).resolve().parents[2] / "tests/reference/data"
SEED = 109
SEASON = 7
CUTOFF = 41


def metric_inputs() -> pl.DataFrame:
    """Create positive and signed histories and imperfect predictions including ties."""
    rng = np.random.default_rng(SEED)
    parts = []
    for i in range(24):
        t = np.arange(56)
        signal = (i - 6) + np.sin(t * 2 * np.pi / 7) * (1 + i / 5) + 0.01 * t
        actual = signal + rng.normal(size=len(t))
        forecast = signal + rng.normal(size=len(t)) * 0.6
        if i % 4 == 0:
            actual[-1] = 0
            forecast[-1] = 0
        if i % 3 == 0:
            actual[-2] = forecast[-2] + 1
        parts.append(pl.DataFrame({"unique_id": i, "ds": t, "y": actual, "pred": forecast}))
    return pl.concat(parts).with_columns(
        pl.col("y").shift(SEASON).over("unique_id").alias("baseline"),
        (pl.col("pred") - 1).alias("pred-lo-80"),
        (pl.col("pred") + 1).alias("pred-hi-80"),
    )


def main() -> None:
    """Save inputs and independent score vectors in stable series order."""
    panel = metric_inputs()
    train = panel.filter(pl.col("ds") <= CUTOFF).select("unique_id", "ds", "y")
    test = panel.filter(pl.col("ds") > CUTOFF)

    def values(frame: pl.DataFrame) -> pl.Series:
        return frame.sort("unique_id")["pred"]

    expected = {
        key: values(getattr(losses, key)(test, ["pred"]))
        for key in ("mae", "mse", "rmse", "bias", "smape", "wape")
    }
    # zukunft defines MAPE over nonzero actuals. On Polars, utilsforecast
    # substitutes NaN for zero, which would propagate through the whole group.
    expected["mape"] = values(losses.mape(test.filter(pl.col("y") != 0), ["pred"]))
    # The M4 definition divides absolute error by the average magnitude.
    # utilsforecast divides by the sum of magnitudes.
    expected["smape"] = 2 * expected["smape"]
    for key in ("mase", "rmsse"):
        expected[key] = values(
            getattr(losses, key)(test, ["pred"], seasonality=SEASON, train_df=train)
        )
    expected["coverage"] = values(losses.coverage(test, ["pred"], level=80))
    expected["winkler"] = values(losses.winkler_score(test, ["pred"], level=80))
    expected["skill"] = 1 - values(losses.rmae(test, ["pred"], baseline="baseline"))
    levels = np.array([0.1, 0.5, 0.9])
    columns = {"pred": ["pred-lo-80", "pred", "pred-hi-80"]}
    expected["pinball"] = values(losses.mqloss(test, columns, quantiles=levels))
    expected["crps"] = 2 * expected["pinball"]
    # A shortage costing 3 and surplus costing 1 give quantile level 3/4.
    expected["cost"] = 4 * values(losses.quantile_loss(test, {"pred": "pred"}, q=0.75))
    DATA.mkdir(parents=True, exist_ok=True)
    inputs = panel.rename({"pred-lo-80": "q0.1", "pred-hi-80": "q0.9"}).with_columns(
        pl.col("pred").alias("q0.5")
    )
    inputs.write_parquet(DATA / "metrics_inputs.parquet")
    pl.DataFrame({"unique_id": test["unique_id"].unique().sort(), **expected}).write_parquet(
        DATA / "metrics.parquet"
    )
    manifest = {
        "seed": SEED,
        "cutoff": CUTOFF,
        "season": SEASON,
        "versions": {pkg: version(pkg) for pkg in ("utilsforecast", "numpy", "polars")},
    }
    (DATA / "metrics_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
