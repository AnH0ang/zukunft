"""Generate tabular reference data using MLForecast, without importing zukunft."""

from __future__ import annotations

import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import polars as pl
from lightgbm import LGBMRegressor
from mlforecast import MLForecast
from mlforecast.conformal_prediction import PredictionIntervals
from mlforecast.lag_transforms import ExpandingMean, RollingMean, RollingStd
from mlforecast.target_transforms import Differences, LocalMinMaxScaler, LocalStandardScaler
from sklearn.base import BaseEstimator, RegressorMixin

SEED = 137
H = 7
DATA = Path(__file__).resolve().parents[2] / "tests/reference/data"
PARAMS = dict(
    n_estimators=25, num_leaves=12, verbosity=-1, random_state=SEED, n_jobs=1, force_col_wise=True
)
ID = ["unique_id", "ds"]


def panel() -> pl.DataFrame:
    """Create reproducible signals at different scales and offsets."""
    rng = np.random.default_rng(SEED)
    parts = []
    for i in range(12):
        t = np.arange(80 + i)
        values = (i + 1) * np.sin(2 * np.pi * t / 7) + rng.normal(size=len(t)) + 0.08 * t + 5 * i
        parts.append(pl.DataFrame({"unique_id": i, "ds": t + 100 - len(t), "y": values}))
    return pl.concat(parts).sort(ID)


def estimator() -> LGBMRegressor:
    return LGBMRegressor(**PARAMS)


class LastValue(RegressorMixin, BaseEstimator):
    """Return lag one so calibration errors are identical with or without refitting."""

    def fit(self, X, y):
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        return X[:, 0]


class RecordInputs(RegressorMixin, BaseEstimator):
    """Capture each origin's training matrix and forecasting row order."""

    def fit(self, X, y):
        self.train = X
        self.target = y
        self.n_features_in_ = X.shape[1]
        self.future = []
        return self

    def predict(self, X):
        self.future.append(X.copy())
        # Match the estimator boundary on both sides of recursive feedback.
        return X[:, 1].astype(np.float32)


def benchmark_inputs(df: pl.DataFrame) -> dict:
    """Record all estimator inputs for the M4 daily benchmark feature plan."""
    h = 14
    records = []
    retention = {}
    train = df.with_columns(calendar=(pl.col("ds") % 7).cast(pl.Float64))
    future = (
        train.select("unique_id")
        .unique()
        .sort("unique_id")
        .join(pl.DataFrame({"ds": range(100, 100 + h)}), how="cross")
        .with_columns(calendar=(pl.col("ds") % 7).cast(pl.Float64))
    )
    for mode in ("Recursive", "Direct"):
        fc = MLForecast(
            models={"model": RecordInputs()},
            freq=1,
            lags=[1, 2],
            lag_transforms={1: [RollingMean(7)]},
        )
        fc.fit(
            train,
            static_features=[],
            max_horizon=h if mode == "Direct" else None,
            as_numpy=True,
        )
        fc.predict(h=h, X_df=future)
        retention[mode] = fc.ts.keep_last_n
        fitted = fc.models_["model"]
        learners = [fitted[k] for k in range(h)] if mode == "Direct" else [fitted]
        for i, learner in enumerate(learners, 1):
            records.append(
                dict(
                    mode=mode,
                    step=i,
                    train=learner.train.astype(np.float32).tolist(),
                    target=learner.target.tolist(),
                    future=np.concatenate(learner.future).astype(np.float32).tolist(),
                )
            )
    pl.DataFrame(records).write_parquet(DATA / "mlforecast_inputs.parquet")
    return {"h": h, "keep_last_n": retention["Recursive"]}


def conformal(df: pl.DataFrame) -> dict:
    """Measure MLForecast intervals and retain the underlying out-of-fold errors."""
    windows, h, levels = 10, 4, [60, 80]
    fc = MLForecast(models={"pred": LastValue()}, freq=1, lags=[1])
    opts = {"static_features": [], "as_numpy": True}
    cv = fc.cross_validation(df, n_windows=windows, h=h, refit=False, **opts)
    cv.select(*ID, "cutoff", (pl.col("y") - pl.col("pred")).alias("error")).sort(ID).write_parquet(
        DATA / "mlforecast_residuals.parquet"
    )
    intervals = []
    for method in ("distribution", "error"):
        config = PredictionIntervals(n_windows=windows, h=h, method=f"conformal_{method}")
        fc.fit(df, prediction_intervals=config, **opts)
        intervals.append(fc.predict(h=h, level=levels).with_columns(method=pl.lit(method)))
    pl.concat(intervals).sort(*ID, "method").write_parquet(DATA / "mlforecast_conformal.parquet")
    return {"windows": windows, "h": h, "levels": levels}


def main() -> None:
    """Write lagged, rolling, expanding and transformed values plus predictions."""
    DATA.mkdir(parents=True, exist_ok=True)
    df = panel()
    transforms = {1: [ExpandingMean(), RollingMean(7), RollingStd(7)]}
    fc = MLForecast(models=[estimator()], freq=1, lags=[1, 7], lag_transforms=transforms)
    features = fc.preprocess(df, dropna=False).sort(ID)
    for name, transform in [
        ("standard", LocalStandardScaler()),
        ("minmax", LocalMinMaxScaler()),
        ("diff", Differences([7])),
    ]:
        scaler = MLForecast(models=[estimator()], freq=1, lags=[1], target_transforms=[transform])
        target = scaler.preprocess(df, dropna=False).select(*ID, pl.col("y").alias(name))
        features = features.join(target, on=ID, how="left")
    features.sort(ID).write_parquet(DATA / "mlforecast_features.parquet")
    records = []
    # MLForecast indexes direct features at the first forecast timestamp.
    # A lag-one feature anchored there is the same input as a clamped lag
    # at each horizon. A lag-seven feature would have different semantics.
    for model, lags, max_horizon in [("Recursive", [1, 7], None), ("Direct", [1], H)]:
        runner = MLForecast(
            models={"pred": estimator()}, freq=1, lags=lags, lag_transforms=transforms
        )
        runner.fit(df, static_features=[], max_horizon=max_horizon, as_numpy=True)
        records.append(runner.predict(h=H).with_columns(model=pl.lit(model)))
    pl.concat(records).sort(*ID, "model").write_parquet(DATA / "mlforecast_predictions.parquet")
    manifest = {
        "seed": SEED,
        "h": H,
        "series": df["unique_id"].n_unique(),
        "params": PARAMS,
        "benchmark": benchmark_inputs(df),
        "conformal": conformal(df),
        "versions": {
            pkg: version(pkg)
            for pkg in ("mlforecast", "lightgbm", "coreforecast", "numpy", "polars")
        },
    }
    (DATA / "mlforecast_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
