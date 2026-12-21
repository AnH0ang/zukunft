"""Generate statistical golden vectors outside the core test environment.

Run with `uv run --group reference python tools/reference/generate.py`.
"""

from __future__ import annotations

import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import polars as pl
from advanced import advanced, mstl
from orders import automatic, joint_regression, seasonal_orders
from statsforecast import models
from statsmodels.tsa.arima.model import ARIMA

from zukunft import datasets

SEED = 82
HORIZON = 8
DATA = Path(__file__).resolve().parents[2] / "tests/reference/data"


def series() -> dict[str, np.ndarray]:
    """Create reproducible regular, degenerate, ragged and intermittent series."""
    rng = np.random.default_rng(SEED)
    values = {
        "constant": np.full(16, 7.0),
        "zero": np.zeros(24),
        "single_spike": np.r_[np.zeros(7), 10.0, np.zeros(16)],
        "negative": -np.arange(1.0, 25.0),
        "large": 1e9 + np.arange(20.0),
        "short": np.array([2.0, 1.0, 3.0, 7.0, 6.0]),
        "intermittent": np.array([0.0, 0.0, 4.0, 0.0, 2.0, 0.0, 0.0, 7.0, 0.0, 1.0]),
    }
    for i in range(53):
        n = 20 + i
        t = np.arange(n)
        if i % 2 == 0:
            values[f"sales_{i}"] = np.round(
                100.0 + 0.5 * t + 3.0 * np.cos(t * np.pi / 2) + rng.normal(size=n), 4
            )
        else:
            values[f"demand_{i}"] = rng.poisson(0.7, size=n).astype(float)
    for collection, groups in {
        "m3": ("yearly", "quarterly", "monthly", "other"),
        "m4": ("yearly", "quarterly", "monthly", "weekly", "daily", "hourly"),
    }.items():
        for group in groups:
            data = getattr(datasets, collection)(group)
            train = data.train.frame
            key = train.select("id").head(1).collect().item()
            sample = (
                train.filter(pl.col("id") == key)
                .sort("time")
                .select(pl.col("y").drop_nulls().tail(72))
                .collect()
            )
            values[f"{collection}_{group}_{key}"] = sample["y"].to_numpy()
    return values


def fixed_orders() -> None:
    """Capture Gaussian likelihoods and regression estimates from two ARIMA libraries."""
    rng = np.random.default_rng(42)
    x = rng.normal(size=72)
    y = 10.0 + np.arange(72) * 0.04 + 2.0 * x + rng.normal(size=72)
    records = []
    for order in [(0, 0, 0), (0, 1, 0), (1, 0, 0), (1, 1, 1)]:
        for use_regressor in (False, True):
            regressors = x[:, None] if use_regressor else None
            future = x[:HORIZON, None] if use_regressor else None
            identity = {
                "order": list(order),
                "known": use_regressor,
                "y": y.tolist(),
                "x": x.tolist(),
            }
            fit = ARIMA(y, exog=regressors, order=order).fit()
            params = dict(zip(fit.param_names, fit.params))
            result = fit.get_forecast(HORIZON, exog=future)
            bounds = np.asarray(result.conf_int(alpha=0.2))
            records.append(
                {
                    **identity,
                    "source": "statsmodels",
                    "method": "ml",
                    "params": [params[k] for k in ("ar.L1", "ma.L1", "const") if k in params],
                    "coefficients": [params["x1"]] if use_regressor else [],
                    "loglik": fit.llf,
                    "aic": fit.aic,
                    "pred": result.predicted_mean.tolist(),
                    "lower": bounds[:, 0].tolist(),
                    "upper": bounds[:, 1].tolist(),
                }
            )
            sf = models.ARIMA(order=order, include_mean=order[1] == 0).fit(y, X=regressors)
            coef = sf.model_["coef"]
            native = sf.predict(h=HORIZON, X=future, level=[80])
            records.append(
                {
                    **identity,
                    "source": "statsforecast",
                    "method": "css-ml",
                    "params": [v for k, v in coef.items() if not k.startswith("ex_")],
                    "coefficients": [coef["ex_1"]] if use_regressor else [],
                    "loglik": sf.model_["loglik"],
                    "aic": sf.model_["aic"],
                    "pred": native["mean"].tolist(),
                    "lower": native["lo-80"].tolist(),
                    "upper": native["hi-80"].tolist(),
                }
            )
    pl.DataFrame(records).write_parquet(DATA / "arima.parquet")


def main() -> None:
    """Save inputs, fitted values, coefficients and forecasts to one Parquet file."""
    models_to_run = {
        "Naive": models.Naive(),
        "SeasonalNaive": models.SeasonalNaive(season_length=4),
        "RandomWalkWithDrift": models.RandomWalkWithDrift(),
        "HistoricAverage": models.HistoricAverage(),
        "WindowAverage": models.WindowAverage(window_size=3),
        "SeasonalWindowAverage": models.SeasonalWindowAverage(season_length=4, window_size=2),
        "SimpleExponentialSmoothing": models.SimpleExponentialSmoothing(alpha=0.4),
        "SeasonalExponentialSmoothing": models.SeasonalExponentialSmoothing(
            season_length=4, alpha=0.4
        ),
        "SESOptimized": models.SimpleExponentialSmoothingOptimized(),
        "SeasonalSESOptimized": models.SeasonalExponentialSmoothingOptimized(season_length=4),
        "Croston": models.CrostonClassic(),
        "CrostonSBA": models.CrostonSBA(),
        "CrostonOptimized": models.CrostonOptimized(),
        "TSB": models.TSB(alpha_d=0.2, alpha_p=0.4),
        "ADIDA": models.ADIDA(),
        "IMAPA": models.IMAPA(),
    }
    panel = series()
    records = []
    for name, model in models_to_run.items():
        for key, y in panel.items():
            if (name.startswith("Croston") or name in {"TSB", "ADIDA", "IMAPA"}) and y.min() < 0:
                continue
            if name == "SeasonalWindowAverage" and len(y) < 8:
                continue
            levels = (
                {"level": [80]}
                if name in {"SeasonalNaive", "Naive", "HistoricAverage", "RandomWalkWithDrift"}
                and len(y) > 4
                else {}
            )
            response = model.forecast(y=y, h=HORIZON, fitted="Window" not in name, **levels)
            records.append(
                {
                    "series": key,
                    "model": name,
                    "y": y.tolist(),
                    "pred": response["mean"].tolist(),
                    "lower": response["lo-80"].tolist() if levels else None,
                    "upper": response["hi-80"].tolist() if levels else None,
                    "fitted": response["fitted"].tolist() if "fitted" in response else None,
                    "alpha": np.atleast_1d(response["alpha"]).tolist()
                    if "alpha" in response
                    else None,
                }
            )
    DATA.mkdir(parents=True, exist_ok=True)
    table = pl.DataFrame(records, infer_schema_length=None)
    table.write_parquet(DATA / "statistical.parquet")
    fixed_orders()
    advanced(panel)
    mstl(panel)
    automatic(panel)
    seasonal_orders()
    joint_regression()
    manifest = {
        "seed": SEED,
        "h": HORIZON,
        "series": len(panel),
        "arima_seed": 42,
        "volatility_path_seed": 1,
        "neural_tensor_seed": 82,
        "versions": {
            pkg: version(pkg)
            for pkg in ("statsforecast", "statsmodels", "numpy", "polars", "scipy")
        },
    }
    (DATA / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
