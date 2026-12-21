"""Measure differences on the advanced models outside the default test run.

Run after tools/reference/generate.py with the reference dependencies installed.
Each case uses a six-point holdout from the input fixture, separate from the
competition holdout used for the formal benchmark.
"""

from __future__ import annotations

import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import polars as pl
from statsforecast import models
from statsforecast.mfles import default_configs

import zukunft as zk

ROOT = Path(__file__).resolve().parents[2]
H = 6
SEED = 82
PERIODS = {
    "yearly": 1,
    "quarterly": 4,
    "monthly": 12,
    "weekly": 1,
    "daily": 1,
    "other": 1,
    "hourly": 24,
}
FAMILIES = (
    "Holt",
    "HoltWinters",
    "AutoETS",
    "AutoARIMA",
    "Theta",
    "AutoTheta",
    "AutoCES",
    "MSTL",
    "MFLES",
    "AutoMFLES",
    "TBATS",
    "AutoTBATS",
    "GARCH",
    "ARCH",
)


def _aicc(fit: dict, n: int) -> float:
    k = round(fit["aic"] / 2 + fit["loglik"])
    return fit["aic"] + 2 * k * (k + 1) / (n - k - 1)


def _selection(name: str, fit: dict, ref: dict, n: int, season: int) -> dict:
    """Compare like-for-like model descriptions and selection objectives."""
    selected = fit["selected"]
    expected = criterion = value = score = None
    if name == "AutoARIMA":

        def label(order, constant):
            p, d, q, sp, sd, sq = order
            return f"ARIMA({p},{d},{q})({sp},{sd},{sq})[{season}],constant={constant}"

        p, d, q, sp, sd, sq = order = list(map(int, fit["levels"][:6]))
        selected = label(order, len(fit["params"]) > p + q + sp + sq)
        expected = label(
            [ref["arma"][i] for i in [0, 5, 1, 2, 6, 3]],
            bool(ref["coef"].keys() & {"drift", "intercept"}),
        )
        criterion, value, score = "AICc", _aicc(fit, n - d - sd * season), ref["aicc"]
    elif name in ("AutoETS", "AutoCES", "Holt", "HoltWinters", "MSTL"):
        expected = ref.get("seasontype", ref.get("method"))
        criterion, value, score = "AICc", _aicc(fit, n), ref["aicc"]
    elif name in ("Theta", "AutoTheta"):
        expected = ref["modeltype"]
        criterion, value, score = "MSE", fit["levels"][4], ref["mse"]
    elif name in ("TBATS", "AutoTBATS"):
        desc = ref["description"]
        expected = (
            (
                f"TBATS(boxcox={desc['use_boxcox']},trend={desc['use_trend']},"
                f"damped={desc['use_damped_trend']},arma=({ref['p']},{ref['q']}))"
            )
            .replace("True", "true")
            .replace("False", "false")
        )
        criterion, value, score = "AIC", fit["aic"], ref["aic"]
    elif name == "AutoMFLES":
        scores = ref["model"].metrics
        best = int(np.argmin(scores))
        cfg = default_configs(season)[best]
        ma = cfg["ma"] if cfg["ma"] is not None else "default"
        expected = (
            f"weighted={int(cfg['seasonality_weights'])},smooth={int(cfg['smoother'])},"
            f"ma={ma},seasonal={int(cfg['seasonal_period'] is not None)}"
        )
        criterion, value, score = "sMAPE", fit["params"][0], scores[best]
    return {
        "selected": selected,
        "reference_selection": expected,
        "selection_match": selected == expected if expected is not None else None,
        "criterion": criterion,
        "criterion_value": value,
        "reference_criterion": score,
    }


def _error(pred: np.ndarray, expected: np.ndarray) -> float:
    """Keep the original display floor. Pass/fail checks use a zero absolute tolerance."""
    return float(np.max(np.abs(pred - expected) / np.maximum(np.abs(expected), 1e-8)))


def comparison(name: str, series: str, values: np.ndarray) -> dict:
    """Compare fitted configurations and six-step forecasts on identical inputs."""
    season = PERIODS[series.split("_")[1]]
    y = values[:-H]
    target = values[-H:]
    history = pl.DataFrame({"y": y}).with_row_index("t").with_columns(id=pl.lit(series))
    future = pl.DataFrame({"t": range(len(y), len(values))}).with_columns(id=pl.lit(series))
    model = getattr(zk.models, name)(season=season)
    state = model.fit_frame(history, ["id"], "t", "y")
    fit = state.row(0, named=True)
    intervals = name not in ("MFLES", "AutoMFLES")
    forecasts = model.predict_frame(state, future, ["id"], "t", [0.1, 0.9] if intervals else None)
    pred = forecasts["pred"].to_numpy()
    kwargs = {} if name in ("ARCH", "GARCH") else {"season_length": season}
    if name == "AutoMFLES":
        kwargs["test_size"] = H
    np.random.seed(SEED)
    ref = getattr(models, name)(**kwargs).fit(y)
    result = ref.predict(h=H, level=[80]) if intervals else ref.predict(h=H)
    expected = np.asarray(result["mean"])
    config = ref.trend_forecaster.model_ if name == "MSTL" else ref.model_
    bounds = {}
    if intervals:
        errors = []
        matches = []
        for col, key, level in [("q10", "q0.1", "lo-80"), ("q90", "q0.9", "hi-80")]:
            actual = forecasts[key].to_numpy()
            reference = np.asarray(result[level])
            errors.append(_error(actual, reference))
            matches.append(np.allclose(actual, reference, rtol=1e-3, atol=0))
            bounds[col] = actual.tolist()
            bounds[f"reference_{col}"] = reference.tolist()
        bounds["max_interval_relative_error"] = max(errors)
        bounds["interval_match"] = all(matches)
    scale = np.mean(np.abs(y[season:] - y[:-season]))
    return {
        "model": name,
        "series": series,
        "season": season,
        "train": len(y),
        "h": H,
        "zukunft": zk.__version__,
        "statsforecast": version("statsforecast"),
        **_selection(name, fit, config, len(y), season),
        "loglik": fit["loglik"],
        "reference_loglik": config.get("loglik"),
        "aic": fit["aic"],
        "reference_aic": config.get("aic"),
        "pred": pred.tolist(),
        "reference": expected.tolist(),
        "mase": np.abs(pred - target).mean() / scale if scale else None,
        "reference_mase": np.abs(expected - target).mean() / scale if scale else None,
        "max_relative_error": _error(pred, expected),
        "forecast_match": np.allclose(pred, expected, rtol=1e-3, atol=0),
        **bounds,
    }


def main() -> None:
    fixtures = pl.read_parquet(ROOT / "tests/reference/data/statistical.parquet")
    cases = fixtures.filter(
        (pl.col("model") == "Naive")
        & pl.col("series").str.starts_with("m")
        & (pl.col("y").list.len() >= 32)
    ).select("series", "y")
    rows = []
    for name in FAMILIES:
        for series, values in cases.iter_rows():
            season = PERIODS[series.split("_")[1]]
            if name in ("HoltWinters", "MSTL", "TBATS", "AutoTBATS") and season == 1:
                continue
            rows.append(comparison(name, series, np.asarray(values)))
    out = ROOT / "benchmarks/diagnostics/statistical.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    records = pl.DataFrame(rows, infer_schema_length=None).to_dicts()
    out.write_text(json.dumps(records, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
