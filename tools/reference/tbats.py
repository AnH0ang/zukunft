"""Generate TBATS states and output from independently fitted StatsForecast models."""

import warnings
from pathlib import Path

import numpy as np
import polars as pl
from advanced import competitions
from scipy.special import inv_boxcox
from statsforecast import models

DATA = Path(__file__).resolve().parents[2] / "tests/reference/data"


def components(state: dict, horizon: int) -> list[float]:
    """Project the seasonal coordinates separately on the original scale."""
    weights = state["w_transpose"][0]
    level = 1 + int(state["description"]["use_trend"])
    k = int(state["k_vector"][0])
    x = state["x"][-1]
    result = []
    for _ in range(horizon):
        trend = weights.copy()
        trend[level : level + k] = 0.0
        both = np.array([weights @ x, trend @ x])
        if state["BoxCox_lambda"] is not None:
            output = inv_boxcox(both, state["BoxCox_lambda"])
            both = np.where(np.isnan(output), both, output)
        result.append(float(both[0] - both[1]))
        x = state["F"] @ x
    return result


def main() -> None:
    table = pl.read_parquet(DATA / "statistical.parquet").filter(pl.col("model") == "Naive")
    panel = {name: np.asarray(values) for name, values in table.select("series", "y").iter_rows()}
    holdouts = competitions(panel)
    # This shorter monthly fit puts the lower interval outside the Box-Cox domain.
    monthly = panel["m3_monthly_T1"]
    panel["boxcox_boundary"] = monthly[:-6]
    holdouts["boxcox_boundary"] = (12, monthly[-6:])
    rows = []
    for name in ("TBATS", "AutoTBATS"):
        for series, y in panel.items():
            period, test = holdouts.get(series, (4, None))
            horizon = 8 if test is None else len(test)
            row = dict(
                model=name,
                series=series,
                period=period,
                y=y.tolist(),
                h=horizon,
                target=None if test is None else test.tolist(),
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    ref = getattr(models, name)(season_length=period).fit(y)
                    result = ref.predict(horizon, level=[80])
                    s = ref.model_
                    if not np.isfinite(result["mean"]).all():
                        raise ValueError("nonfinite reference forecast")
                    row.update(
                        seasonal=components(s, horizon),
                        pred=result["mean"].tolist(),
                        lower=result["lo-80"].tolist(),
                        upper=result["hi-80"].tolist(),
                        fitted=ref.predict_in_sample()["fitted"].tolist(),
                        k=s["k_vector"].tolist(),
                        aic=s["aic"],
                        params=s["optim_params"].tolist(),
                        seed=s["seed_states"].tolist(),
                        p=int(s["p"]),
                        q=int(s["q"]),
                        **s["description"],
                    )
                except Exception as e:
                    row["unsupported"] = str(e)
            rows.append(row)
        pl.DataFrame(rows, infer_schema_length=None).write_parquet(DATA / "tbats.parquet")


if __name__ == "__main__":
    main()
