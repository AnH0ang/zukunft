"""StatsForecast 2.1.1 Fourier state forecasts and model selection."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from zukunft import models

DATA = Path(__file__).with_name("data")


@pytest.mark.parametrize("model", ["TBATS", "AutoTBATS"])
def test_tbats(model: str) -> None:
    data = pl.read_parquet(DATA / "tbats.parquet").filter(model=model)
    assert data.height == 71 and "unsupported" not in data
    actual = {"m3": [], "m4": []}
    expected = {"m3": [], "m4": []}
    selections = []
    for row in data.iter_rows(named=True):
        history = pl.DataFrame({"y": row["y"]}).with_row_index("t").with_columns(id=pl.lit(1))
        spec = getattr(models, model)(season=row["period"])
        state = spec.fit_frame(history, ["id"], "t", "y")
        future = pl.DataFrame({"t": range(row["h"])}).with_columns(id=pl.lit(1))
        result = spec.predict_frame(state, future, ["id"], "t", [0.1, 0.9])
        for col, ref in [("pred", "pred"), ("q0.1", "lower"), ("q0.9", "upper")]:
            np.testing.assert_allclose(result[col], row[ref], rtol=1e-3, err_msg=row["series"])
        if model == "TBATS":
            components = spec.predict_frame(state, future, ["id"], "t", [], components=True)
            # Components subtract two inverse transforms. Near zero, roundoff
            # is measured in ulps of the two operands, even on billion-scale data.
            roundoff = 32 * np.spacing(np.max(np.abs(row["pred"])))
            np.testing.assert_allclose(
                components["seasonal"],
                row["seasonal"],
                rtol=1e-3,
                atol=roundoff,
                err_msg=row["series"],
            )
        if model == "AutoTBATS":
            selected = [bool(x) for x in state["levels"][0][:4]]
            match = selected == [
                row[k] for k in ("use_boxcox", "use_trend", "use_damped_trend", "use_arma_errors")
            ]
            match = match and f"arma=({row['p']},{row['q']})" in state["selected"][0]
            selections.append(match)
            if not match:
                assert state["aic"][0] <= row["aic"], row["series"]
            dataset = row["series"].partition("_")[0]
            if row["target"] and dataset in actual:
                y = np.array(row["y"])
                scale = np.abs(y[row["period"] :] - y[: -row["period"]]).mean()
                target = np.array(row["target"])
                actual[dataset].append(np.abs(target - result["pred"].to_numpy()).mean() / scale)
                expected[dataset].append(np.abs(target - row["pred"]).mean() / scale)
    if model == "AutoTBATS":
        assert np.mean(selections) >= 0.95
        for dataset in actual:
            np.testing.assert_allclose(
                np.mean(actual[dataset]), np.mean(expected[dataset]), rtol=0.01, err_msg=dataset
            )
