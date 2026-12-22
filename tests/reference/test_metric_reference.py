"""Point, scaled, interval and decision metrics against utilsforecast 0.2.17."""

import numpy as np
import polars as pl
import pytest

import zukunft as zk
from zukunft import metrics as m

# utilsforecast.losses in series order. Exclude zero actuals for MAPE,
# use twice SMAPE and MQLoss for M4 SMAPE and CRPS, and 1 - rmae for skill.
SCORES = [
    (m.mae(), [1.5, 2.25]),
    (m.mse(), [3.5, 6.75]),
    (m.rmse(), [1.8708286933869707, 2.598076211353316]),
    (m.bias(), [-0.5, 0.25]),
    (m.mape(), [0.2619047619047619, 1.0]),
    (m.smape(), [0.2062908496732026, 0.7880952380952381]),
    (m.wape(), [0.2727272727272727, 0.8181818181818182]),
    (m.mase(2), [0.6666666666666666, 1.2857142857142858]),
    (m.rmsse(2), [0.7483314773547883, 1.1920791213585393]),
    (m.coverage(0.1, 0.9), [0.5, 0.5]),
    (m.winkler(0.1, 0.9), [9.5, 14.5]),
    (m.skill("baseline"), [0.5, 0.47058823529411764]),
    (m.pinball(), [0.5666666666666668, 0.8583333333333334]),
    (m.crps(), [1.1333333333333335, 1.7166666666666668]),
    (m.cost(under=3, over=1), [3.5, 4.25]),
]


@pytest.fixture(scope="module")
def scores_by_series():
    # Each series has six training points and four holdouts. Include a joint
    # zero, negative actuals and forecasts exactly on both interval boundaries.
    panel = pl.DataFrame(
        {
            "unique_id": [0] * 10 + [1] * 10,
            "ds": list(range(10)) * 2,
            "y": [2, 3, 4, 2, 6, 6, 0, 5, 7, 10, -1, -4, -1, -5, -4, -2, -1, -4, 4, 2],
        }
    )
    history = zk.Panel(panel, keys="unique_id", time="ds", target="y", freq="1i")
    test = (
        panel.filter(pl.col("ds") > 5)
        .rename({"y": "actual"})
        .with_columns(
            pred=pl.Series([0, 4, 9, 7, -2, -3, 1, 6], dtype=pl.Float64),
            baseline=pl.Series([6, 6, 6, 6, -4, -2, -4, -2], dtype=pl.Float64),
        )
        .with_columns(
            (pl.col("pred") - 1).alias("q0.1"),
            pl.col("pred").alias("q0.5"),
            (pl.col("pred") + 1).alias("q0.9"),
        )
    )
    rows = (
        test.unpivot(
            ["pred", "baseline"],
            index=pl.exclude("pred", "baseline"),
            variable_name="model",
            value_name="forecast",
        )
        .rename({"forecast": "pred"})
        .with_columns(cutoff=pl.lit(5, dtype=pl.Int64))
    )

    result = zk.evaluate(
        rows,
        [score for score, _ in SCORES],
        by=["unique_id", "model"],
        panel=history,
    )
    return result.filter(model="pred").sort("unique_id")


def test_one_score_per_series(scores_by_series) -> None:
    assert scores_by_series["unique_id"].to_list() == [0, 1]


@pytest.mark.parametrize("score, expected", SCORES, ids=[score.name for score, _ in SCORES])
def test_scores_match_utilsforecast(scores_by_series, score, expected) -> None:
    np.testing.assert_allclose(scores_by_series[score.name], expected, rtol=1e-12, atol=0)
