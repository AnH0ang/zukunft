"""Point, scaled, interval and decision metrics against utilsforecast 0.2.17."""

import numpy as np
import polars as pl
import pytest

from zukunft import Panel, evaluate, metrics

# utilsforecast.losses in series order. Exclude zero actuals for MAPE,
# double SMAPE and MQLoss for M4 SMAPE and CRPS, and use 1 - rmae for skill.
SCORES = [
    (metrics.mae(), [1.5, 2.25]),
    (metrics.mse(), [3.5, 6.75]),
    (metrics.rmse(), [1.8708286933869707, 2.598076211353316]),
    (metrics.bias(), [-0.5, 0.25]),
    (metrics.mape(), [0.2619047619047619, 1.0]),
    (metrics.smape(), [0.2062908496732026, 0.7880952380952381]),
    (metrics.wape(), [0.2727272727272727, 0.8181818181818182]),
    (metrics.mase(2), [0.6666666666666666, 1.2857142857142858]),
    (metrics.rmsse(2), [0.7483314773547883, 1.1920791213585393]),
    (metrics.coverage(0.1, 0.9), [0.5, 0.5]),
    (metrics.winkler(0.1, 0.9), [9.5, 14.5]),
    (metrics.skill("baseline"), [0.5, 0.47058823529411764]),
    (metrics.pinball(), [0.5666666666666668, 0.8583333333333334]),
    (metrics.crps(), [1.1333333333333335, 1.7166666666666668]),
    (metrics.cost(under=3, over=1), [3.5, 4.25]),
]


@pytest.fixture(scope="module")
def observations():
    """Six training points and four holdouts per series, including zero and negative sales."""
    return pl.DataFrame(
        {
            "unique_id": [0] * 10 + [1] * 10,
            "ds": list(range(10)) * 2,
            "y": [2, 3, 4, 2, 6, 6, 0, 5, 7, 10, -1, -4, -1, -5, -4, -2, -1, -4, 4, 2],
        }
    )


@pytest.fixture(scope="module")
def holdout(observations):
    actuals = observations.filter(pl.col("ds") > 5).rename({"y": "actual"})
    pred = pl.Series([0, 4, 9, 7, -2, -3, 1, 6], dtype=pl.Float64)
    baseline = pl.Series([6, 6, 6, 6, -4, -2, -4, -2], dtype=pl.Float64)

    # Some actuals coincide exactly with the lower and upper bounds.
    rows = actuals.with_columns(
        (pred - 1).alias("q0.1"),
        pred.alias("q0.5"),
        (pred + 1).alias("q0.9"),
        cutoff=pl.lit(5, dtype=pl.Int64),
    )
    return pl.concat(
        [
            rows.with_columns(model=pl.lit("pred"), pred=pred),
            rows.with_columns(model=pl.lit("baseline"), pred=baseline),
        ]
    )


@pytest.fixture(scope="module")
def scores(observations, holdout):
    panel = Panel(observations, keys="unique_id", time="ds", target="y", freq="1i")
    result = evaluate(holdout, [m for m, _ in SCORES], by=["unique_id", "model"], panel=panel)
    return result.filter(model="pred").sort("unique_id")


def test_evaluate_keeps_both_series(scores):
    assert scores["unique_id"].to_list() == [0, 1]


@pytest.mark.parametrize("metric, expected", SCORES, ids=[m.name for m, _ in SCORES])
def test_evaluate_matches_utilsforecast(scores, metric, expected):
    np.testing.assert_allclose(scores[metric.name], expected, rtol=1e-12, atol=0)
