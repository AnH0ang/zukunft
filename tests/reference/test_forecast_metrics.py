"""Point, interval and scaled forecasting metrics checked against sktime 1.3.0."""

import numpy as np
import polars as pl
import pytest

from zukunft import Panel, evaluate
from zukunft import metrics as m


@pytest.fixture(scope="module")
def forecasts():
    rows = pl.DataFrame(
        {
            "id": [1] * 8,
            "cutoff": [4] * 8,
            "model": ["a"] * 4 + ["b"] * 4,
            "actual": [1, 4, 3, 7, 2, 5, 8, 2],
            "pred": [1, 2, 6, 6, 5, 4, 3, 4],
        }
    )
    return rows.with_columns(
        (pl.col("pred") - 0.5).alias("q0.1"), (pl.col("pred") + 1).alias("q0.9")
    )


# sktime.performance_metrics.forecasting functions with the indicated symmetric
# and square_root options. Interval metrics use an 80% forecasting interval.
POINT_AND_INTERVAL = [
    (m.mdae(), [1.5, 2.5]),
    (m.mdse(), [2.5, 6.5]),
    (m.rmdse(), [1.5811388300841898, 2.5495097567963922]),
    (m.gmae(), [0.00019105036377847756, 2.340347319320716]),
    (m.gmse(), [3.650024149988861e-08, 5.477225575051661]),
    (m.msle(), [0.1479858202046854, 0.358061199364637]),
    (m.rmsle(), [0.3846892514805754, 0.5983821516093516]),
    (m.mdape(), [0.3214285714285714, 0.8125]),
    (m.mdape(symmetric=True), [0.41025641025641024, 0.7619047619047619]),
    (m.mspe(), [0.31760204081632654, 0.92015625]),
    (m.mspe(symmetric=True), [0.22813938198553582, 0.5137418297591457]),
    (m.rmspe(), [0.5635619227878393, 0.9592477521474836]),
    (m.rmspe(symmetric=True), [0.4776393848768502, 0.7167578599214283]),
    (m.mdspe(), [0.13520408163265307, 0.6953125]),
    (m.mdspe(symmetric=True), [0.23405654174884943, 0.5895691609977324]),
    (m.rmdspe(), [0.36770107646382144, 0.8338540040078959]),
    (m.rmdspe(symmetric=True), [0.483793904208031, 0.7678340712665285]),
    (m.maape(), [0.3477357067506046, 0.6310466904595551]),
    (m.interval_width(0.1, 0.9), [1.5, 1.5]),
    (m.constraint_violation(0.1, 0.9), [0.875, 2.0]),
]


def test_point_and_interval_metrics_as_aggregations_and_lazy_scores(forecasts):
    scores = [metric for metric, _ in POINT_AND_INTERVAL]
    grouped = evaluate(forecasts.lazy(), scores).collect()
    standalone = forecasts.filter(model="a").select(metric.expr for metric in scores)
    for metric, expected in POINT_AND_INTERVAL:
        assert metric.direction == "minimize"
        np.testing.assert_allclose(grouped[metric.name], expected, rtol=1e-12, atol=0)
        np.testing.assert_allclose(standalone[metric.name], expected[0], rtol=1e-12, atol=0)


def test_scaled_metrics_match_seasonal_reference_and_obey_cutoff(forecasts):
    # sktime 1.3.0 with sp=1 and y_train=[3, 5, 1, 7, 10].
    history = pl.DataFrame({"id": 1, "t": range(6), "y": [3, 5, 1, 7, 10, 1000]})
    panel = Panel(history.reverse(), keys="id", time="t", target="y", freq="1i")
    scores = [
        (m.mdase(), 3.5, [0.42857142857142855, 0.7142857142857143]),
        (m.msse(), 16.25, [0.2153846153846154, 0.6]),
        (m.mdsse(), 12.5, [0.2, 0.52]),
        (m.rmdsse(), 12.5, [0.4472135954999579, 0.7211102550927979]),
    ]
    renamed = [metric.replace(name=f"{metric.name}_1", season="1i") for metric, _, _ in scores]
    grouped = evaluate(forecasts, renamed, panel=panel)
    for metric, (_, scale, expected) in zip(renamed, scores, strict=True):
        manual = forecasts.with_columns(scale=pl.lit(scale)).group_by("model").agg(metric.expr)
        np.testing.assert_allclose(manual.sort("model")[metric.name], expected, rtol=1e-12)
        np.testing.assert_allclose(grouped[metric.name], expected, rtol=1e-12)


def test_zero_actuals_and_scales():
    rows = pl.DataFrame({"actual": [0, 0], "pred": [0, 2], "scale": [0, 0]})
    excluded = [m.mdape(), m.mspe(), m.rmspe(), m.mdspe(), m.rmdspe(), m.mdase(), m.mdsse()]
    assert rows.select(metric.expr for metric in excluded).row(0) == (None,) * len(excluded)
    included = [m.mdape(symmetric=True), m.mspe(symmetric=True), m.maape()]
    assert evaluate(rows, included, by=None).row(0) == pytest.approx((1, 2, np.pi / 4))


def test_log_scores_clip_negative_values():
    rows = pl.DataFrame({"actual": [-1, 0], "pred": [1, 2]})
    scores = evaluate(rows, [m.msle(), m.rmsle()], by=None)
    assert scores.row(0) == pytest.approx((0.8437009873653918, 0.9185319740571865))


def test_unsigned_counts_allow_negative_differences():
    rows = pl.DataFrame(
        {"actual": [3, 5], "pred": [4, 3], "scale": [1, 1], "q0.1": [2, 1], "q0.9": [4, 4]}
    ).cast(pl.UInt32)
    scores = [m.mdae(), m.mdase(), m.constraint_violation(0.1, 0.9)]
    assert rows.select(metric.expr for metric in scores).row(0) == (1.5, 1.5, 0.5)
