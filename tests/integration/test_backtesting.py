"""Rolling forecasts, explicit cutoffs and evaluation on held-out rows."""

from datetime import date

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import zukunft as zk


@pytest.fixture
def staggered_panel():
    frame = pl.DataFrame(
        {
            "id": [1] * 6 + [2] * 4,
            "t": [0, 1, 2, 3, 4, 5, 2, 3, 4, 5],
            "y": range(10),
        }
    )
    return zk.Panel(frame, keys="id", time="t", target="y", freq="1i")


def test_expanding_folds_start_with_available_history(naive, staggered_panel):
    cv = zk.splits.expanding(h=1, folds=3)

    result = zk.backtest(naive, staggered_panel, cv)

    assert result.select("id", "cutoff", "pred").rows() == [
        (1, 2, 2),
        (1, 3, 3),
        (1, 4, 4),
        (2, 2, 6),
        (2, 3, 7),
        (2, 4, 8),
    ]


@pytest.mark.parametrize("times", [[0, 1, 1, 2, 3, 4], [0, 2, 3, 4]], ids=["duplicate", "gap"])
def test_expanding_folds_require_a_regular_grid(naive, times):
    frame = pl.DataFrame({"id": 1, "t": times, "y": times})
    panel = zk.Panel(frame, keys="id", time="t", target="y", freq="1i")

    with pytest.raises(ValueError, match="regular grid"):
        zk.backtest(naive, panel, zk.splits.expanding(h=1, folds=2))


def test_sliding_folds_skip_the_gap_without_refitting(naive, trend_panel):
    cv = zk.splits.sliding(h=2, folds=2, history=10)

    result = zk.backtest(naive, trend_panel, cv, gap=2, refit=False, where=pl.col("id") == 0)

    assert result.select("step", "pred", "actual").rows() == [
        (3, 22, 25),
        (4, 22, 26),
        (3, 24, 27),
        (4, 24, 28),
    ]


@pytest.fixture
def cutoffs():
    return pl.DataFrame({"id": range(4), "fold": 5, "cutoff": [10, 11, 12, 13]})


def test_custom_cutoffs_mask_each_series_separately(naive, trend_panel, cutoffs):
    result = zk.backtest(naive, trend_panel, cutoffs.lazy(), h=1)

    assert result.select("cutoff", "t", "pred").rows() == [
        (10, 11, 11),
        (11, 12, 24),
        (12, 13, 39),
        (13, 14, 56),
    ]


def test_per_series_cutoffs_require_a_local_model(trend_panel, cutoffs):
    forecaster = zk.Forecaster({"mlp": zk.models.MLP()})

    with pytest.raises(ValueError, match="local"):
        zk.backtest(forecaster, trend_panel, cutoffs, h=2)


def test_masked_dates_have_no_actuals(naive):
    panel = zk.datasets.air_passengers().panel
    history = panel.replace(frame=panel.frame.tail(12))
    november = date(1960, 11, 1)
    forecaster = naive.replace(preprocessing=[zk.preprocessing.mask(november, november)])

    result = zk.backtest(forecaster, history, zk.splits.holdout(2))

    assert result["actual"].to_list() == [None, 432]


def test_where_filters_insample_rows_too(naive, synthetic):
    cv = zk.splits.holdout(2)
    full = zk.backtest(naive, synthetic.panel, cv, insample=True)

    subset = zk.backtest(naive, synthetic.panel, cv, insample=True, where=pl.col("id") == 0)

    assert_frame_equal(subset, full.filter(id=0))


def test_score_by_static_region(naive, trend_panel):
    frame = trend_panel.frame.with_columns(region=pl.col("id") % 2)
    panel = trend_panel.replace(frame=frame, static="region")
    forecasts = zk.backtest(naive, panel, zk.splits.holdout(1))

    scores = zk.evaluate(forecasts.lazy(), zk.metrics.mae(), by="region", panel=panel)

    assert scores.sort("region").collect().rows() == [(0, 2.0), (1, 3.0)]


@pytest.mark.parametrize(
    "cv", [2, pl.DataFrame({"fold": [0], "cutoff": [10]})], ids=["folds", "cutoffs"]
)
def test_backtest_requires_a_horizon(naive, trend_panel, cv):
    with pytest.raises(ValueError, match="h="):
        zk.backtest(naive, trend_panel, cv)


def test_refit_frequency_must_be_positive(naive, trend_panel):
    with pytest.raises(ValueError, match="refit"):
        zk.backtest(naive, trend_panel, 2, h=2, refit=0)


def test_expanding_requires_positive_horizon():
    with pytest.raises(ValueError, match="positive"):
        zk.splits.expanding(0, 3)


def test_holdout_requires_a_target(trend_panel):
    empty = trend_panel.replace(frame=trend_panel.frame.head(0))

    with pytest.raises(ValueError, match="at least one target"):
        zk.splits.holdout(1).cutoffs(empty)


@pytest.fixture
def backtest(naive, trend_panel):
    return zk.backtest(naive, trend_panel, 1, h=2)


def test_pinball_requires_quantile_forecasts(backtest):
    with pytest.raises(ValueError, match="quantile"):
        zk.evaluate(backtest, zk.metrics.pinball())


def test_evaluate_requires_metric_objects(backtest):
    with pytest.raises(TypeError, match="Metric"):
        zk.evaluate(backtest, ["mae"])


def test_unknown_weighting_method(backtest):
    with pytest.raises(ValueError, match="inverse_error"):
        zk.weights(backtest, zk.metrics.mae(), method="median")


def test_override_requires_identifying_columns(backtest):
    with pytest.raises(ValueError, match="identifying columns"):
        zk.override(backtest, pl.DataFrame({"y": [1]}))
