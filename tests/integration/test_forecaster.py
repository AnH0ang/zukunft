"""Fitting and predicting on panels with different amounts of history."""

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import zukunft as zk


@pytest.fixture
def short_history(trend_panel):
    history = trend_panel.frame.filter((pl.col("id") != 1) | (pl.col("t") >= 15))
    return trend_panel.replace(frame=history)


@pytest.fixture
def fitted_fallback(naive, short_history):
    forecaster = naive.replace(min_history=20, fallback=zk.models.Constant(0))
    return forecaster.fit(short_history, h=1)


def test_fallback_only_replaces_the_short_series(fitted_fallback):
    result = fitted_fallback.predict()

    assert result.select("id", "pred").rows() == [(0, 28), (1, 0), (2, 84), (3, 112)]


@pytest.mark.parametrize("series, expected", [(0, 28), (1, 0)], ids=["regular", "fallback"])
def test_selection_uses_the_matching_fit(fitted_fallback, series, expected):
    result = fitted_fallback.predict(where=pl.col("id") == series)

    assert result.select("id", "pred").rows() == [(series, expected)]


def test_sampling_a_subset_omits_unused_fallback(fitted_fallback, trend_panel):
    subset = trend_panel.replace(frame=trend_panel.frame.filter(id=0))

    samples = fitted_fallback.sample(2, data=subset)

    assert samples["id"].to_list() == [0, 0]


def test_empty_selection_preserves_interval_schema(naive, synthetic):
    fit = naive.fit(synthetic.train, 2, zk.interval(0.8))

    result = fit.predict(where=pl.lit(False))

    assert_frame_equal(result, fit.predict().clear())


def test_empty_forecast_has_point_schema(naive, synthetic):
    fitted = naive.fit(synthetic.train, 2, zk.interval(0.8))

    result = naive.forecast(synthetic.train, 2, where=pl.lit(False))

    assert_frame_equal(result, fitted.predict(quantiles=[]).clear())


def test_skipped_models_preserve_the_forecast_schema(synthetic):
    forecaster = zk.Forecaster(
        {
            "last": zk.models.Naive(),
            "weekly": zk.models.SeasonalNaive(season=7),
            "blend": zk.models.Ensemble("last", "weekly"),
        }
    )
    quantiles = zk.interval(0.8)
    expected = forecaster.forecast(synthetic.train, 2, quantiles).clear()

    skipped = forecaster.replace(min_history=200).fit(synthetic.train, 2, quantiles)

    assert_frame_equal(skipped.predict(), expected)
    assert set(skipped.report()["status"]) == {"skipped"}
    assert skipped.sample(3).is_empty()


def test_masked_outlier_does_not_contribute_to_average():
    frame = pl.DataFrame({"id": 1, "t": [1, 2, 3, 4], "y": [3.0, 3.0, 100.0, 3.0]})
    panel = zk.Panel(frame, keys="id", time="t", target="y", freq="1i")
    forecaster = zk.Forecaster(
        {"mean": zk.models.HistoricAverage()}, preprocessing=[zk.preprocessing.mask(3, 3)]
    )

    result = forecaster.forecast(panel, 1)

    assert result["pred"].item() == pytest.approx(3.0)


def test_training_frame_centers_each_series(trend_panel):
    model = zk.models.Naive(transforms=[zk.transforms.scale(by="id")])
    forecaster = zk.Forecaster({"scaled": model})

    train = forecaster.training_frame(trend_panel, "scaled").collect()

    means = train.group_by("id").agg(pl.mean("y"))
    assert means["y"].to_list() == pytest.approx([0] * 4, abs=1e-10)


@pytest.mark.parametrize("by", [None, "id"], ids=["pooled", "per-series"])
def test_scaling_constant_history_reports_zero_variance(price_panel, by):
    constant = price_panel.replace(frame=price_panel.frame.with_columns(y=pl.lit(2.0)))
    model = zk.models.Naive(transforms=[zk.transforms.scale(by=by)])

    fitted = zk.Forecaster({"level": model}).fit(constant, 2)

    assert fitted.report()["reason"].str.contains("zero variance").all()
    assert fitted.predict()["pred"].to_list() == [2.0] * 4


def test_log_smearing_corrects_the_back_transform(price_panel):
    model = zk.models.Naive(transforms=[zk.transforms.log1p(bias="smearing")])
    fitted = zk.Forecaster({"last": model}).fit(price_panel, 2)
    factor = fitted.state["last.log1p"]["smearing"].item()

    result = fitted.predict()

    assert factor > 1
    assert result["pred"].to_list() == pytest.approx([4 * factor - 1] * 2 + [5 * factor - 1] * 2)


def test_seasonal_forecast_inverts_transforms_before_reporting_intervals():
    train = zk.datasets.air_passengers().train
    history = train.replace(frame=train.frame.tail(48))
    model = zk.models.SeasonalNaive(
        season="1y", transforms=[zk.transforms.log1p(), zk.transforms.scale()]
    )

    result = zk.Forecaster({"seasonal": model}).forecast(history, "2mo", zk.interval(0.9, 0.8))

    assert result["step"].to_list() == [1, 2]
    assert result["pred"].to_list() == pytest.approx([360, 342])
    assert result.columns[-4:] == ["q0.05", "q0.1", "q0.9", "q0.95"]


@pytest.fixture
def uneven_history():
    frame = pl.DataFrame({"id": [1, 1, 1, 2, 2], "t": [1, 2, 3, 1, 2], "y": [1, 2, 3, 4, 5]})
    return zk.Panel(frame, keys=["id"], time="t", target="y", freq="1i")


def test_uneven_history_requires_a_cutoff(naive, uneven_history):
    with pytest.raises(ValueError, match="cutoff"):
        naive.fit(uneven_history, 1)


def test_series_cutoff_starts_after_each_last_observation(naive, uneven_history):
    result = naive.forecast(uneven_history.replace(cutoff="series"), 1)

    assert result.select("id", "t", "pred").rows() == [(1, 4, 3), (2, 3, 5)]


def test_missing_without_covariates_returns_empty_index(naive, trend_panel):
    missing = naive.fit(trend_panel, 2).missing()

    assert missing.is_empty()
    assert missing.columns == ["id", "t", "column"]


@pytest.fixture
def event_fit(naive):
    # The forecast grid is 6, 8. The off-grid row at 7 cannot supply the event at 8.
    frame = pl.DataFrame(
        {
            "id": 1,
            "time": [0, 2, 4, 6, 7, 10],
            "y": [2, 1, 3, None, None, None],
            "event": [1, 1, 1, 1, None, None],
        }
    )
    panel = zk.Panel(frame, keys="id", time="time", target="y", known=["event"], freq="2i")
    return naive.fit(panel.as_of(4), h=2)


def test_missing_checks_only_requested_steps(event_fit):
    assert event_fit.missing(1).is_empty()
    assert event_fit.missing().rows() == [(1, 8, "event")]


def test_missing_event_blocks_only_the_longer_horizon(event_fit):
    assert event_fit.predict(1)["time"].to_list() == [6]
    with pytest.raises(ValueError, match="known"):
        event_fit.predict()
