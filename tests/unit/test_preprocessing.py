import polars as pl
import pytest

from zukunft import Forecaster, models, outliers
from zukunft import preprocessing as pp


@pytest.fixture
def naive_detector():
    return outliers.model(Forecaster({"last": models.Naive()}))


def _with_spike(panel, time):
    spike = pl.when(pl.col("t") == time).then(1000).otherwise(pl.col("y"))
    return panel.replace(frame=panel.frame.with_columns(y=spike))


def test_gap_filling_stops_at_cutoff_and_preserves_flags(linear_panel):
    history = linear_panel.frame.filter(pl.col("t") != 2)
    panel = linear_panel.replace(frame=history).as_of(4)
    stages = [
        pp.fill_gaps(),
        pp.impute("linear"),
        pp.mask(0, 0),
        pp.censor(when=pl.col("x") == 15),
        pp.with_columns(pl.col("x").forward_fill()),
    ]

    result = pp.preprocess(stages, panel).frame.collect()
    flagged = pp.flags(stages, panel).filter(pl.col("_zk_flag")).collect()

    assert result["y"].to_list() == [1, 2, 3, 4, 5, None, 2, 4, 6, 8, 10, None]
    assert result["x"].to_list() == [12, 13, 13, 15, 16, 17, 18, 19, 19, 21, 22, 23]
    assert flagged.select("id", "t").rows() == [("a", 0), ("a", 3), ("b", 0)]


@pytest.mark.parametrize(
    "method, expected",
    [
        ("forward", [2, 4]),
        ("backward", [4, 8]),
        ("median", [4, 8]),
        ("mean", [3.6, 7.2]),
        ("constant", [8, 8]),
    ],
    ids=["forward", "backward", "median", "mean", "constant"],
)
def test_impute_within_each_series(linear_panel, method, expected):
    missing = pl.when(pl.col("t") != 2).then(pl.col("y"))
    panel = linear_panel.replace(frame=linear_panel.frame.with_columns(y=missing))

    result = pp.preprocess([pp.impute(method, value=8)], panel)

    assert result.frame.filter(t=2).collect()["y"].to_list() == pytest.approx(expected)


def test_hampel_clips_each_spike_at_its_upper_bound(linear_panel):
    panel = _with_spike(linear_panel, 2)
    detector = outliers.hampel(window=5, sigmas=3)

    reported = outliers.detect(panel, detector).filter(is_outlier=True)
    clipped = pp.preprocess([pp.outliers(detector, method="clip")], panel)

    assert reported.select("id", "t").rows() == [("a", 2), ("b", 2)]
    # The window medians are 4 and 8, with median absolute deviations 2 and 4.
    assert reported["upper"].to_list() == pytest.approx([4 + 3 * 1.4826 * 2, 8 + 3 * 1.4826 * 4])
    assert clipped.frame.collect()["y"].to_list() == [1, 2, 12, 4, 5, 6, 2, 4, 25, 8, 10, 12]


@pytest.mark.parametrize("detector", [outliers.stl(2), outliers.zscore(3)], ids=["stl", "zscore"])
def test_detector_reports_ordered_bounds(linear_panel, detector):
    report = outliers.detect(linear_panel, detector)

    assert report["pred"].is_finite().all()
    assert (report["lower"] <= report["upper"]).all()


def test_model_intervals_flag_only_the_final_spikes(linear_panel, naive_detector):
    panel = _with_spike(linear_panel, 5)

    result = outliers.detect(panel, naive_detector)

    assert result.filter(is_outlier=True).select("id", "t").rows() == [("a", 5), ("b", 5)]


def test_model_detector_needs_three_observations(linear_panel, naive_detector):
    with pytest.raises(ValueError, match="three observations"):
        outliers.detect(linear_panel.as_of(1), naive_detector)


def test_model_detector_requires_a_single_model(linear_panel):
    forecaster = Forecaster({"last": models.Naive(), "mean": models.HistoricAverage()})
    with pytest.raises(ValueError, match="exactly one"):
        outliers.detect(linear_panel, outliers.model(forecaster))


@pytest.mark.parametrize(
    "stage, changes, error",
    [
        (pp.impute(), {"method": "unknown"}, "Unknown impute method"),
        (pp.impute(), {"method": "constant"}, "requires value"),
        (pp.mask(1, 2), {"start": 3}, "start <= end"),
        (outliers.hampel(), {"window": 0}, "positive length"),
        (outliers.model(None), {"quantiles": [0.99, 0.01]}, "increasing quantiles"),
    ],
    ids=["unknown-imputation", "missing-value", "reversed-mask", "empty-window", "quantile-order"],
)
def test_invalid_preprocessing_settings(stage, changes, error):
    with pytest.raises(ValueError, match=error):
        stage.replace(**changes)
