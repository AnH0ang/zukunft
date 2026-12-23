"""Measure eager results so the timer includes Polars execution."""

import pytest
from polars.testing import assert_frame_equal

import zukunft as zk


@pytest.mark.benchmark(group="validate")
def test_validate(benchmark, panel):
    report = benchmark(panel.validate)
    assert report["length"].sum() == panel.frame.collect().height
    assert report["gaps"].sum() == report["duplicates"].sum() == 0


@pytest.mark.benchmark(group="mask")
def test_as_of(benchmark, daily):
    cutoff = daily.train.cutoff
    masked = benchmark(lambda: daily.panel.as_of(cutoff).frame.collect())
    assert masked["y"].null_count() == daily.test.height
    hidden = masked.filter(masked["y"].is_null())
    assert_frame_equal(hidden.select("id", "time"), daily.test.select("id", "time"))


@pytest.mark.benchmark(group="featurize")
@pytest.mark.parametrize("width", [8, 32], ids=lambda n: f"{n}-lags")
def test_lag_matrix(benchmark, panel, width):
    features = zk.lags("y", *range(1, width + 1))
    result = benchmark(lambda: panel.featurize(features).collect())
    assert result.shape == (panel.frame.collect().height, width + 2)
    assert result[f"y_lag{width}"].null_count() == width * result["id"].n_unique()
