"""Lagged features and per-series summaries on identical synthetic panels."""

import pytest

import zukunft as zk

pytestmark = pytest.mark.parametrize("series", [10, 1000], ids=["10-series", "1000-series"])


@pytest.fixture
def panel(series) -> zk.Panel:
    return zk.datasets.synthetic(n_series=series, length=365, seed=82).panel


@pytest.mark.parametrize("library", ["zukunft", "MLForecast"])
def test_lags(benchmark, panel, series, library):
    lags = [1, 7, 14, 28]
    if library == "zukunft":
        features = [
            *zk.lags("y", *lags),
            zk.lag("y", 1).rolling_mean(7).alias("weekly_mean"),
        ]
        result = benchmark(lambda: panel.featurize(features).collect())
    else:
        from mlforecast import MLForecast
        from mlforecast.lag_transforms import RollingMean

        frame = panel.frame.collect()
        fc = MLForecast(models=[], freq=panel.freq, lags=lags, lag_transforms={1: [RollingMean(7)]})
        result = benchmark(fc.preprocess, frame, id_col="id", time_col="time", dropna=False)

    assert len(result) == series * 365


@pytest.mark.parametrize("library", ["zukunft", "tsfresh"])
def test_minimal(benchmark, panel, series, library):
    frame = panel.frame.select("id", "y").collect()
    if library == "zukunft":
        features = zk.ts.minimal("y")
        result = benchmark(lambda: frame.group_by("id").agg(features))
    else:
        from tsfresh import extract_features
        from tsfresh.feature_extraction import MinimalFCParameters

        result = benchmark(
            extract_features,
            frame.to_pandas(),
            column_id="id",
            default_fc_parameters=MinimalFCParameters(),
            n_jobs=0,
            disable_progressbar=True,
        )

    assert len(result) == series
