"""Lagged features and per-series summaries on identical synthetic panels."""

import pytest

import zukunft as zk

pytestmark = pytest.mark.parametrize("series", [10, 1000])


@pytest.mark.parametrize("library", ["zukunft", "MLForecast"])
def test_lags(benchmark, data, library):
    panel = data.panel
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

        fc = MLForecast(models=[], freq=panel.freq, lags=lags, lag_transforms={1: [RollingMean(7)]})
        frame = panel.frame.collect()
        result = benchmark(fc.preprocess, frame, id_col="id", time_col="time", dropna=False)

    assert result.height == panel.frame.collect().height


@pytest.mark.parametrize("library", ["zukunft", "tsfresh"])
def test_minimal(benchmark, data, series, library):
    frame = data.panel.frame.select("id", "y").collect()
    if library == "zukunft":
        features = zk.ts.minimal("y")
        result = benchmark(lambda: frame.group_by("id").agg(features))
        assert result.shape == (series, 11)  # Includes the id column.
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
        assert result.shape == (series, 10)
