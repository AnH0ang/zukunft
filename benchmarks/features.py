"""Lagged features and per-series summaries on identical synthetic panels."""

import zukunft as zk


class Features:
    params = ((10, 1000), ("zukunft", "MLForecast"))
    param_names = ("series", "library")

    def setup(self, series, library):
        panel = zk.datasets.synthetic(n_series=series, length=365, seed=82).panel
        lags = [1, 7, 14, 28]
        if library == "zukunft":
            self.panel = panel
            self.features = [
                *zk.lags("y", *lags),
                zk.lag("y", 1).rolling_mean(7).alias("weekly_mean"),
            ]
        else:
            from mlforecast import MLForecast
            from mlforecast.lag_transforms import RollingMean

            self.frame = panel.frame.collect()
            self.fc = MLForecast(
                models=[], freq=panel.freq, lags=lags, lag_transforms={1: [RollingMean(7)]}
            )

    def time_lags(self, series, library):
        if library == "zukunft":
            return self.panel.featurize(self.features).collect()
        return self.fc.preprocess(self.frame, id_col="id", time_col="time", dropna=False)


class Summaries:
    params = ((10, 1000), ("zukunft", "tsfresh"))
    param_names = ("series", "library")

    def setup(self, series, library):
        panel = zk.datasets.synthetic(n_series=series, length=365, seed=82).panel
        frame = panel.frame.select("id", "y").collect()
        if library == "zukunft":
            self.frame = frame
            self.features = zk.ts.minimal("y")
        else:
            from tsfresh import extract_features
            from tsfresh.feature_extraction import MinimalFCParameters

            self.frame = frame.to_pandas()
            self.features = MinimalFCParameters()
            self.extract = extract_features

    def time_minimal(self, series, library):
        if library == "zukunft":
            return self.frame.group_by("id").agg(self.features)
        return self.extract(
            self.frame,
            column_id="id",
            default_fc_parameters=self.features,
            n_jobs=0,
            disable_progressbar=True,
        )
