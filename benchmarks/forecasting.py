"""Fit and forecast daily series with a weekly seasonal cycle."""

import zukunft as zk


class Forecast:
    params = [["SeasonalNaive", "AutoTheta"], [10, 100], ["zukunft", "StatsForecast"]]
    param_names = ["model", "series", "library"]

    def setup(self, model, series, library):
        data = zk.datasets.synthetic(n_series=series, length=365, h=14, seed=82)
        self.h = data.h
        train = data.train.frame.drop_nulls("y").collect()
        if library == "zukunft":
            self.fc = zk.Forecaster({model: getattr(zk.models, model)(season=data.season)})
            self.train = data.panel.replace(frame=train)
            self.panel = data.panel
            self.splits = zk.splits.expanding(h=self.h, folds=3)
        else:
            from statsforecast import StatsForecast, models

            spec = getattr(models, model)(season_length=data.season)
            self.fc = StatsForecast(models=[spec], freq=data.panel.freq, n_jobs=1)
            self.train = train
            self.panel = data.panel.frame.collect()

    def time_forecast(self, model, series, library):
        if library == "zukunft":
            return self.fc.forecast(self.train, h=self.h)
        return self.fc.forecast(df=self.train, h=self.h, id_col="id", time_col="time")

    peakmem_forecast = time_forecast

    def time_backtest(self, model, series, library):
        if library == "zukunft":
            return zk.backtest(self.fc, self.panel, self.splits)
        return self.fc.cross_validation(
            df=self.panel, h=self.h, n_windows=3, step_size=self.h, id_col="id", time_col="time"
        )


class LightGBM:
    params = [[10, 100], ["zukunft", "MLForecast"]]
    param_names = ["series", "library"]

    def setup(self, series, library):
        from lightgbm import LGBMRegressor

        data = zk.datasets.synthetic(n_series=series, length=365, h=14, seed=82)
        self.h = data.h
        train = data.train.frame.drop_nulls("y").collect()
        regressor = LGBMRegressor(n_estimators=100, random_state=82, n_jobs=1, verbosity=-1)
        lags = [1, 7, 14, 28]
        if library == "zukunft":
            model = zk.models.Recursive(
                regressor, features=zk.lags("y", *lags), lookback=max(lags), dtype=float
            )
            self.fc = zk.Forecaster({"LightGBM": model})
            self.train = data.panel.replace(frame=train)
        else:
            from mlforecast import MLForecast

            self.fc = MLForecast(models=[regressor], freq=data.panel.freq, lags=lags)
            self.train = train

    def time_forecast(self, series, library):
        if library == "zukunft":
            return self.fc.forecast(self.train, h=self.h)
        self.fc.fit(self.train, id_col="id", time_col="time", as_numpy=True)
        return self.fc.predict(h=self.h)
