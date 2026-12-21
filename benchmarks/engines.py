"""Build equivalent, unfitted workloads for the optional competition comparisons."""

import zukunft as zk

from .data import Data


def regressor():
    from lightgbm import LGBMRegressor

    return LGBMRegressor(random_state=82, n_jobs=1, verbosity=-1, n_estimators=100)


def tabular_model(model: str, data: Data, estimator):
    """Match MLForecast's direct forecast origin and recursive history retention."""
    first = zk.lag("y", 1)
    rolling = first.rolling_mean(7).alias("rolling_mean_7")
    if model == "Direct":
        lags = [first if k == 1 else first.shift(k - 1).alias(f"origin_lag_{k}") for k in data.lags]
        return zk.models.Direct(estimator, features=[lags, rolling])
    return zk.models.Recursive(
        estimator, features=[zk.lags("y", *data.lags), rolling], lookback=max(7, *data.lags)
    )


def zukunft(data: Data, model: str, suite: str):
    tabular = model in ("Direct", "Recursive")
    panel = data.panel(calendar=tabular or model == "lags")
    if suite == "features":
        history = data.train
        if model == "efficient":
            return lambda: history.lazy().group_by("unique_id").agg(*zk.ts.efficient("y")).collect()
        features = [zk.lags("y", *data.lags), zk.lag("y", 1).rolling_mean(7).alias("rolling")]
        train = panel.replace(frame=history)
        return lambda: train.featurize(features).collect()
    if tabular:
        spec = tabular_model(model, data, regressor())
    elif suite == "neural":
        spec = getattr(zk.models, model)(context=2 * data.h, device="cpu", seed=82, max_updates=100)
    else:
        options = {"method": "optimized"} if model == "Croston" else {}
        spec = getattr(zk.models, model)(season=data.season, **options)
    fc = zk.Forecaster({"predicted": spec})
    if suite == "backtest":
        cv = zk.splits.expanding(h=data.h, folds=data.folds)
        return lambda: zk.backtest(fc, panel, cv)
    train = panel.as_of(0)
    return lambda: fc.forecast(train, h=data.h)


def statsforecast(data: Data, model: str, suite: str):
    from statsforecast import StatsForecast, models

    spec = (
        models.CrostonOptimized(alias="pred")
        if model == "Croston"
        else getattr(models, model)(season_length=data.season, alias="pred")
    )
    # With period one, MSTL's trend model is the fallback for short histories.
    fallback = spec.trend_forecaster if model == "MSTL" and data.season == 1 else None
    fc = StatsForecast(models=[spec], freq=1, n_jobs=1, fallback_model=fallback)
    if suite == "backtest":
        df = data.all.drop("calendar")
        return lambda: fc.cross_validation(df=df, h=data.h, n_windows=data.folds, step_size=data.h)
    train = data.train.drop("calendar")
    return lambda: fc.fit(df=train).predict(h=data.h)


def mlforecast(data: Data, model: str, suite: str):
    from mlforecast import MLForecast
    from mlforecast.lag_transforms import RollingMean

    fc = MLForecast(
        models={"pred": regressor()},
        freq=1,
        lags=data.lags,
        lag_transforms={1: [RollingMean(window_size=7)]},
        num_threads=1,
    )
    options = dict(
        static_features=[], max_horizon=data.h if model == "Direct" else None, as_numpy=True
    )
    train = data.train
    if suite == "features":
        return lambda: fc.preprocess(train, static_features=[], dropna=False)
    if suite == "backtest":
        return lambda: fc.cross_validation(
            data.all, n_windows=data.folds, h=data.h, step_size=data.h, **options
        )
    test = data.test.drop("y")
    return lambda: fc.fit(train, **options).predict(h=data.h, X_df=test)


def neuralforecast(data: Data, model: str, suite: str):
    from neuralforecast import NeuralForecast, models

    network = getattr(models, model)(
        h=data.h,
        input_size=data.h * 2,
        max_steps=100,
        windows_batch_size=32,
        random_seed=82,
        accelerator="cpu",
        logger=False,
        enable_progress_bar=False,
        alias="pred",
        num_lr_decays=1 if model in ("PatchTST", "TFT") else 3,
    )
    fc = NeuralForecast(models=[network], freq=1)
    train = data.train.drop("calendar")

    def forecast():
        fc.fit(df=train)
        return fc.predict()

    return forecast


def tsfresh(data: Data, model: str, suite: str):
    from tsfresh import extract_features
    from tsfresh.feature_extraction import EfficientFCParameters

    source = data.train.drop("calendar").to_pandas()
    settings = EfficientFCParameters()
    return lambda: extract_features(
        source,
        column_id="unique_id",
        column_sort="ds",
        default_fc_parameters=settings,
        n_jobs=1,
        disable_progressbar=True,
    )
