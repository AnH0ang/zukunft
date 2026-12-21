"""MLForecast with matched lag, rolling and calendar features."""

from mlforecast import MLForecast
from mlforecast.lag_transforms import RollingMean

from ..suites import Cell
from .common import Data, Timed, regressor, time_call


def run(cell: Cell, data: Data) -> Timed:
    fc = MLForecast(
        models={"pred": regressor(cell)},
        freq=1,
        lags=data.lags,
        lag_transforms={1: [RollingMean(window_size=7)]},
        num_threads=cell.threads,
    )
    options = {
        "static_features": [],
        "max_horizon": data.h if cell.model == "Direct" else None,
        "as_numpy": True,
    }
    train = data.train
    if cell.suite == "features":
        return time_call(
            lambda: fc.preprocess(train, static_features=[], dropna=False), features=True
        )
    if cell.suite == "backtest":
        return time_call(
            lambda: fc.cross_validation(
                data.all, n_windows=cell.folds, h=data.h, step_size=data.h, **options
            )
        )
    test = data.test.drop("y")
    return time_call(lambda: fc.fit(train, **options), lambda fit: fit.predict(h=data.h, X_df=test))
