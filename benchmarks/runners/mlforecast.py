"""MLForecast with matched lag, rolling and calendar features."""

from mlforecast import MLForecast
from mlforecast.lag_transforms import RollingMean

from ..suites import Cell
from .common import Data, Workload, regressor


def prepare(cell: Cell, data: Data) -> Workload:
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
        return lambda: fc.preprocess(train, static_features=[], dropna=False)
    if cell.suite == "backtest":
        return lambda: fc.cross_validation(
            data.all, n_windows=cell.folds, h=data.h, step_size=data.h, **options
        )
    test = data.test.drop("y")
    return lambda: fc.fit(train, **options).predict(h=data.h, X_df=test)
