"""Measure the public zukunft API."""

from collections.abc import Callable

import zukunft as zk

from ..suites import NETWORKS, TABULAR, Cell
from .common import Data, Timed, regressor, time_call


def tabular_model(cell: Cell, data: Data, estimator):
    """Use MLForecast's forecast origin and its inferred history retention."""
    first = zk.lag("y", 1)
    rolling = first.rolling_mean(7).alias("rolling_mean_7")
    if cell.model == "Direct":
        # MLForecast fixes every lag at the first forecast timestamp.
        # Shift the clamped first lag to preserve that origin at each horizon.
        lags = [first if k == 1 else first.shift(k - 1).alias(f"origin_lag_{k}") for k in data.lags]
        return zk.models.Direct(estimator, features=[lags, rolling])
    return zk.models.Recursive(
        estimator,
        features=[zk.lags("y", *data.lags), rolling],
        lookback=max(7, *data.lags),
    )


def prepare(cell: Cell, data: Data) -> tuple[Callable, Callable | None]:
    """Build the same untimed inputs for local and isolated measurements."""
    tabular = cell.model in TABULAR
    panel = data.panel(calendar=tabular or cell.model == "lags")
    train = panel.as_of(0)
    if tabular:
        model = tabular_model(cell, data, regressor(cell))
    elif cell.suite == "features":
        features = [
            zk.lags("y", *data.lags),
            zk.lag("y", 1).rolling_mean(7).alias("rolling_mean_7"),
        ]
        if cell.model == "efficient":

            def efficient():
                return data.train.lazy().group_by("unique_id").agg(*zk.ts.efficient("y")).collect()

            return efficient, None
        if cell.model == "lags":
            # Start both feature timers with the same materialized history.
            history = panel.replace(frame=data.train)
            return lambda: history.featurize(features).collect(), None
        raise ValueError(f"Unknown feature benchmark {cell.model}")
    elif cell.model in NETWORKS:
        # Keep the original smoke workload fixed as the full architecture's
        # defaults evolve. The competition runs use the reference configuration.
        network = (
            dict(
                hidden_size=64,
                n_layers=2,
                pool_sizes=(4, 2, 1),
                scaler="standard",
                num_lr_decays=0,
                batch_size=32,
                max_updates=2,
            )
            if cell.smoke
            else dict(max_updates=100)
        )
        model = getattr(zk.models, cell.model)(context=data.h * 2, device="cpu", seed=82, **network)
    else:
        options = {"method": "optimized"} if cell.model == "Croston" else {}
        model = getattr(zk.models, cell.model)(season=data.season, **options)
    fc = zk.Forecaster({"predicted": model})
    if cell.suite == "backtest":
        cv = zk.splits.expanding(h=data.h, folds=cell.folds)
        return lambda: zk.backtest(fc, panel, cv), None
    return lambda: fc.fit(train, h=data.h), lambda fitted: fitted.predict()


def run(cell: Cell, data: Data) -> Timed:
    fit, predict = prepare(cell, data)
    return time_call(fit, predict, features=cell.suite == "features")
