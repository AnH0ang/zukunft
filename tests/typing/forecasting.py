"""Check public extension and forecast types with the project's Pyrefly run."""

from collections.abc import Iterator, Sequence
from typing import TypedDict, assert_type

import polars as pl
from attrs import frozen

import zukunft as zk


class Level(TypedDict):
    last: float


@frozen
class Last:
    capabilities: zk.Capabilities = zk.Capabilities(local=True)

    def fit(
        self, y: pl.Series, x: pl.DataFrame | None, *, h: int, quantiles: Sequence[float] | None
    ) -> Level:
        return {"last": y[-1]}

    def predict(
        self, state: Level, x: pl.DataFrame | None, *, h: int, quantiles: Sequence[float] | None
    ) -> pl.DataFrame:
        return pl.DataFrame({"pred": [state["last"]] * h})


def model_states(model: zk.GlobalModel[float], batches: Iterator[zk.Batch], y: pl.Series) -> None:
    local: zk.LocalModel[Level] = Last()
    assert_type(local.fit(y, None, h=2, quantiles=None), Level)
    assert_type(model.fit(batches, h=2, quantiles=None), float)


def forecasts(panel: zk.Panel) -> None:
    fc = zk.Forecaster({"last": zk.models.Naive(), "mean": zk.models.HistoricAverage()})
    assert_type(fc.replace(fallback=Last()).fit(panel, 2), zk.Fitted)
    route = zk.Routed((pl.col("length") < 10, fc), default=fc)
    assert_type(route.forecast(panel, 2), pl.DataFrame)
    fitted = route.fit(panel, 2)
    assert_type(fitted.predict(data=panel), pl.DataFrame)
    assert_type(fitted.sample(3, seed=1, dependence="independent"), pl.DataFrame)
    assert_type(zk.backtest(route, panel, zk.splits.holdout(2)), pl.DataFrame)
    scenarios = zk.scenarios.predict(fc.fit(panel, 2), {"base": {}})
    assert_type(zk.scenarios.compare(scenarios.lazy()), pl.LazyFrame)
