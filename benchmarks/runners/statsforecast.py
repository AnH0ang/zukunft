"""StatsForecast on the same Polars panel as zukunft."""

from statsforecast import StatsForecast, models

from ..suites import Cell
from .common import Data, Workload


def prepare(cell: Cell, data: Data) -> Workload:
    model = (
        models.CrostonOptimized(alias="pred")
        if cell.model == "Croston"
        else getattr(models, cell.model)(season_length=data.season, alias="pred")
    )
    # Period one has no seasonal terms. SuperSmoother may reject short
    # histories, for which trend + remainder is exactly the original series.
    # Retry only this degenerate decomposition with MSTL's own trend model.
    fallback = model.trend_forecaster if cell.model == "MSTL" and data.season == 1 else None
    fc = StatsForecast(models=[model], freq=1, n_jobs=cell.threads, fallback_model=fallback)
    df = data.all.drop("calendar")
    if cell.suite == "backtest":
        return lambda: fc.cross_validation(df=df, h=data.h, n_windows=cell.folds, step_size=data.h)
    train = data.train.drop("calendar")
    return lambda: fc.fit(df=train).predict(h=data.h)
