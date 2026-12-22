"""Plan nested validation folds without fitting any estimators."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar, Protocol, runtime_checkable

import polars as pl

from zukunft.panel import Length, Panel, steps
from zukunft.splits import Split

from .origin import horizon

if TYPE_CHECKING:
    from zukunft.models.dispatch import Model
    from zukunft.tuning import Procedure

    from .procedure import Forecaster


@runtime_checkable
class Calibrated(Protocol):
    """A stage that learns from an inner backtest on the training panel."""

    kind: ClassVar[str]

    @property
    def cv(self) -> int | Split:
        """Return the calibration schedule or number of expanding folds."""
        ...

    def calibration(self, fc: Forecaster) -> Forecaster:
        """Build the forecaster used to generate calibration predictions."""

    def fit(self, bt: pl.DataFrame, panel: Panel) -> pl.DataFrame:
        """Estimate stage parameters from out-of-sample predictions."""


FitPlan = list[tuple[str, int | None, str]]


def order_models(models: Mapping[str, Model]) -> Mapping[str, Model]:
    """Keep declaration order except where a member must precede its ensemble."""
    if not models or not all(isinstance(n, str) and n for n in models):
        raise ValueError("Forecaster needs at least one named model")
    ordered = {}
    visiting = set()

    def visit(name: str) -> None:
        if name in ordered:
            return
        if name not in models:
            raise ValueError(f"unknown ensemble member {name!r}, include it in models")
        if name in visiting:
            raise ValueError(f"circular ensemble dependency for {name!r}")
        visiting.add(name)
        for member in getattr(models[name], "members", ()):
            visit(member)
        visiting.remove(name)
        ordered[name] = models[name]

    for name in models:
        visit(name)
    return MappingProxyType(ordered)


def inner_fits(child: Forecaster, panel: Panel, schedule: Split, source: str) -> FitPlan:
    """List the fits needed for each calibration fold, including nested stages."""
    h = horizon(schedule.h, panel) + steps(schedule.gap, panel.freq)
    subplan = child.plan_fits(panel, h)
    fits: FitPlan = []
    for i in range(schedule.folds):
        for name, fold, stage in subplan:
            if fold is None:
                fits.append((name, i, source))
            else:
                fits.append((name, fold, f"{source}[{i}].{stage}"))
    return fits


def explain(
    fc: Procedure, panel: Panel, h: Length | None = None, cv: Split | None = None
) -> pl.DataFrame:
    """Validate schema bindings and list model fits without training.

    Parameters
    ----------
    fc
        Forecast procedure to inspect.
    panel
        Panel whose schema will be used to bind model inputs.
    h
        Optional forecast horizon for the plan.
    cv
        Optional evaluation schedule for counting outer fits.

    Returns
    -------
    DataFrame
        Rows identifying models, outer folds and inner fits. For a search, a
        seeded trial represents the model structure before scores are known.
        Routes are listed even when no series will match their predicates.

    Examples
    --------
    >>> import zukunft as zk
    >>> d = zk.datasets.air_passengers()
    >>> fc = zk.Forecaster({"last": zk.models.Naive()})
    >>> zk.explain(fc, d.train, h=2)['model'].to_list()
    ['last']
    """
    n = horizon(h if h is not None else (cv.h if cv else 1), panel)
    fits = fc.plan_fits(panel, n + (steps(cv.gap, panel.freq) if cv else 0))
    rows = [
        (name, f if cv else None, i, stage)
        for f in range(cv.folds if cv else 1)
        for name, i, stage in fits
    ]
    return pl.DataFrame(
        rows,
        schema={"model": pl.String, "fold": pl.UInt32, "inner_fold": pl.UInt32, "stage": pl.String},
        orient="row",
    )
