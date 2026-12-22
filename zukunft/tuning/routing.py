"""Assign series to forecasting procedures by training profile."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypedDict, Unpack, overload

import polars as pl
from attrs import define, frozen

from zukunft.forecaster import Fitted, Forecaster
from zukunft.forecaster.planning import FitPlan
from zukunft.frames import Frame
from zukunft.frames.batches import restrict
from zukunft.frames.output import finish
from zukunft.panel import Length, Panel

from .procedure import BaseProcedure
from .tuned import Tuned

if TYPE_CHECKING:
    from zukunft.uncertainty.sampling import Dependence, ErrorDistribution

type Procedure = Forecaster | Tuned | Routed
type Rule = tuple[pl.Expr, Procedure]


class RouteChanges(TypedDict, total=False):
    """Settings accepted by Routed.replace."""

    rules: Sequence[Rule]
    default: Procedure


@frozen(init=False)
class Routed(BaseProcedure):
    """Partition series by the first matching predicate on their training profiles.

    Parameters
    ----------
    rules
        Ordered pairs of profile predicates and forecasters.
    default
        Procedure for unmatched series.

    Returns
    -------
    Routed
        A forecast procedure selecting a route per series.

    Examples
    --------
    >>> import zukunft as zk
    >>> d = zk.datasets.air_passengers()
    >>> fc = zk.Forecaster({"last": zk.models.Naive()})
    >>> routed = zk.Routed((pl.col('length') < 10, fc), default=fc)
    >>> routed.forecast(d.train, 2).height
    2
    """

    rules: tuple[Rule, ...]
    default: Procedure

    def __init__(self, *rules: Rule, default: Procedure) -> None:
        self.__attrs_init__(rules, default)

    def replace(self, **changes: Unpack[RouteChanges]) -> Routed:
        """Return a variant of the routing rules."""
        return Routed(
            *changes.get("rules", self.rules), default=changes.get("default", self.default)
        )

    def plan_fits(self, panel: Panel, horizon: int) -> FitPlan:
        """List the model fits required by this procedure and its child forecasts."""
        fits: FitPlan = []
        for _, route in self.rules:
            fits.extend(route.plan_fits(panel, horizon))
        return fits + self.default.plan_fits(panel, horizon)

    def fit(self, panel: Panel, h: Length, quantiles: Sequence[float] | None = None) -> Routes:
        """Fit each procedure using only its assigned keys."""
        remaining = panel.as_of(None).profile()
        routes: list[tuple[pl.DataFrame, Fitted | Routes]] = []
        for condition, procedure in (*self.rules, (pl.lit(True), self.default)):
            keys = remaining.filter(condition).select(panel.keys)
            if keys.is_empty():
                continue
            fitted = procedure.fit(restrict(panel, keys), h, quantiles)
            routes.append((keys, fitted))
            remaining = remaining.remove(condition)
        return Routes(panel, routes)


class ForecastOptions(TypedDict, total=False):
    """Inputs for both predictions and sample paths."""

    h: Length | None
    data: Panel | None
    where: pl.Expr | None


class PredictionOptions(ForecastOptions, total=False):
    """Arguments passed to each fitted predictor."""

    quantiles: Sequence[float] | None


class SampleOptions(ForecastOptions, total=False):
    """Arguments passed to each fitted sampler."""

    seed: int | None
    dependence: Dependence
    errors: ErrorDistribution


class DispatchOptions(PredictionOptions, SampleOptions, total=False):
    """Keyword arguments forwarded to the chosen method on each route."""

    n: int


type Method = Literal["predict", "sample", "insample", "report"]


@define
class Routes:
    """Fitted procedures paired with their original series assignments."""

    panel: Panel
    routes: list[tuple[pl.DataFrame, Fitted | Routes]]

    @overload
    def dispatch(
        self, method: Method, *, sink: None = None, **kwargs: Unpack[DispatchOptions]
    ) -> pl.DataFrame: ...
    @overload
    def dispatch(
        self, method: Method, *, sink: str | Path | None = None, **kwargs: Unpack[DispatchOptions]
    ) -> Frame: ...
    def dispatch(
        self, method: Method, *, sink: str | Path | None = None, **kwargs: Unpack[DispatchOptions]
    ) -> Frame:
        """Apply a method to each route using only the series assigned at fit time."""
        frames: list[pl.DataFrame] = []
        data = kwargs.pop("data", None)
        for keys, fitted in self.routes:
            run = getattr(fitted, method)
            if data is None:
                frames.append(run(**kwargs))
            else:
                frames.append(run(data=restrict(data, keys), **kwargs))
        return finish(pl.concat(frames, how="diagonal_relaxed"), self.panel, sink)

    @overload
    def predict(
        self, *, sink: None = None, **kwargs: Unpack[PredictionOptions]
    ) -> pl.DataFrame: ...
    @overload
    def predict(
        self, *, sink: str | Path | None = None, **kwargs: Unpack[PredictionOptions]
    ) -> Frame: ...
    def predict(
        self, *, sink: str | Path | None = None, **kwargs: Unpack[PredictionOptions]
    ) -> Frame:
        """Forecast each series using the procedure selected during training."""
        return self.dispatch("predict", sink=sink, **kwargs)

    @overload
    def sample(
        self, n: int, *, sink: None = None, **kwargs: Unpack[SampleOptions]
    ) -> pl.DataFrame: ...
    @overload
    def sample(
        self, n: int, *, sink: str | Path | None = None, **kwargs: Unpack[SampleOptions]
    ) -> Frame: ...
    def sample(
        self, n: int, *, sink: str | Path | None = None, **kwargs: Unpack[SampleOptions]
    ) -> Frame:
        """Draw sample paths separately for each fitted route."""
        return self.dispatch("sample", n=n, sink=sink, **kwargs)

    def report(self) -> pl.DataFrame:
        """Return the fit status for every assigned series and model."""
        return self.dispatch("report")

    def insample(self) -> pl.DataFrame:
        """Collect one-step predictions across routes."""
        return self.dispatch("insample")
