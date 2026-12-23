"""Use sktime forecasters from a Zukunft forecasting procedure."""

from __future__ import annotations

from collections.abc import Sequence
from importlib import import_module
from typing import Protocol, Self

import numpy as np
import polars as pl
from attrs import define, field, frozen

from zukunft.frames import qname
from zukunft.models.capabilities import Capabilities
from zukunft.models.window import Window, WindowModel


class _Location(Protocol):
    def __getitem__(self, key: object) -> object: ...


class _Labeled(Protocol):
    loc: _Location

    def reindex(self, index: object) -> Self: ...


class _Quantiles(Protocol):
    def xs(self, key: float, *, axis: int, level: int) -> _Labeled: ...


class _Forecaster(Protocol):
    """The sktime operations used by this adapter."""

    def clone(self) -> Self: ...
    def get_tag(self, tag_name: str) -> bool: ...
    def fit(self, y: object, X: object, fh: list[int]) -> object: ...
    def predict(self, fh: list[int], X: object) -> _Labeled: ...
    def predict_quantiles(self, fh: list[int], X: object, alpha: list[float]) -> _Quantiles: ...


def _index(dates: pl.Series, start: int, calendar: bool) -> object:
    pd = import_module("pandas")
    if calendar:
        if dates.dtype not in (pl.Date, pl.Datetime):
            raise ValueError("Sktime calendar=True requires dates or timestamps")
        values = dates.to_numpy()
        if isinstance(dates.dtype, pl.Datetime) and dates.dtype.time_zone:
            values = pd.DatetimeIndex(values, tz="UTC").tz_convert(dates.dtype.time_zone)
        index = pd.DatetimeIndex(values, freq="infer")
        if start == 0 and index.freq is None:
            raise ValueError("sktime could not infer a calendar frequency. Use calendar=False")
        return index
    return pd.RangeIndex(start, start + len(dates))


@define(eq=False)
class SktimeResults:
    """A fitted clone with the index convention used for its training data."""

    model: _Forecaster
    n: int
    known: tuple[str, ...]
    calendar: bool
    h: int
    index: object
    targets: list[str] | None

    def _values(self, result: _Labeled, index: object) -> np.ndarray:
        # Keep key and time alignment even if the estimator sorts its output labels.
        try:
            rows = result.loc[index] if self.targets is None else result.loc[index, self.targets]
        except KeyError as exc:
            raise ValueError("sktime returned unexpected dates or target names") from exc
        return np.asarray(rows)

    def forecast(
        self, dates: pl.Series, x: np.ndarray | None, quantiles: Sequence[float]
    ) -> dict[str, np.ndarray]:
        """Request relative steps and extract named probability levels."""
        if self.model.get_tag("requires-fh-in-fit") and len(dates) != self.h:
            raise ValueError("This sktime forecaster requires the fitted horizon")
        fh = list(range(1, len(dates) + 1))
        index = _index(dates, self.n, self.calendar)
        future = None
        if x is not None:
            pd = import_module("pandas")
            future = pd.DataFrame(x, index=index, columns=self.known)
        columns = {"pred": self._values(self.model.predict(fh=fh, X=future), index)}
        if quantiles:
            result = self.model.predict_quantiles(fh=fh, X=future, alpha=list(quantiles))
            for q in quantiles:
                columns[qname(q)] = self._values(result.xs(q, axis=1, level=1), index)
        return columns

    def insample(self) -> np.ndarray:
        """Request fitted values only from estimators supporting in-sample forecasts."""
        if not self.model.get_tag("capability:insample") or self.model.get_tag(
            "requires-fh-in-fit"
        ):
            raise ValueError("This sktime model does not expose fitted values")
        fh = list(range(1 - self.n, 1))
        try:
            result = self.model.predict(fh=fh, X=None)
        except KeyError:
            # Lagged reductions can only index the rows after the initial lag window.
            lags = getattr(self.model, "lags", None)
            if not isinstance(lags, int) or not 0 < lags < self.n:
                raise
            result = self.model.predict(fh=fh[lags:], X=None).reindex(self.index)
        return self._values(result, self.index)


@frozen(kw_only=True)
class Sktime(WindowModel):
    """Clone an sktime forecaster for each series or fit one multivariate clone.

    Parameters
    ----------
    forecaster
        Configured sktime forecaster. Install its optional dependencies before fitting.
    multivariate
        Train jointly on aligned targets in sorted key order.
    calendar
        Pass dates as a pandas DatetimeIndex. The default uses integer positions.
    known
        Numeric regressors passed as X. Joint models require shared values.
    transforms
        Reversible target transforms.

    Returns
    -------
    Sktime
        An immutable model specification for a Forecaster.
    """

    forecaster: _Forecaster = field(kw_only=False)
    multivariate: bool = False
    calendar: bool = False

    def __attrs_post_init__(self) -> None:
        """Require a cloneable forecaster with support for the requested inputs."""
        if not all(
            callable(getattr(self.forecaster, name, None))
            for name in ("clone", "get_tag", "fit", "predict")
        ):
            raise TypeError("Sktime requires a configured sktime forecaster")
        if self.known and not self.forecaster.get_tag("capability:exogenous"):
            raise ValueError("This sktime forecaster does not support exogenous regressors")
        if self.multivariate and not self.forecaster.get_tag("capability:multivariate"):
            raise ValueError("This sktime forecaster does not support multivariate targets")

    @property
    def capabilities(self) -> Capabilities:
        """Use the wrapped estimator's interval and horizon tags."""
        return Capabilities(
            local=not self.multivariate,
            static=False,
            observed=False,
            known=self.forecaster.get_tag("capability:exogenous"),
            quantiles=self.forecaster.get_tag("capability:pred_int"),
            requires_h=self.forecaster.get_tag("requires-fh-in-fit"),
        )

    def fit_window(self, window: Window, h: int) -> SktimeResults:
        """Fit an independent clone without changing the estimator passed by the caller."""
        pd = import_module("pandas")
        index = _index(window.time, 0, self.calendar)
        targets = None
        if self.multivariate:
            targets = [f"y{i}" for i in range(len(window.keys))]
            y = pd.DataFrame(window.y, index=index, columns=targets)
        else:
            y = pd.Series(window.y, index=index, name="y")
        x = None if window.x is None else pd.DataFrame(window.x, index=index, columns=self.known)
        model = self.forecaster.clone()
        model.fit(y, X=x, fh=list(range(1, h + 1)))
        return SktimeResults(model, len(y), self.known, self.calendar, h, index, targets)
