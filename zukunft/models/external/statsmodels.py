"""Shared prediction and fitting conventions for statsmodels time-series models."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable, Mapping, Sequence
from importlib import import_module
from statistics import NormalDist
from types import ModuleType
from typing import ClassVar, Protocol, cast

import numpy as np
import polars as pl
from attrs import Attribute, define, field, frozen

from zukunft.frames import qname

from .base import External, Window


def integer(minimum: int) -> Callable[[object, Attribute[int], int], None]:
    """Require an integer of at least the specified size, excluding booleans."""

    def validate(_: object, attr: Attribute[int], value: int) -> None:
        if type(value) is not int or value < minimum:
            raise ValueError(f"{attr.name} requires an integer >= {minimum}")

    return validate


def orders(size: int) -> Callable[[object, Attribute[tuple[int, ...]], tuple[int, ...]], None]:
    """Validate a fixed number of nonnegative lag orders."""

    def validate(_: object, attr: Attribute[tuple[int, ...]], value: tuple[int, ...]) -> None:
        if len(value) != size or any(type(n) is not int or n < 0 for n in value):
            raise ValueError(f"{attr.name} requires {size} nonnegative integers")

    return validate


class _Prediction(Protocol):
    predicted_mean: np.ndarray
    se_mean: np.ndarray


class _Results(Protocol):
    def get_prediction(self, start: int, end: int, **kwargs: object) -> _Prediction: ...


@define(eq=False)
class StatsResults:
    """One fitted result using zero-based observation numbers."""

    result: _Results
    n: int
    exog_name: str

    def forecast(
        self, dates: pl.Series, x: np.ndarray | None, quantiles: Sequence[float]
    ) -> dict[str, np.ndarray]:
        """Get the predictive mean and marginal Gaussian quantiles."""
        kwargs = {self.exog_name: x} if x is not None else {}
        prediction = self.result.get_prediction(self.n, self.n + len(dates) - 1, **kwargs)
        mean = np.asarray(prediction.predicted_mean)
        columns = {"pred": mean}
        if quantiles:
            scale = np.asarray(prediction.se_mean).reshape(mean.shape)
            for q in quantiles:
                columns[qname(q)] = mean + NormalDist().inv_cdf(q) * scale
        return columns

    def insample(self) -> np.ndarray:
        """Get historical predictions including any initial lag window."""
        return np.asarray(self.result.get_prediction(0, self.n - 1).predicted_mean)


@frozen(kw_only=True)
class StatsModels(External):
    """Pass explicit model parameters and fit options to the optional runtime."""

    fit_kwargs: Mapping[str, object] = field(factory=dict, converter=dict)
    _exog_name: ClassVar[str] = "exog"
    _state_space: ClassVar[bool] = True

    @abstractmethod
    def parameters(self, tsa: ModuleType, window: Window) -> dict[str, object]:
        """Build keyword arguments for the statsmodels constructor."""

    def fit_window(self, window: Window, h: int) -> StatsResults:
        """Load statsmodels only when an estimator is trained."""
        try:
            tsa = import_module("statsmodels.tsa.api")
        except ImportError as exc:
            raise ImportError("Install zukunft[statsmodels] to fit this model") from exc
        constructor = getattr(tsa, type(self).__name__)
        model = constructor(window.y, **self.parameters(tsa, window))
        if self.fit_kwargs.get("return_params"):
            raise ValueError("fit_kwargs must return a fitted result, not only parameters")
        options = {"disp": False, **self.fit_kwargs} if self._state_space else self.fit_kwargs
        return StatsResults(cast(_Results, model.fit(**options)), len(window.y), self._exog_name)
