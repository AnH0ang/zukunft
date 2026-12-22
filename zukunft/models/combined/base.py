"""Shared behavior for combinations of named and nested forecasters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar, Self

import polars as pl
from attrs import asdict, evolve, frozen

from zukunft import uncertainty
from zukunft.frames import qcols
from zukunft.panel import Panel
from zukunft.splits import Split, cv_split

if TYPE_CHECKING:
    from zukunft.forecaster import Fitted, Forecaster


@frozen(init=False)
class BaseNamedModel[State](ABC):
    """Combine the outputs of other named models in the same forecast."""

    members: tuple[str, ...]
    cv: int | Split
    transforms: ClassVar[tuple[()]] = ()

    def __attrs_post_init__(self) -> None:
        """Require at least one member and reject duplicate names."""
        if not self.members or len(set(self.members)) != len(self.members):
            raise ValueError(f"{type(self).__name__} requires distinct members")

    def replace(self, **changes: object) -> Self:
        """Pass the member names positionally when rebuilding a combination."""
        options = asdict(self, recurse=False)
        options.update(changes)
        return type(self)(*options.pop("members"), **options)

    @property
    def learned(self) -> bool:
        """Whether the combination must be trained on held-out predictions."""
        return True

    def calibration(self, fc: Forecaster, horizon: int) -> tuple[Forecaster, Split]:
        """Train on point forecasts made only by the members and their dependencies."""
        inner = fc.replace(
            models=fc.dependencies(self.members),
            adjustments=(),
            uncertainty=uncertainty.point_only(),
        )
        return inner, cv_split(self.cv, horizon)

    @abstractmethod
    def fit_members(self, bt: pl.DataFrame, panel: Panel) -> State:
        """Estimate combination parameters from member backtests."""

    @abstractmethod
    def aggregate(self, frame: pl.DataFrame, state: State, name: str) -> pl.DataFrame:
        """Combine aligned forecasts using the fitted parameters."""


class BaseNestedModel(ABC):
    """Fit independent child forecasters and combine their values on the same grid."""

    def replace(self, **changes: object) -> Self:
        """Return a combination with the selected members or settings changed."""
        return evolve(self, **changes)

    if TYPE_CHECKING:

        def inputs(self, panel: Panel) -> tuple[str, ...]:
            """Resolve the inputs of the nested models."""
            ...

    @abstractmethod
    def fit_members(self, panel: Panel, h: int, q: tuple[float, ...]) -> tuple[Fitted, ...]:
        """Train the child models and return their fits in prediction order."""

    @abstractmethod
    def reduce_values(self, values: pl.Expr) -> pl.Expr:
        """Reduce aligned member values to one forecast."""

    def panels(self, panel: Panel, fits: tuple[Fitted, ...]) -> tuple[Panel, ...]:
        """Choose the update panel for each fitted child."""
        return (panel,) * len(fits)

    def predict_members(
        self, fits: tuple[Fitted, ...], panel: Panel, h: int, q: tuple[float, ...], update: bool
    ) -> pl.DataFrame:
        """Predict each child and combine its values at each timestamp."""
        panels = self.panels(panel, fits) if update else (None,) * len(fits)
        parts = [
            inner.predict(h=h, quantiles=q, data=data)
            for inner, data in zip(fits, panels, strict=True)
        ]
        values = pl.col("pred", *qcols(parts[0]))
        return pl.concat(parts).group_by(*panel.keys, panel.time).agg(self.reduce_values(values))
