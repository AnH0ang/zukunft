"""Flag labels to exclude from training and scoring."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from datetime import date

import polars as pl
from attrs import field, frozen

from zukunft.frames import expr_eq
from zukunft.panel import Panel

from .pipeline import Stage

__all__ = ["censor", "mask"]


class BaseExclusion(Stage, ABC):
    excludes_labels = True

    @abstractmethod
    def condition(self, panel: Panel) -> pl.Expr:
        """Identify rows excluded from training and scoring."""

    def apply(self, panel: Panel, history: pl.LazyFrame) -> pl.LazyFrame:
        prior = pl.col("_zk_flag") if "_zk_flag" in history.collect_schema() else pl.lit(False)
        return history.with_columns((prior | self.condition(panel)).alias("_zk_flag"))


@frozen
class Censor(BaseExclusion):
    kind = "censor"
    when: pl.Expr = field(eq=expr_eq, hash=False)

    def condition(self, panel: Panel) -> pl.Expr:
        return self.when.fill_null(False)


def censor(*, when: pl.Expr, name: str = "censor") -> Censor:
    """Exclude matched rows as labels while retaining the records.

    Parameters
    ----------
    when
        Boolean expression identifying censored rows.
    name
        Unique stage name.

    Returns
    -------
    Stage
        A censoring stage.

    Examples
    --------
    >>> stage = censor(when=pl.col("stock") == 0)
    """
    return Censor(name, when)


@frozen
class Mask[T: (int, date, str)](BaseExclusion):
    kind = "mask"
    start: T
    end: T

    def __attrs_post_init__(self) -> None:
        if self.end < self.start:
            raise ValueError("mask requires start <= end.")

    def condition(self, panel: Panel) -> pl.Expr:
        return (
            pl.col(panel.time)
            .is_between(pl.lit(self.start).cast(panel.dtype), pl.lit(self.end).cast(panel.dtype))
            .fill_null(False)
        )


def mask[T: (int, date, str)](start: T, end: T, *, name: str = "mask") -> Mask[T]:
    """Exclude an inclusive time span from training labels and scoring.

    Parameters
    ----------
    start
        First excluded timestamp, inclusive.
    end
        Last excluded timestamp, inclusive.
    name
        Unique stage name.

    Returns
    -------
    Stage
        A time mask.

    Examples
    --------
    >>> stage = mask(10, 12)
    """
    return Mask(name, start, end)


def flags(stages: Sequence[Stage], panel: Panel) -> pl.LazyFrame:
    """Evaluate every exclusion against the original observations."""
    conditions = [stage.condition(panel) for stage in stages if isinstance(stage, BaseExclusion)]
    return panel.frame.select(
        *panel.keys, panel.time, pl.any_horizontal(conditions or [pl.lit(False)]).alias("_zk_flag")
    )
