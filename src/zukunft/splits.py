"""Panel-wide rolling origin schedules."""

from __future__ import annotations

from typing import TYPE_CHECKING, Self, TypedDict, Unpack

import polars as pl
from attrs import evolve, frozen

if TYPE_CHECKING:
    from .panel import Panel

__all__ = ["Split", "expanding", "sliding", "holdout"]
Length = int | str


class SplitOptions(TypedDict, total=False):
    h: Length
    folds: int
    stride: Length | None
    gap: Length
    history: Length | None


@frozen
class Split:
    """Schedule forecasts from the oldest to the most recent validation period.

    Parameters
    ----------
    h
        Number of steps to score in each validation period.
    folds
        Number of validation periods.
    stride
        Steps between successive cutoffs. Defaults to h.
    history
        Length of history to retain before each cutoff.
    gap
        Number of unscored steps between training and validation.

    Returns
    -------
    Split
        A schedule accepted by backtest and inner validation stages.

    Examples
    --------
    >>> Split(h=7, folds=3).h
    7
    """

    h: Length
    folds: int
    stride: Length | None = None
    gap: Length = 0
    history: Length | None = None

    def replace(self, **changes: Unpack[SplitOptions]) -> Self:
        """Return a copy with the named settings changed."""
        return evolve(self, **changes)

    def __attrs_post_init__(self) -> None:
        """Validate lengths and the number of folds."""
        if (
            self.folds < 1
            or any(isinstance(v, int) and v <= 0 for v in (self.h, self.stride, self.history))
            or isinstance(self.gap, int)
            and self.gap < 0
        ):
            raise ValueError("split requires positive folds and lengths and a nonnegative gap")

    def cutoffs(self, panel: Panel) -> pl.DataFrame:
        """Collect fold numbers and timestamps without training models.

        Parameters
        ----------
        panel
            Source panel whose latest cutoff anchors the final validation period.

        Returns
        -------
        pl.DataFrame
            Zero-based fold numbers and their cutoff timestamps.

        Examples
        --------
        >>> from zukunft import datasets
        >>> data = datasets.synthetic(1, 20, h=3, freq="1i")
        >>> expanding(3, folds=2).cutoffs(data.panel)["cutoff"].to_list()
        [13, 16]
        """
        from .panel import offset, steps

        n = steps(self.h, panel.freq) + (steps(self.gap, panel.freq) if self.gap else 0)
        stride = steps(self.stride or self.h, panel.freq)
        if panel.cutoff in (None, "series", "latest"):
            # Only the latest timestamp is needed. A max over the per-series
            # maxima gives exactly the same value as this single reduction.
            end = panel.frame.select(
                pl.col(panel.time).filter(pl.col(panel.target).is_not_null()).max().alias("cutoff")
            ).collect()
        else:
            end = panel.cutoffs().select(pl.col("cutoff").max()).collect()
        if end.item() is None:
            raise ValueError("split requires at least one target")
        values = end.select(
            [
                offset(pl.col("cutoff"), -n - i * stride, panel.freq).alias(str(i))
                for i in reversed(range(self.folds))
            ]
        )
        return values.unpivot(value_name="cutoff").select(
            pl.int_range(pl.len(), dtype=pl.UInt32).alias("fold"), "cutoff"
        )


def cv_split(cv: int | Split, h: int) -> Split:
    """Resolve a fold count to an expanding split or reuse the supplied schedule."""
    return expanding(h, cv) if isinstance(cv, int) else cv


def expanding(h: Length, folds: int, stride: Length | None = None, gap: Length = 0) -> Split:
    """Use all history up to each cutoff.

    Parameters
    ----------
    h
        Number of steps to score in each validation period.
    folds
        Number of validation periods.
    stride
        Steps between successive cutoffs. Defaults to h.
    gap
        Number of unscored steps between training and validation.

    Returns
    -------
    Split
        A schedule accepted by backtest and inner validation stages.

    Examples
    --------
    >>> expanding(h=7, folds=4, gap=2).gap
    2
    """
    return Split(h, folds, stride, gap)


def sliding(
    h: Length, folds: int, history: Length, stride: Length | None = None, gap: Length = 0
) -> Split:
    """Restrict each training fold to the last history steps.

    Parameters
    ----------
    h
        Number of steps to score in each validation period.
    folds
        Number of validation periods.
    stride
        Steps between successive cutoffs. Defaults to h.
    history
        Length of history to retain before each cutoff.
    gap
        Number of unscored steps between training and validation.

    Returns
    -------
    Split
        A schedule accepted by backtest and inner validation stages.

    Examples
    --------
    >>> sliding(h=7, folds=4, history=28).history
    28
    """
    return Split(h, folds, stride, gap, history)


def holdout(h: Length, gap: Length = 0) -> Split:
    """Reserve the last h steps for scoring.

    Parameters
    ----------
    h
        Number of steps to score in each validation period.
    gap
        Number of unscored steps between training and validation.

    Returns
    -------
    Split
        A schedule accepted by backtest and inner validation stages.

    Examples
    --------
    >>> holdout(h=14).folds
    1
    """
    return Split(h, 1, gap=gap)
