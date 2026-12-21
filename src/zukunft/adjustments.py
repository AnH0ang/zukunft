"""Postprocessing of predictions on the original scale."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import polars as pl

from ._utils import Frame, Names, Spec, collect, names, qcols

__all__ = ["clip", "round", "multiplier", "reconcile"]


@dataclass(frozen=True)
class Adjustment(Spec):
    """Configure a postprocessing stage.

    Parameters
    ----------
    kind
        Name of the adjustment.
    lower
        Minimum allowed value. Omit for no lower bound.
    upper
        Maximum allowed value. Omit for no upper bound.
    decimals
        Number of decimal places for rounding.
    by
        Columns defining independent multiplier groups.
    cv
        Inner validation schedule or number of expanding folds.

    Returns
    -------
    Adjustment
        An immutable adjustment specification.

    Examples
    --------
    >>> Adjustment("round").decimals
    0
    """

    kind: str
    lower: float | None = None
    upper: float | None = None
    decimals: int = 0
    by: tuple[str, ...] = ()
    cv: Any = None

    def apply(self, pred: Frame, state: pl.DataFrame | None = None) -> Frame:
        """Apply the same adjustment to point forecasts and quantiles.

        Parameters
        ----------
        pred
            Eager or lazy forecast frame.
        state
            Fitted group multipliers when the adjustment requires them.

        Returns
        -------
        pl.DataFrame or pl.LazyFrame
            Forecast frame with adjusted point and quantile columns.

        Examples
        --------
        >>> clip(lower=0).apply(pl.DataFrame({"pred": [-2.]})).item()
        0.0
        """
        lf = pred.lazy()
        cols = pl.col("pred", *qcols(pred))
        if self.kind == "clip":
            return collect(pred, lf.with_columns(cols.clip(self.lower, self.upper)))
        if self.kind == "round":
            return collect(pred, lf.with_columns(cols.round(self.decimals)))
        if state is None:
            raise ValueError("multiplier requires fitted state")
        return collect(
            pred,
            lf.join(state.lazy(), on=["model", *self.by], how="left", nulls_equal=True)
            .with_columns(cols * pl.col("_factor"))
            .drop("_factor"),
        )


def clip(lower: float | None = None, upper: float | None = None) -> Adjustment:
    """Bound points, quantiles and paths.

    Parameters
    ----------
    lower
        Minimum allowed value. Omit for no lower bound.
    upper
        Maximum allowed value. Omit for no upper bound.

    Returns
    -------
    Adjustment
        A clipping stage on the original target scale.

    Examples
    --------
    >>> data = pl.DataFrame({"pred": [-3., 2., 12.]})
    >>> clip(0, 10).apply(data)["pred"].to_list()
    [0.0, 2.0, 10.0]
    """
    if lower is not None and upper is not None and upper < lower:
        raise ValueError("clip upper must be at least lower")
    return Adjustment("clip", lower, upper)


def round(decimals: int = 0) -> Adjustment:
    """Round forecasts to the given number of decimal places.

    Parameters
    ----------
    decimals
        Digits to keep after the decimal point. Zero rounds to whole numbers.

    Returns
    -------
    Adjustment
        A rounding stage applied after inverse transformations.

    Examples
    --------
    >>> round(1).apply(pl.DataFrame({"pred": [1.23]})).item()
    1.2
    """
    return Adjustment("round", decimals=decimals)


def multiplier(by: Names = None, cv: Any = 3) -> Adjustment:
    """Learn a group-wise ratio of observed to forecast totals.

    Parameters
    ----------
    by
        Optional grouping columns in addition to the model.
    cv
        Inner split or number of expanding folds.

    Returns
    -------
    Adjustment
        A stage that rescales forecasts using held-out errors.

    Examples
    --------
    >>> multiplier(by="store", cv=4).by
    ('store',)
    """
    return Adjustment("multiplier", by=tuple(names(by)), cv=cv)


def reconcile(
    hier: Any,
    method: str = "bottom_up",
    *,
    nonnegative: bool = False,
    shares: str = "historical",
    level: Names = None,
) -> Any:
    """Make forecasts agree across a hierarchy.

    Parameters
    ----------
    hier
        Hierarchy used to aggregate the panel.
    method
        Reconciliation algorithm. The default sums the bottom-level series.
    nonnegative
        Constrain the reconciled bottom series to nonnegative values.
    shares
        Historical or forecast proportions for disaggregation.
    level
        Columns identifying the starting level for middle-out reconciliation.

    Returns
    -------
    Reconciliation
        The final adjustment in the forecaster pipeline.

    Examples
    --------
    >>> from zukunft import Hierarchy
    >>> reconcile(Hierarchy([], ["store"])).method
    'bottom_up'
    """
    from .hierarchy import Reconciliation

    return Reconciliation(hier, method, nonnegative, shares, tuple(names(level)))
