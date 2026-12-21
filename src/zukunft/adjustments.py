"""Postprocessing of predictions on the original scale."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar, Literal, Self

import polars as pl
from attrs import evolve, field, frozen

from .base.frames import F, Names, collect, name_tuple, qcols
from .evaluation import with_static
from .panel import Panel

if TYPE_CHECKING:
    from .forecaster import Fitted, Forecaster
    from .hierarchy import Hierarchy, Reconciliation, ReconciliationMethod, Shares
    from .splits import Split

__all__ = ["clip", "round", "multiplier", "reconcile"]


class Adjustment(ABC):
    """Point and interval adjustment on the original target scale."""

    kind: ClassVar[str]
    _constraint: ClassVar[bool] = True
    reconciles: ClassVar[Literal[False]] = False

    def replace(self, **changes: object) -> Self:
        """Return an adjustment with the selected settings changed."""
        return evolve(self, **changes)

    def adjust(self, frame: pl.DataFrame, panel: Panel, fitted: Fitted) -> pl.DataFrame:
        return self.apply(frame)

    def apply(self, pred: F, state: pl.DataFrame | None = None) -> F:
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
        cols = pl.col("pred", *qcols(pred))
        return collect(pred, self.apply_frame(pred.lazy(), cols, state))

    @abstractmethod
    def apply_frame(
        self, lf: pl.LazyFrame, cols: pl.Expr, state: pl.DataFrame | None
    ) -> pl.LazyFrame: ...


@frozen
class Clip(Adjustment):
    kind = "clip"
    lower: float | None = None
    upper: float | None = None

    def __attrs_post_init__(self) -> None:
        if self.lower is not None and self.upper is not None and self.upper < self.lower:
            raise ValueError("clip upper must be at least lower")

    def apply_frame(
        self, lf: pl.LazyFrame, cols: pl.Expr, state: pl.DataFrame | None
    ) -> pl.LazyFrame:
        return lf.with_columns(cols.clip(self.lower, self.upper))


@frozen
class Round(Adjustment):
    kind = "round"
    decimals: int = 0

    def apply_frame(
        self, lf: pl.LazyFrame, cols: pl.Expr, state: pl.DataFrame | None
    ) -> pl.LazyFrame:
        return lf.with_columns(cols.round(self.decimals))


@frozen
class Multiplier(Adjustment):
    kind = "multiplier"
    _constraint = False
    by: tuple[str, ...] = field(default=(), converter=name_tuple)
    cv: int | Split = 3

    def calibration(self, fc: Forecaster) -> Forecaster:
        from .uncertainty import point_only

        return fc.replace(adjustments=(), uncertainty=point_only())

    def fit(self, bt: pl.DataFrame, panel: Panel) -> pl.DataFrame:
        bt = with_static(bt, panel, self.by)
        return bt.group_by("model", *self.by).agg(
            (pl.col("actual").sum() / pl.col("pred").sum().replace(0, None))
            .fill_null(1)
            .alias("_factor")
        )

    def adjust(self, frame: pl.DataFrame, panel: Panel, fitted: Fitted) -> pl.DataFrame:
        grouped = with_static(frame, panel, self.by)
        return self.apply(grouped, fitted.state.get(self.kind)).select(frame.columns)

    def apply_frame(
        self, lf: pl.LazyFrame, cols: pl.Expr, state: pl.DataFrame | None
    ) -> pl.LazyFrame:
        if state is None:
            raise ValueError("multiplier requires fitted state")
        return (
            lf.join(
                state.lazy(),
                on=["model", *self.by],
                how="left",
                nulls_equal=True,
                maintain_order="left",
            )
            .with_columns(cols * pl.col("_factor"))
            .drop("_factor")
        )


def clip(lower: float | None = None, upper: float | None = None) -> Clip:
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
    return Clip(lower, upper)


def round(decimals: int = 0) -> Round:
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
    return Round(decimals)


def multiplier(by: Names = None, cv: int | Split = 3) -> Multiplier:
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
    return Multiplier(by=by, cv=cv)


def reconcile(
    hier: Hierarchy,
    method: ReconciliationMethod = "bottom_up",
    *,
    nonnegative: bool = False,
    shares: Shares = "historical",
    level: Names = None,
) -> Reconciliation:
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

    return Reconciliation(hier, method, nonnegative, shares, level)
