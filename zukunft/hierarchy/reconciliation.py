"""Select and apply the reconciliation method for a hierarchy."""

from __future__ import annotations

from itertools import pairwise
from typing import ClassVar, Literal, Protocol, Self, TypedDict, Unpack, get_args

import numpy as np
import polars as pl
from attrs import evolve, field, frozen

from zukunft.frames import Frame, Names, collect, name_tuple, qcols
from zukunft.panel import Panel

from .aggregation import Hierarchy
from .forecasts import SummingMatrix, bottom_up, historical_totals
from .projection import distribute, project_forecasts, shrink_covariance

__all__ = ["reconcile"]

ReconciliationMethod = Literal[
    "bottom_up", "top_down", "middle_out", "ols", "wls_struct", "wls_var", "mint_shrink"
]
Shares = Literal["historical", "forecast"]


class Fitted(Protocol):
    panel: Panel
    _history: Panel

    def residuals(self) -> pl.DataFrame: ...


class ReconciliationChanges(TypedDict, total=False):
    hier: Hierarchy
    method: ReconciliationMethod
    nonnegative: bool
    shares: Shares
    level: Names


@frozen
class Reconciliation:
    hier: Hierarchy
    method: ReconciliationMethod
    nonnegative: bool
    shares: Shares
    level: tuple[str, ...] = field(converter=name_tuple)
    kind = "reconcile"
    _constraint = True
    reconciles: ClassVar[Literal[True]] = True

    def replace(self, **changes: Unpack[ReconciliationChanges]) -> Self:
        """Return a reconciliation with the new settings checked against its hierarchy."""
        return evolve(self, **changes)

    def adjust(self, frame: pl.DataFrame, panel: Panel, fitted: Fitted) -> pl.DataFrame:
        """Apply the fitted reconciliation to each forecast group."""
        return self.apply(frame, fitted=fitted)

    def __attrs_post_init__(self) -> None:
        if self.method not in get_args(ReconciliationMethod):
            raise ValueError("Unknown reconciliation method")
        if self.shares not in get_args(Shares):
            raise ValueError("Reconciliation shares must be historical or forecast")
        if self.method in {"top_down", "middle_out"}:
            levels = self.hier.levels
            # Static dimensions are part of every bottom identity.
            nesting = (*levels[:-1], self.hier.dimensions)
            if any(not set(a) <= set(b) for a, b in pairwise(nesting)):
                raise ValueError(f"{self.method} needs nested hierarchy levels")
            if self.method == "middle_out" and self.level not in levels[1:-1]:
                raise ValueError("middle_out requires an intermediate level")

    def apply[F: Frame](self, pred: F, *, fitted: Fitted | None = None) -> F:
        """Project each model and cutoff independently onto coherent forecasts."""
        if fitted is None and self.method not in ("bottom_up", "ols", "wls_struct"):
            raise ValueError(f"{self.method} needs fitted history or residuals")
        if qcols(pred):
            raise ValueError("Reconcile joint sample paths before computing quantiles")

        schema = pred.collect_schema()
        if "level" not in schema:
            raise ValueError("reconcile needs an aggregated panel with a level column")
        groups = [k for k in ("model", "cutoff", "scenario", "fold") if k in schema]
        exclude = {*self.hier.dimensions, "level", *groups, "pred", "actual"}
        steps = [k for k in schema if k not in exclude]
        if self.method == "bottom_up":
            return bottom_up(self.hier, pred, [*groups, *steps], self.nonnegative)

        data = pred.lazy().collect().with_row_index("_row")
        if data.is_empty():
            return pred

        # An eager forecast has the same nodes in every group. Build its matrix once.
        shared = None
        if isinstance(pred, pl.DataFrame):
            shared = SummingMatrix.from_frame(self.hier, data, [*groups, *steps])

        history = residuals = None
        if fitted is not None:
            if self.method in ("wls_var", "mint_shrink"):
                residuals = fitted.residuals()
            elif self.method in ("top_down", "middle_out") and self.shares == "historical":
                history = historical_totals(self.hier, fitted._history, schema["level"])

        pieces = []
        for block in data.partition_by(groups) if groups else [data]:
            index = shared or SummingMatrix.from_frame(self.hier, block, steps)
            ordered = block.join(index.nodes, on=index.keys, nulls_equal=True).sort("_i", *steps)
            values = ordered["pred"].to_numpy().reshape(len(index.nodes), -1)
            if self.method in ("top_down", "middle_out"):
                bottoms = self._allocate(index, values, history)
            else:
                weights = self._weights(index, block, residuals, fitted)
                bottoms = project_forecasts(
                    index.matrix, index.leaves["_i"].to_numpy(), values, weights
                )
            if self.nonnegative:
                bottoms = bottoms.clip(min=0)
            pieces.append(ordered.with_columns(pl.Series("pred", (index.matrix @ bottoms).ravel())))
        return collect(pred, pl.concat(pieces).sort("_row").select(schema.names()).lazy())

    def _allocate(
        self, index: SummingMatrix, values: np.ndarray, history: pl.DataFrame | None
    ) -> np.ndarray:
        from scipy.sparse import csr_array

        levels = self.hier.levels
        source = levels[0] if self.method == "top_down" else self.level
        parents = index.rows(source)
        totals = values[parents]
        if history is not None:
            aligned = index.leaves.join(
                history, on=index.keys, nulls_equal=True, maintain_order="left"
            )
            allocation = aligned["_total"].to_numpy()[:, None]
            return distribute(totals, csr_array(index.matrix[parents, :]), allocation)

        # Forecast shares depend on each level's base forecasts, which can disagree
        # with the sum of their leaves. Distribute one level at a time.
        for level in levels[levels.index(source) + 1 :]:
            children = index.rows(level)
            overlap = index.matrix[parents, :] @ csr_array(index.matrix[children, :]).T
            totals = distribute(totals, (overlap > 0).astype(float), values[children])
            parents = children
        return totals

    def _weights(
        self,
        index: SummingMatrix,
        block: pl.DataFrame,
        residuals: pl.DataFrame | None,
        fitted: Fitted | None,
    ) -> np.ndarray:
        if self.method == "ols":
            return np.ones(len(index.nodes))
        if self.method == "wls_struct":
            return index.matrix.sum(1)
        assert fitted is not None and residuals is not None
        aligned = (
            residuals.filter(pl.col("model") == block["model"][0])
            .join(index.nodes, on=index.keys, nulls_equal=True)
            .pivot(on="_i", index=fitted.panel.time, values="residual")
            .select([str(i) for i in range(len(index.nodes))])
            .drop_nulls()
        )
        if len(aligned) < 2:
            raise ValueError(f"{self.method} requires at least two aligned residuals")
        errors = aligned.to_numpy().T
        if self.method == "mint_shrink":
            return shrink_covariance(errors)
        return (errors**2).mean(axis=1) + 2e-8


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
    return Reconciliation(hier, method, nonnegative, shares, level)
