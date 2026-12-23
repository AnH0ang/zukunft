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
from .projection import distribute, empirical_risk, project_forecasts, shrink_covariance

__all__ = ["reconcile"]

ReconciliationMethod = Literal[
    "bottom_up",
    "top_down",
    "middle_out",
    "ols",
    "wls_struct",
    "wls_var",
    "mint_shrink",
    "mint_cov",
    "emint",
    "erm",
    "erm_reg",
    "erm_reg_bu",
]
Shares = Literal["historical", "average_proportions", "forecast"]
IntervalsMethod = Literal["normality", "bootstrap", "permbu"]
CovarianceType = Literal["diagonal", "full", "shrink"]

_ERM = ("erm", "erm_reg", "erm_reg_bu")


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
    lambda_reg: float
    intervals_method: IntervalsMethod | None
    covariance_type: CovarianceType


@frozen
class Reconciliation:
    hier: Hierarchy
    method: ReconciliationMethod
    nonnegative: bool
    shares: Shares
    level: tuple[str, ...] = field(converter=name_tuple)
    lambda_reg: float = 0.01
    intervals_method: IntervalsMethod | None = None
    covariance_type: CovarianceType = "diagonal"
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
        if not np.isfinite(self.lambda_reg) or self.lambda_reg < 0:
            raise ValueError("lambda_reg must be finite and nonnegative")
        if self.shares not in get_args(Shares):
            raise ValueError(
                "Reconciliation shares must be historical, average_proportions or forecast"
            )
        if self.intervals_method is not None and self.intervals_method not in get_args(
            IntervalsMethod
        ):
            raise ValueError("intervals_method must be normality, bootstrap or permbu")
        if self.covariance_type not in get_args(CovarianceType):
            raise ValueError("covariance_type must be diagonal, full or shrink")
        if self.covariance_type != "diagonal" and self.intervals_method != "normality":
            raise ValueError("covariance_type requires normality")
        if self.intervals_method == "permbu" and self.method != "bottom_up":
            raise ValueError("permbu requires bottom_up reconciliation")
        if self.method in {"top_down", "middle_out"} or self.intervals_method == "permbu":
            levels = self.hier.levels
            # Static dimensions are part of every bottom identity.
            nesting = (*levels[:-1], self.hier.dimensions)
            if any(not set(a) <= set(b) for a, b in pairwise(nesting)):
                name = "permbu" if self.intervals_method == "permbu" else self.method
                raise ValueError(f"{name} needs nested hierarchy levels")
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
            if self.method in ("wls_var", "mint_shrink", "mint_cov", "emint", *_ERM):
                residuals = fitted.residuals()
            elif self.method in ("top_down", "middle_out") and self.shares != "forecast":
                source = self.hier.levels[0] if self.method == "top_down" else self.level
                history = historical_totals(
                    self.hier,
                    fitted._history,
                    schema["level"],
                    average_within=source if self.shares == "average_proportions" else None,
                )

        pieces = []
        for block in data.partition_by(groups) if groups else [data]:
            index = shared or SummingMatrix.from_frame(self.hier, block, steps)
            ordered = block.join(index.nodes, on=index.keys, nulls_equal=True).sort("_i", *steps)
            values = ordered["pred"].to_numpy().reshape(len(index.nodes), -1)
            if self.method in ("top_down", "middle_out"):
                bottoms = self._allocate(index, values, history)
            else:
                bottoms = self._project(index, values, block, residuals, fitted)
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

    def _project(
        self,
        index: SummingMatrix,
        values: np.ndarray,
        block: pl.DataFrame,
        residuals: pl.DataFrame | None,
        fitted: Fitted | None,
    ) -> np.ndarray:
        leaves = index.leaves["_i"].to_numpy()
        if self.method == "ols":
            return project_forecasts(index.matrix, leaves, values, np.ones(len(index.nodes)))
        if self.method == "wls_struct":
            return project_forecasts(index.matrix, leaves, values, index.matrix.sum(1))
        assert fitted is not None and residuals is not None
        columns = ["pred", "actual"] if self.method in ("emint", *_ERM) else ["residual"]
        time = fitted.panel.time
        aligned = (
            residuals.filter(pl.col("model") == block["model"][0])
            .join(index.nodes, on=index.keys, nulls_equal=True)
            .select(time, "_i", *columns)
            .drop_nulls()
            .drop_nans()
            .filter(pl.len().over(time) == len(index.nodes))
            .sort(time, "_i")
        )
        if self.method in _ERM:
            if aligned.is_empty():
                raise ValueError(f"{self.method} requires at least one aligned validation date")
            # A sample path adds columns to values, but no validation dates.
            h = block[time].n_unique()
            recent = aligned.tail(h * len(index.nodes))
            design = recent["pred"].to_numpy().reshape(-1, len(index.nodes))
            actual = recent["actual"].to_numpy().reshape(design.shape)
            return empirical_risk(
                index.matrix,
                leaves,
                values,
                design.T,
                actual.T,
                lambda_reg=0.0 if self.method == "erm" else self.lambda_reg,
                bottom_up=self.method == "erm_reg_bu",
            )
        if len(aligned) < 2 * len(index.nodes):
            raise ValueError(f"{self.method} requires at least two aligned residuals")
        if self.method == "emint":
            # Estimate the map to bottom observations directly, including for
            # rank-deficient forecasts. Avoid forming the normal equations.
            design = aligned["pred"].to_numpy().reshape(-1, len(index.nodes))
            targets = aligned["actual"].to_numpy().reshape(design.shape)[:, leaves]
            projection: np.ndarray = np.linalg.lstsq(design, targets, rcond=None)[0].T
            return projection @ values
        errors = aligned["residual"].to_numpy().reshape(-1, len(index.nodes)).T
        if self.method == "mint_shrink":
            weights = shrink_covariance(errors)
        elif self.method == "mint_cov":
            weights = np.atleast_2d(np.cov(errors))
        else:
            weights = (errors**2).mean(axis=1) + 2e-8
        return project_forecasts(index.matrix, leaves, values, weights)


def reconcile(
    hier: Hierarchy,
    method: ReconciliationMethod = "bottom_up",
    *,
    nonnegative: bool = False,
    shares: Shares = "historical",
    level: Names = None,
    lambda_reg: float = 0.01,
    intervals_method: IntervalsMethod | None = None,
    covariance_type: CovarianceType = "diagonal",
) -> Reconciliation:
    """Make forecasts agree across a hierarchy.

    Parameters
    ----------
    hier
        Hierarchy used to aggregate the panel.
    method
        The default sums the bottom series. Use mint_cov for sample covariance,
        mint_shrink for shrinkage or emint to regress bottom observations on
        one-step forecasts from all levels. ERM minimizes squared error at
        all levels on the most recent aligned dates up to the forecast horizon.
    nonnegative
        Constrain the reconciled bottom series to nonnegative values.
    shares
        Allocate by historical totals, average_proportions (mean share over
        periods with nonzero totals), or forecast proportions.
    level
        Columns identifying the starting level for middle-out reconciliation.
    lambda_reg
        L1 penalty on the projection coefficients for erm_reg, or on their
        deviations from bottom-up for erm_reg_bu. Zero gives unpenalized ERM.
    intervals_method
        By default reconcile paths from the forecaster's uncertainty model.
        Use "bootstrap" for joint blocks of historical errors or "normality"
        for Gaussian draws scaled by each model's native 80% interval.
        For nested bottom-up forecasts, "permbu" reorders Gaussian draws
        using residual ranks at each level. Quantiles summarize the final
        coherent paths and need not add up.
    covariance_type
        For "normality", choose independent shocks ("diagonal") or estimate
        residual correlations directly ("full") or with shrinkage ("shrink").

    Returns
    -------
    Reconciliation
        The final adjustment in the forecaster pipeline.
    """
    return Reconciliation(
        hier, method, nonnegative, shares, level, lambda_reg, intervals_method, covariance_type
    )
