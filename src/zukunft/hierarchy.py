"""Hierarchical and crossed groupings and forecast reconciliation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, ClassVar, Literal, Protocol, Self, TypedDict, Unpack, get_args

import numpy as np
import polars as pl
from attrs import evolve, field, frozen

from .base.frames import F, Names, collect, name_tuple, qcols
from .panel import Panel

if TYPE_CHECKING:
    from scipy.sparse import csr_array

__all__ = ["Hierarchy"]

Reduction = Literal["sum", "mean", "max", "min", "first", "last", "median"]
Aggregation = Reduction | pl.Expr
ReconciliationMethod = Literal[
    "bottom_up", "top_down", "middle_out", "ols", "wls_struct", "wls_var", "mint_shrink"
]
Shares = Literal["historical", "forecast"]


def level_label(level: Sequence[str]) -> str:
    return "/".join(level) or "total"


@frozen(init=False)
class Hierarchy:
    """Specify levels of aggregation, ending with the original panel keys.

    Parameters
    ----------
    levels
        Column groups from the highest level down to the panel keys. An empty group is the grand total.

    Returns
    -------
    Hierarchy
        Grouping specification for aggregation and reconciliation.

    Examples
    --------
    >>> import zukunft as zk
    >>> d = zk.datasets.air_passengers()
    >>> zk.Hierarchy([], ['id']).matrix(d.panel).height
    2
    """

    levels: tuple[tuple[str, ...], ...]

    def __init__(self, *levels: Sequence[str]):
        groups = tuple(map(name_tuple, levels))
        if not groups or not groups[-1] or len(set(groups)) != len(groups):
            raise ValueError("Hierarchy needs unique levels ending in nonempty bottom keys")
        if len(set(map(level_label, groups))) != len(groups):
            raise ValueError("Hierarchy level labels must be unique. Rename ambiguous columns.")
        if any(len(set(g)) != len(g) for g in groups):
            raise ValueError("Duplicate column within hierarchy level")
        self.__attrs_init__(groups)

    def replace(self, *, levels: Sequence[Sequence[str]]) -> Hierarchy:
        """Return a new hierarchy with the specified levels.

        Parameters
        ----------
        levels
            Grouping columns in order from top to bottom.

        Returns
        -------
        Hierarchy
            A new specification with validated levels.

        Examples
        --------
        >>> hierarchy = Hierarchy([], ["store"])
        >>> hierarchy.replace(levels=[[], ["region"], ["store"]]).dimensions
        ('store', 'region')
        """
        return Hierarchy(*levels)

    @property
    def dimensions(self) -> tuple[str, ...]:
        """All identities needed to address series at every level."""
        return tuple(
            dict.fromkeys((*self.levels[-1], *(v for level in self.levels for v in level)))
        )

    def links(self, base: pl.LazyFrame) -> pl.LazyFrame:
        """Map each bottom series to its parent at every aggregation level."""
        dims = self.dimensions
        return pl.concat(
            [
                base.select(
                    pl.lit(level_label(level), dtype=pl.Categorical).alias("level"),
                    *(
                        pl.col(c)
                        if c in level or level == self.levels[-1]
                        else pl.lit(None).cast(base.collect_schema()[c]).alias(c)
                        for c in dims
                    ),
                    *(pl.col(c).alias(f"bottom_{c}") for c in self.levels[-1]),
                )
                for level in self.levels
            ]
        )

    def matrix(self, panel: Panel) -> pl.DataFrame:
        """Return one row per nonzero entry in the summing matrix.

        Parameters
        ----------
        panel
            Bottom-level panel or the result of aggregating it with this hierarchy.

        Returns
        -------
        pl.DataFrame
            Each row links a node to one bottom series. The bottom keys use the
            prefix ``bottom_``. Missing node dimensions are null.

        Examples
        --------
        >>> import zukunft as zk
        >>> panel = zk.datasets.synthetic(n_series=3).panel
        >>> Hierarchy([], ["id"]).matrix(panel).height
        6
        """
        frame = panel.frame
        if panel._hierarchy is not None:
            if panel._hierarchy != self:
                raise ValueError("Use the hierarchy that created the aggregate panel")
            frame = frame.filter(pl.col("level") == level_label(self.levels[-1]))
        return (
            self.links(frame.select(self.dimensions).unique())
            .sort("level", *self.dimensions, *(f"bottom_{c}" for c in self.levels[-1]))
            .collect()
        )

    def aggregate_panel(
        self,
        panel: Panel,
        method: Aggregation = "sum",
        covariates: Mapping[str, Aggregation] | None = None,
    ) -> Panel:
        """Build grouping sets as a lazy concatenation of reductions."""
        if self.levels[-1] != panel.keys or not set(self.dimensions) <= set(
            (*panel.keys, *panel.static)
        ):
            raise ValueError(
                "Hierarchy must end with panel.keys and use only key or static columns"
            )
        covariates = covariates or {}
        dims = self.dimensions
        cols = [c for c in (*panel.known, *panel.observed, *panel.static) if c not in dims]
        if panel.weight:
            cols.append(panel.weight)
        if set(covariates) - set(cols):
            raise ValueError("Declare aggregation rules only for non-grouping covariates")
        schema = panel.frame.collect_schema()
        frames = []
        for level in self.levels:
            if level == self.levels[-1]:
                frame = panel.frame
            else:
                exprs = [reduce_values(panel.target, method)]
                exprs.extend(reduce_values(c, covariates[c]) for c in cols if c in covariates)
                frame = panel.frame.group_by(*level, panel.time).agg(exprs)
            existing = frame.collect_schema()
            frames.append(
                frame.select(
                    *[
                        (pl.col(c) if c in existing else pl.lit(None, dtype=schema[c]).alias(c))
                        for c in (*dims, panel.time, panel.target, *cols)
                    ],
                    pl.lit(level_label(level), dtype=pl.Categorical).alias("level"),
                )
            )
        return panel.replace(
            frame=pl.concat(frames, how="vertical_relaxed"),
            keys=(*dims, "level"),
            static=tuple(c for c in panel.static if c not in dims),
            _hierarchy=self,
            _omitted=tuple(c for c in cols if c not in covariates),
        )


def reduce_values(name: str, rule: Aggregation) -> pl.Expr:
    if isinstance(rule, pl.Expr):
        return rule.alias(name)
    if rule not in get_args(Reduction):
        raise ValueError(f"Unknown aggregation {rule} for {name}")
    col = pl.col(name)
    expr = getattr(col, rule)()
    return pl.when(col.count() > 0).then(expr).alias(name)


def shrink_covariance(errors: np.ndarray) -> np.ndarray:
    centered = errors - errors.mean(axis=1, keepdims=True)
    cov = np.atleast_2d(np.cov(centered))
    std = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    z = centered / std[:, None]
    n = z.shape[1]
    corr = z @ z.T / (n - 1)
    var = (z**2 @ (z**2).T - n * (z @ z.T / n) ** 2) * n / (n - 1) ** 3
    np.fill_diagonal(var, 0)
    np.fill_diagonal(corr, 0)
    intensity = np.clip(var.sum() / max((corr**2).sum(), 1e-12), 0, 1)
    result = (1 - intensity) * cov
    np.fill_diagonal(result, np.maximum(np.diag(cov), 2e-8))
    return result


def distribute(parents: np.ndarray, members: csr_array, allocation: np.ndarray) -> np.ndarray:
    """Divide each parent among its immediate children, splitting zero totals evenly."""
    denominator = members.T @ (members @ allocation)
    tiny = np.abs(denominator) < 1e-8
    counts = members.T @ members.sum(axis=1)
    weights = np.where(tiny, 1 / counts[:, None], allocation / np.where(tiny, 1, denominator))
    return weights * (members.T @ parents)


def project_forecasts(
    matrix: csr_array, leaves: np.ndarray, values: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """Solve the weighted least-squares problem in terms of aggregate discrepancies."""
    from scipy.sparse import csr_array
    from scipy.sparse.linalg import splu

    size = values.shape[0]
    upper = np.setdiff1d(np.arange(size), leaves)
    if not len(upper):
        return values[leaves]

    def rows(indices: np.ndarray) -> csr_array:
        n = len(indices)
        return csr_array((np.ones(n), (np.arange(n), indices)), shape=(n, size))

    constraints = rows(upper) - matrix[upper, :] @ rows(leaves)
    discrepancies = constraints @ values
    if weights.ndim == 1:
        # Keep diagonal weight methods sparse, even with many bottom series.
        weighted = constraints.multiply(weights).tocsr()
        system = (weighted @ constraints.T).tocsc()
        corrections = splu(system).solve(discrepancies)
    else:
        weighted = constraints @ weights
        system = weighted @ constraints.T
        try:
            corrections = np.linalg.solve(system, discrepancies)
        except np.linalg.LinAlgError:
            corrections = np.linalg.lstsq(system, discrepancies, rcond=None)[0]
    return values[leaves] - weighted[:, leaves].T @ corrections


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
            if any(not set(a) <= set(b) for a, b in zip(nesting, nesting[1:])):
                raise ValueError(f"{self.method} needs nested hierarchy levels")
            if self.method == "middle_out" and self.level not in levels[1:-1]:
                raise ValueError("middle_out requires an intermediate level")

    def apply(self, pred: F, *, fitted: Fitted | None = None) -> F:
        """Project each model and cutoff independently onto coherent forecasts."""
        if fitted is None and self.method not in ("bottom_up", "ols", "wls_struct"):
            raise ValueError(f"{self.method} needs fitted history or residuals")
        if qcols(pred):
            raise ValueError("Reconcile joint sample paths before computing quantiles")
        schema = pred.collect_schema()
        dims = self.hier.dimensions
        keys = [*dims, "level"]
        if "level" not in schema:
            raise ValueError("reconcile needs an aggregated panel with a level column")
        groups = [k for k in ("model", "cutoff", "scenario", "fold") if k in schema]
        times = [k for k in schema if k not in {*keys, *groups, "pred", "actual"}]
        if isinstance(pred, pl.DataFrame) and len(pred):
            # All models must cover the same series at each time and sample.
            coordinates = [*groups, *times]
            row_count = pred.select(pl.struct(coordinates).n_unique()).item() if coordinates else 1
            nodes_in_frame = pred.select(keys).unique()
            if (
                len(nodes_in_frame) * row_count != len(pred)
                or pred.select(*keys, *coordinates).is_duplicated().any()
                or nodes_in_frame["level"].n_unique() != len(self.hier.levels)
            ):
                raise ValueError("reconcile requires every series at every step")
            if self.method == "bottom_up":
                base = nodes_in_frame.filter(pl.col("level") == level_label(self.hier.levels[-1]))
                # Counts alone miss a parent replaced by an unrelated node.
                # Compare the complete key sets, including null dimensions.
                expected = (
                    self.hier.links(base.lazy())
                    .select(keys)
                    .with_columns(pl.col("level").cast(schema["level"]))
                    .unique()
                    .sort(keys)
                    .collect()
                )
                if not expected.equals(nodes_in_frame.sort(keys)):
                    raise ValueError("reconcile requires every series at every step")
        bottom = pred.lazy().filter(pl.col("level") == level_label(self.hier.levels[-1]))
        if self.method == "bottom_up":
            if self.nonnegative:
                bottom = bottom.with_columns(pl.col("pred").clip(0))
            frames = []
            for level in self.hier.levels:
                by = [*(level if level != self.hier.levels[-1] else dims), *groups, *times]
                totals = (
                    bottom.group_by(by)
                    .agg(pl.col("pred").sum())
                    .with_columns(pl.lit(level_label(level), dtype=schema["level"]).alias("level"))
                )
                frames.append(
                    totals.with_columns(
                        pl.lit(None, dtype=schema[c]).alias(c) for c in dims if c not in by
                    ).select(*keys, *groups, *times, "pred")
                )
            result = (
                pred.lazy()
                .drop("pred")
                .join(
                    pl.concat(frames),
                    on=[*keys, *groups, *times],
                    how="left",
                    nulls_equal=True,
                    maintain_order="left",
                )
                .select(schema.names())
            )
            return collect(pred, result)
        from scipy.sparse import csr_array

        data = pred.lazy().collect().with_row_index("_row")
        residuals = (
            fitted.residuals()
            if fitted is not None and self.method in ("wls_var", "mint_shrink")
            else None
        )
        hist = None
        if (
            fitted is not None
            and self.shares == "historical"
            and self.method in ("top_down", "middle_out")
        ):
            p = fitted._history
            hist = (
                p.with_cutoff()
                .filter(pl.col(p.time) <= pl.col("cutoff"))
                .group_by(keys)
                .agg(pl.col(p.target).sum().alias("_total"))
                .with_columns(pl.col("level").cast(schema["level"]))
                .collect()
            )
        pieces = []
        if data.is_empty():
            return pred
        for block in data.partition_by(groups) if groups else [data]:
            nodes = block.select(keys).unique().sort(keys).with_row_index("_i")
            leaves = nodes.filter(pl.col("level") == level_label(self.hier.levels[-1]))
            lookup = leaves.select(
                *[pl.col(c).alias(f"bottom_{c}") for c in self.hier.levels[-1]]
            ).with_row_index("_j")
            links = (
                self.hier.links(leaves.lazy())
                .with_columns(pl.col("level").cast(schema["level"]))
                .collect()
                .join(nodes, on=keys, nulls_equal=True)
                .join(lookup, on=lookup.columns[1:], nulls_equal=True)
            )
            S = csr_array(
                (np.ones(len(links)), (links["_i"].to_numpy(), links["_j"].to_numpy())),
                shape=(len(nodes), len(leaves)),
            )
            indexed = block.join(nodes, on=keys, nulls_equal=True).sort("_i", *times)
            if (
                (S.sum(0) != len(self.hier.levels)).any()
                or not S.sum(1).all()
                or (indexed.select(times).unique().height if times else 1) * len(nodes)
                != len(block)
                or indexed.select("_i", *times).is_duplicated().any()
            ):
                raise ValueError("reconcile requires every series at every step")
            values = indexed["pred"].to_numpy().reshape(len(nodes), -1)
            bottom_indices = leaves["_i"].to_numpy()
            if self.method in ("top_down", "middle_out"):
                source = self.hier.levels[0] if self.method == "top_down" else self.level
                middle = nodes.filter(pl.col("level") == level_label(source))["_i"].to_numpy()
                if self.shares == "historical":
                    assert hist is not None
                    allocation = leaves.join(
                        hist, on=keys, nulls_equal=True, maintain_order="left"
                    )["_total"].to_numpy()[:, None]
                    bottoms = distribute(values[middle], csr_array(S[middle, :]), allocation)
                else:
                    # Forecast shares depend on each level's base forecasts.
                    # Aggregate nodes can disagree with the sum of their leaves.
                    parents = middle
                    bottoms = values[middle]
                    for level in self.hier.levels[self.hier.levels.index(source) + 1 :]:
                        children = nodes.filter(pl.col("level") == level_label(level))[
                            "_i"
                        ].to_numpy()
                        members = (S[parents, :] @ csr_array(S[children, :]).T > 0).astype(float)
                        bottoms = distribute(bottoms, members, values[children])
                        parents = children
            else:
                if residuals is not None and fitted is not None:
                    errors = residuals.filter(pl.col("model") == block["model"][0]).join(
                        nodes, on=keys, nulls_equal=True
                    )
                    wide = (
                        errors.pivot(on="_i", index=fitted.panel.time, values="residual")
                        .select([str(i) for i in range(len(nodes))])
                        .drop_nulls()
                    )
                    if len(wide) < 2:
                        raise ValueError(f"{self.method} requires at least two aligned residuals")
                    e = wide.to_numpy().T
                    weights = (
                        shrink_covariance(e)
                        if self.method == "mint_shrink"
                        else (e**2).mean(axis=1) + 2e-8
                    )
                elif self.method == "wls_struct":
                    weights = S.sum(1)
                else:
                    weights = np.ones(len(nodes))
                bottoms = project_forecasts(S, bottom_indices, values, weights)
            if self.nonnegative:
                bottoms = bottoms.clip(min=0)
            pieces.append(indexed.with_columns(pl.Series("pred", (S @ bottoms).ravel())))
        return collect(pred, pl.concat(pieces).sort("_row").select(schema.names()).lazy())
