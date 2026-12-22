"""Construct grouping sets and links from aggregates to bottom series."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import chain
from typing import Literal, get_args

import polars as pl
from attrs import frozen

from zukunft.frames import name_tuple
from zukunft.panel import Panel

__all__ = ["Hierarchy"]

Reduction = Literal["sum", "mean", "max", "min", "first", "last", "median"]
Aggregation = Reduction | pl.Expr


def level_label(level: Sequence[str]) -> str:
    return "/".join(level) or "total"


@frozen(init=False)
class Hierarchy:
    """Specify levels of aggregation, ending with the original panel keys.

    Parameters
    ----------
    levels
        Column groups from the highest level down to the panel keys.
        An empty group is the grand total.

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

    def __init__(self, *levels: Sequence[str]) -> None:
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
        bottom = self.levels[-1]
        return tuple(dict.fromkeys(chain(bottom, *self.levels[:-1])))

    def links(self, base: pl.LazyFrame) -> pl.LazyFrame:
        """Map each bottom series to its parent at every aggregation level."""
        schema = base.collect_schema()
        dims = self.dimensions
        bottom = self.levels[-1]
        bottom_keys = [pl.col(c).alias(f"bottom_{c}") for c in bottom]
        links = []
        for level in self.levels:
            present = dims if level == bottom else level
            columns = [
                pl.col(c) if c in present else pl.lit(None, dtype=schema[c]).alias(c) for c in dims
            ]
            label = pl.lit(level_label(level), dtype=pl.Categorical).alias("level")
            links.append(base.select(label, *columns, *bottom_keys))
        return pl.concat(links)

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
        dims = self.dimensions
        if self.levels[-1] != panel.keys or not set(dims) <= {*panel.keys, *panel.static}:
            raise ValueError(
                "Hierarchy must end with panel.keys and use only key or static columns"
            )
        covariates = covariates or {}
        cols = [c for c in (*panel.known, *panel.observed, *panel.static) if c not in dims]
        if panel.weight:
            cols.append(panel.weight)
        if set(covariates) - set(cols):
            raise ValueError("Declare aggregation rules only for non-grouping covariates")
        schema = panel.frame.collect_schema()
        columns = (*dims, panel.time, panel.target, *cols)
        frames = []
        for level in self.levels:
            if level == self.levels[-1]:
                frame = panel.frame
            else:
                exprs = [reduce_values(panel.target, method)]
                exprs.extend(reduce_values(c, covariates[c]) for c in cols if c in covariates)
                frame = panel.frame.group_by(*level, panel.time).agg(exprs)
            existing = frame.collect_schema()
            aligned = [
                pl.col(c) if c in existing else pl.lit(None, dtype=schema[c]).alias(c)
                for c in columns
            ]
            label = pl.lit(level_label(level), dtype=pl.Categorical).alias("level")
            frames.append(frame.select(*aligned, label))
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
