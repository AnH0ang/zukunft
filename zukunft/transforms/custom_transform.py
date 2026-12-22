"""User-defined transforms built from Polars expressions or a frame protocol."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import polars as pl
from attrs import field, frozen

from zukunft.frames import expr_eq
from zukunft.panel import Panel

from .base import Stage


class Transform(Protocol):
    """Frame protocol for custom path-dependent transforms.

    Give each stage a unique `name` to identify the state frame returned by
    `fit`. Both `apply` and `invert` receive that frame.

    Examples
    --------
    >>> class Identity:
    ...     name = "identity"
    ...     def fit(self, panel):
    ...         return pl.LazyFrame({"constant": [0]})
    ...     def apply(self, frame, state):
    ...         return frame
    ...     def invert(self, frame, state):
    ...         return frame
    """

    name: str

    def fit(self, panel: Panel) -> pl.LazyFrame:
        """Estimate the transformation parameters on the masked panel."""
        ...

    def apply(self, frame: pl.LazyFrame, state: pl.LazyFrame) -> pl.LazyFrame:
        """Map observations to the model scale with fitted parameters."""
        ...

    def invert(self, frame: pl.LazyFrame, state: pl.LazyFrame) -> pl.LazyFrame:
        """Return predicted values to their original scale."""
        ...


@frozen
class CustomTransform(Stage):
    """Apply user-defined Polars expressions with fitted group parameters."""

    kind = "custom"
    _prefix_state = False
    state: tuple[pl.Expr, ...] = field(converter=tuple)
    forward: pl.Expr = field(eq=expr_eq, hash=False)
    inverse: pl.Expr = field(eq=expr_eq, hash=False)

    def fit(self, panel: Panel) -> pl.LazyFrame:
        """Check state names for collisions and evaluate the supplied aggregations."""
        self.input_columns(panel)
        schema = panel.frame.collect_schema()
        if any(expr.meta.output_name() in schema for expr in self.state):
            raise ValueError(
                f"{self.name} has a state column that collides with panel data. Assign it an alias."
            )
        return self.aggregate(panel, self.state)

    def apply_frame(self, p: Panel, frame: pl.LazyFrame) -> pl.LazyFrame:
        """Evaluate the forward expression with the state columns attached."""
        return frame.with_columns(self.forward)

    def invert_frame(
        self, p: Panel, frame: pl.LazyFrame, state: pl.LazyFrame, values: list[str]
    ) -> pl.LazyFrame:
        """Evaluate the inverse expression for each forecast column."""
        for c in values:
            frame = frame.with_columns(pl.col(c).alias(p.target)).with_columns(
                self.inverse.alias(c)
            )
        return frame


def custom(
    state: Sequence[pl.Expr],
    apply: pl.Expr,
    invert: pl.Expr,
    *,
    by: str | Sequence[str] | None = None,
    name: str = "custom",
) -> CustomTransform:
    """Describe a monotone transform with Polars expressions.

    Parameters
    ----------
    state
        Named aggregation expressions that estimate the transform parameters.
    apply
        Forward expression using the target and fitted parameters.
    invert
        Monotonically increasing expression that reverses the transformation.
    by
        Columns sharing fitted parameters. The default uses all series together.
    name
        Unique stage name.

    Returns
    -------
    Stage
        A transform of the column named by apply.

    Examples
    --------
    >>> stage = custom([pl.col("y").median().alias("m")],
    ...                pl.col("y") - pl.col("m"), pl.col("y") + pl.col("m"))
    """
    return CustomTransform(
        name,
        by=by,
        on=apply.meta.output_name(),
        state=state,
        forward=apply,
        inverse=invert,
    )
