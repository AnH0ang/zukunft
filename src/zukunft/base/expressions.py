"""Polars expressions for model kernels, numerical functions and sample weights."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Self, TypedDict, Unpack

import polars as pl
from attrs import evolve, field, frozen

from .contracts import Capabilities

if TYPE_CHECKING:
    from ..panel import Panel
    from ..transforms import TransformStage

# The compiled extension is installed alongside the top-level package initializer.
PLUGIN_PATH = Path(__file__).resolve().parents[1]


class KernelArgs(TypedDict, total=False):
    """Keyword arguments accepted by the numerical kernels."""

    kind: str
    params: str
    max_diffs: int
    season: int


def numerical(
    expr: pl.Expr, function: str, *, scalar: bool = True, **kwargs: Unpack[KernelArgs]
) -> pl.Expr:
    """Build a Polars expression backed by a compiled numerical kernel."""
    return pl.plugins.register_plugin_function(
        plugin_path=PLUGIN_PATH,
        function_name=function,
        args=expr.cast(pl.Float64),
        kwargs=dict(kwargs) if kwargs else None,
        returns_scalar=scalar,
    )


FitExpr = Callable[[pl.Expr, list[pl.Expr] | None], pl.Expr]
PredictExpr = Callable[[pl.Expr, int, list[pl.Expr] | None], pl.Expr]


class KernelChanges(TypedDict, total=False):
    """Operations and settings that can be replaced on a kernel."""

    fit: FitExpr
    predict: PredictExpr
    capabilities: Capabilities
    transforms: Sequence[TransformStage]


@frozen
class Kernel:
    """Fit and predict one series per group using Polars expressions."""

    fit: FitExpr
    predict: PredictExpr
    capabilities: Capabilities
    transforms: tuple[TransformStage, ...] = field(default=(), converter=tuple)

    def replace(self, **changes: Unpack[KernelChanges]) -> Self:
        """Return a kernel with the selected operations or settings changed."""
        return evolve(self, **changes)

    def fit_groups(self, data: pl.DataFrame, panel: Panel, cols: tuple[str, ...]) -> pl.DataFrame:
        """Fit the expression kernel once per series."""
        x = [pl.col(c) for c in cols if c != panel.target]
        return data.group_by(panel.keys).agg(
            self.fit(pl.col(panel.target), x or None).alias("state")
        )

    def predict_groups(
        self, state: pl.DataFrame, future: pl.DataFrame, panel: Panel, cols: tuple[str, ...], h: int
    ) -> pl.DataFrame:
        """Apply the expression kernel to each series and its future inputs."""
        x = [c for c in cols if c != panel.target]
        by_series = future.group_by(panel.keys).agg(pl.col(c).sort_by(panel.time) for c in x)
        state = state.join(by_series, on=panel.keys, nulls_equal=True)
        expr = self.predict(pl.col("state"), h, [pl.col(c) for c in x] or None)
        out = state.sort(panel.keys).select(expr.alias("pred")).explode("pred")
        return future.select(*panel.keys, panel.time).hstack(out)


def kernel(*, fit: FitExpr, predict: PredictExpr, capabilities: Capabilities) -> Kernel:
    """Register grouped fit and list-valued prediction expressions.

    Parameters
    ----------
    fit
        Aggregation expression that learns one state per series.
    predict
        Expression that expands a state into a list of predictions.
    capabilities
        Declaration of supported inputs and outputs.

    Returns
    -------
    Kernel
        A model specification for the compiled expression path.

    Examples
    --------
    >>> import zukunft as zk
    >>> m = zk.models.kernel(fit=lambda y, x: y.last(),
    ...     predict=lambda state, h, x: pl.concat_list([state] * h),
    ...     capabilities=zk.Capabilities(local=True))
    >>> zk.testing.check_model(m)
    """
    return Kernel(fit, predict, capabilities)


def recency(half_life: int | float) -> pl.Expr:
    """Return exponentially decaying weights relative to the cutoff.

    Parameters
    ----------
    half_life
        Number of time steps after which a weight halves.

    Returns
    -------
    Expr
        Row weight relative to the forecast cutoff.

    Examples
    --------
    >>> import zukunft as zk
    >>> pl.DataFrame({'__step': [-7, 0]}).select(zk.recency(7)).to_series().to_list()
    [0.5, 1.0]
    """
    if half_life <= 0:
        raise ValueError("recency requires a positive half_life")
    return pl.lit(2.0).pow(pl.col("__step") / half_life)
