"""Per-series diagnostics recorded while fitting a model."""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

if TYPE_CHECKING:
    from .engine import Model


def fit_report(
    keys: pl.DataFrame,
    name: str,
    model: Model,
    status: str = "fitted",
    reason: str | None = None,
    *,
    states: dict[str, pl.DataFrame] | None = None,
) -> pl.DataFrame:
    """Attach the model identity and any scale warnings to its training keys."""
    checkpoint = getattr(model, "checkpoint", None)
    report = keys.with_columns(
        model=pl.lit(name, dtype=pl.Categorical),
        status=pl.lit(status),
        reason=pl.lit(reason, dtype=pl.String),
        used=pl.lit(type(model).__name__),
        checkpoint=pl.lit(str(checkpoint) if checkpoint else None, dtype=pl.String),
        revision=pl.lit(getattr(model, "revision", None), dtype=pl.String),
    )
    for stage, state in (states or {}).items():
        zero = [c for c in state.columns if c.endswith("zero_variance")]
        if not zero:
            continue
        affected = state.filter(pl.any_horizontal(pl.col(*zero)))
        if affected.is_empty():
            continue
        by = [k for k in keys.columns if k in state]
        flag = f"{stage} zero variance, used scale 1"
        if not by:
            report = report.with_columns(reason=pl.lit(flag))
            continue
        report = (
            report.join(
                affected.select(*by, pl.lit(flag).alias("_reason")),
                on=by,
                how="left",
                nulls_equal=True,
            )
            .with_columns(pl.coalesce("reason", "_reason").alias("reason"))
            .drop("_reason")
        )
    return report
