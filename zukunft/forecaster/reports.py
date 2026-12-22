"""Per-series diagnostics recorded while fitting a model."""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from zukunft.evaluation import with_actual
from zukunft.panel import offset

if TYPE_CHECKING:
    from zukunft.models.dispatch import Model

    from .fitted import Fitted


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


def training_report(fitted: Fitted) -> pl.DataFrame:
    """Return one status and any substitution reason per series and model."""
    report = pl.concat(fitted._reports)
    extras = []
    for name, fits in fitted._fits.items():
        for fit in fits:
            unseen = getattr(fit.data, "unseen", None)
            if isinstance(unseen, pl.DataFrame):
                extras.append(unseen.with_columns(model=pl.lit(name, dtype=pl.Categorical)))
    if extras:
        report = report.join(
            pl.concat(extras), on=[*fitted.panel.keys, "model"], how="left", nulls_equal=True
        )
    return report.sort(*fitted.panel.keys, "model")


def insample(fitted: Fitted) -> pl.DataFrame:
    """Collect one-step predictions with raw observations."""
    p = fitted._history
    rows = []
    for name, fits in fitted._fits.items():
        for fit in fits:
            values = fit.insample(p)
            rows.append(
                values.with_columns(
                    model=pl.lit(name, dtype=pl.Categorical),
                    cutoff=offset(pl.col(p.time), -1, p.freq),
                    step=pl.lit(1, dtype=pl.UInt32),
                )
            )
    result = pl.concat(rows, how="vertical_relaxed")

    return with_actual(
        result.select(*p.keys, p.time, "model", "cutoff", "step", "pred").sort(
            *p.keys, "model", p.time
        ),
        fitted.panel,
    )


def importance(fitted: Fitted) -> pl.DataFrame:
    """Collect available estimator importances by step."""
    frames = [
        fit.data.importance().with_columns(model=pl.lit(name))
        for name, fits in fitted._fits.items()
        for fit in fits
        if hasattr(fit.data, "importance")
    ]
    if not frames:
        raise ValueError("importance requires a fitted estimator with feature importances")
    return pl.concat(frames)
