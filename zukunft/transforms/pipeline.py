"""Plan, fit and reverse a sequence of transformations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import polars as pl

from zukunft.panel import Panel, step_distance

from .base import Stage
from .custom_transform import Transform

TransformStage = Stage | Transform


def apply_stage(stage: TransformStage, panel: Panel, state: pl.LazyFrame) -> Panel:
    """Apply a built-in stage or a custom frame transform to the panel."""
    if isinstance(stage, Stage):
        return stage.apply(panel, state)
    return panel.replace(frame=stage.apply(panel.frame, state))


def plan_transforms(stages: Sequence[TransformStage], panel: Panel) -> Panel:
    """Build the training plan without collecting fitted parameters."""
    for stage in stages:
        panel = apply_stage(stage, panel, stage.fit(panel))
    return panel


def fit_transforms(
    stages: Sequence[TransformStage], panel: Panel
) -> tuple[Panel, dict[str, pl.DataFrame]]:
    """Fit each stage on the previous stage's output and check the new values."""
    states: dict[str, pl.DataFrame] = {}
    for stage in stages:
        if stage.name in states:
            raise ValueError(f"Duplicate transform name {stage.name!r}. Assign a unique name=.")
        states[stage.name] = stage.fit(panel).collect()
        panel = apply_stage(stage, panel, states[stage.name].lazy())

        cols = stage.input_columns(panel) if isinstance(stage, Stage) else (panel.target,)
        if not cols:
            continue
        invalid = pl.any_horizontal(~pl.col(c).cast(pl.Float64).is_finite() for c in cols)
        if panel.frame.select(invalid.any()).collect().item():
            raise ValueError(
                f"Transform {stage.name!r} produced non-finite values. Check the input domain."
            )
    return panel, states


def apply_transforms(
    stages: Sequence[TransformStage], panel: Panel, state: Mapping[str, pl.DataFrame]
) -> Panel:
    """Transform new data with the original training parameters."""
    for stage in stages:
        panel = apply_stage(stage, panel, state[stage.name].lazy())
    return panel


def invert_transforms(
    stages: Sequence[TransformStage],
    pred: pl.DataFrame,
    state: Mapping[str, pl.DataFrame],
    panel: Panel,
) -> pl.DataFrame:
    """Undo transforms in reverse order, restoring intermediate history when needed."""
    if not stages:
        return pred
    frame = pred.lazy().with_row_index("_zk_row")
    future_only = False
    if panel._has_fixed_cutoff and any(isinstance(s, Stage) and s.needs_history for s in stages):
        start = pl.lit(panel.cutoff).cast(panel.dtype)
        step = step_distance(start, pl.col(panel.time), panel.freq, panel.dtype)
        future_only = pred.select((step > 0).fill_null(False).all()).item()
    for i in reversed(range(len(stages))):
        stage = stages[i]
        params = state[stage.name].lazy()
        if isinstance(stage, Stage):
            needs_history = stage.needs_history and (not future_only or stage.differenced)
            p = apply_transforms(stages[:i], panel, state) if needs_history else panel
            frame = stage.invert(p, frame, params, future_only=future_only)
        else:
            # A frame protocol may change the timestamps during inversion.
            future_only = False
            frame = stage.invert(frame, params)
    return frame.sort("_zk_row").drop("_zk_row").collect()


def check_transform(stage: TransformStage, panel: Panel) -> None:
    """Check that the stage round-trips the target and has an increasing inverse.

    Parameters
    ----------
    stage
        Transform to check.
    panel
        Representative panel for the round-trip test.

    Returns
    -------
    None
        Raises ValueError on a failed round trip or non-increasing inverse.
    """
    import numpy as np

    p = panel.as_of(panel.cutoff)
    transformed, state = fit_transforms([stage], p)
    ids = [*p.keys, p.time]
    pred = (
        transformed.frame.select(
            *ids, pl.col(p.target).alias("pred"), (pl.col(p.target) + 1e-6).alias("q0.9")
        )
        .drop_nulls("pred")
        .collect()
    )
    values = invert_transforms([stage], pred, state, p).join(
        p.frame.select(*ids, p.target).collect(), on=ids, nulls_equal=True
    )
    if not len(values) or not np.allclose(values["pred"], values[p.target], equal_nan=False):
        raise ValueError(f"{stage.name} fails its round trip. Check apply and invert.")
    if (values["pred"] >= values["q0.9"]).any():
        raise ValueError(f"{stage.name} requires an increasing inverse.")
