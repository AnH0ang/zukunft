"""Train and predict one state per series for frame, expression and Python models."""

from __future__ import annotations

import inspect
from typing import Any

import polars as pl

from .base import Kernel
from .batches import history, inputs, partitions, training_rows
from .panel import Panel
from .utils import batch_size


def local(model: Any) -> bool:
    """Check whether the model trains a separate state for each series."""
    if hasattr(model, "fit_frame") or getattr(getattr(model, "capabilities", None), "local", False):
        return True
    # Older extensions indicated a per-series fit by its first argument.
    return hasattr(model, "fit") and next(iter(inspect.signature(model.fit).parameters), "") == "y"


def fit_local(model: Any, panel: Panel, h: int, q: tuple) -> pl.DataFrame:
    """Train one state row per series, collecting history in batches."""
    cols = inputs(model, panel)
    if getattr(model, "batchable", False):
        return model.fit_batches(
            training_rows(panel, cols),
            panel.keys,
            panel.time,
            panel.target,
            batch_size(),
            defer_fitted=not q,
        )

    keys = list(panel.keys)
    features = [c for c in cols if c != panel.target]
    parts = []
    for batch in partitions(panel):
        data = history(batch, cols)
        if hasattr(model, "fit_frame"):
            parts.append(model.fit_frame(data, keys, panel.time, panel.target))
        elif isinstance(model, Kernel):
            parts.append(model.fit_groups(data, batch, cols))
        else:
            states = []
            for group in data.partition_by(keys):
                x = group.select(features) if features else None
                state = model.fit(group[panel.target], x, h=h, quantiles=q or None)
                if not isinstance(state, dict) or set(state) & set(keys):
                    raise ValueError("local model fit must return a dictionary without key columns")
                states.append(group.select(keys).head(1).hstack(pl.DataFrame([state])))
            parts.append(pl.concat(states, how="vertical_relaxed"))
    return pl.concat(parts, how="vertical_relaxed")


def predict_local(
    model: Any,
    panel: Panel,
    state: pl.DataFrame,
    h: int,
    q: tuple,
    update: bool,
    components: bool,
    future: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Apply fitted states to the corresponding rows of the forecast grid."""
    keys = list(panel.keys)
    ids = [*keys, panel.time]
    cols = inputs(model, panel)
    features = [c for c in cols if c != panel.target]
    if future is None:
        future = (
            panel.indexed()
            .filter(pl.col("__step").is_between(1, h))
            .select(*ids, *features)
            .collect()
        )
    if hasattr(model, "fit_frame"):
        if update:
            state = model.update_frame(state, history(panel, cols), keys, panel.time, panel.target)
        if (
            getattr(model, "batchable", False)
            and not components
            and not q
            and len(future) == len(state) * h
            and future.select(keys).gather_every(h).equals(state.select(keys))
        ):
            return model.predict_grid(state, future, h)
        return model.predict_frame(
            state, future, keys, panel.time, q or None, components=components
        )
    if isinstance(model, Kernel):
        return model.predict_groups(state, future, panel, cols, h)
    state = state.join(future.select(keys), on=keys, how="semi", nulls_equal=True)
    states = {tuple(r.pop(c) for c in keys): r for r in state.to_dicts()}
    result = []
    for key, group in future.partition_by(keys, as_dict=True).items():
        x = group.select(features) if features else None
        y = model.predict(states[key], x, h=h, quantiles=q or None)
        if not isinstance(y, pl.DataFrame) or len(y) != h or "pred" not in y:
            raise ValueError("local predict must return h rows with a pred column")
        result.append(group.select(ids).hstack(y))
    return pl.concat(result)
