"""Model boundaries. Each branch consumes a masked and preprocessed panel."""

from __future__ import annotations

import inspect
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import polars as pl

from ._utils import batch_size
from .base import Batch, Kernel
from .models.combined import _Nested
from .panel import Panel


def transforms(model: Any) -> tuple:
    return tuple(getattr(model, "transforms", ()))


def local(model: Any) -> bool:
    return (
        hasattr(model, "fit_frame")
        or getattr(getattr(model, "capabilities", None), "local", False)
        or (
            hasattr(model, "fit") and next(iter(inspect.signature(model.fit).parameters), "") == "y"
        )
    )


def inputs(m: Any, p: Panel) -> tuple[str, ...]:
    if hasattr(m, "inputs"):
        return m.inputs(p)
    cap = m.capabilities
    return (
        p.target,
        *(p.static if cap.static else ()),
        *(p.known if cap.known else ()),
        *(p.observed if cap.observed else ()),
    )


def _training_rows(p: Panel, cols: tuple | None = None) -> pl.LazyFrame:
    lf = p._with_cutoff().filter(pl.col(p.time) <= pl.col("cutoff")).drop("cutoff")
    if "_zk_flag" in lf.collect_schema():
        lf = lf.filter(~pl.col("_zk_flag").fill_null(False))
    if cols is not None:
        lf = lf.select(*p.keys, p.time, *cols)
    return lf


def history(p: Panel, cols: tuple | None = None) -> pl.DataFrame:
    return _training_rows(p, cols).sort(*p.keys, p.time).collect()


def restrict(panel: Panel, keys: pl.DataFrame | None) -> Panel:
    if keys is None:
        return panel
    return panel.replace(
        frame=panel.frame.join(keys.lazy(), on=panel.keys, how="semi", nulls_equal=True)
    )


def _features(p: Panel, cols: tuple, frame: pl.DataFrame) -> pl.DataFrame | None:
    x = [c for c in cols if c != p.target]
    return frame.select(x) if x else None


def partitions(p: Panel) -> Iterator[Panel]:
    size = batch_size()
    keys = p.frame.select(p.keys).unique().sort(p.keys).collect()
    if len(keys) <= size:
        yield p
        return
    for part in keys.iter_slices(size):
        yield restrict(p, part)


def _fit_local(m: Any, p: Panel, h: int, q: tuple) -> pl.DataFrame:
    cols = inputs(m, p)
    data = history(p, cols)
    keys = list(p.keys)
    if hasattr(m, "fit_frame"):
        return m.fit_frame(data, keys, p.time, p.target)
    if isinstance(m, Kernel):
        return m._fit_groups(data, p, cols)
    states = []
    for group in data.partition_by(keys):
        state = m.fit(group[p.target], _features(p, cols, group), h=h, quantiles=q or None)
        if not isinstance(state, dict) or set(state) & set(keys):
            raise ValueError("local model fit must return a dictionary without key columns")
        states.append(group.select(keys).head(1).hstack(pl.DataFrame([state])))
    return pl.concat(states, how="vertical_relaxed")


def _predict_local(
    m: Any,
    p: Panel,
    state: pl.DataFrame,
    h: int,
    q: tuple,
    update: bool,
    components: bool,
    future: pl.DataFrame | None = None,
) -> pl.DataFrame:
    keys = list(p.keys)
    ids = [*keys, p.time]
    cols = inputs(m, p)
    if future is None:
        future = (
            p._indexed()
            .filter(pl.col("__step").is_between(1, h))
            .select(*ids, *[c for c in cols if c != p.target])
            .collect()
        )
    if hasattr(m, "fit_frame"):
        if update:
            state = m.update_frame(state, history(p, cols), keys, p.time, p.target)
        if (
            getattr(m, "_batchable", False)
            and not components
            and not q
            and len(future) == len(state) * h
            and future.select(keys).gather_every(h).equals(state.select(keys))
        ):
            return m._predict_grid(state, future, h)
        return m.predict_frame(state, future, keys, p.time, q or None, components=components)
    if isinstance(m, Kernel):
        return m._predict_groups(state, future, p, cols, h)
    state = state.join(future.select(keys), on=keys, how="semi", nulls_equal=True)
    states = {tuple(r.pop(c) for c in keys): r for r in state.to_dicts()}
    result = []
    for key, group in future.partition_by(keys, as_dict=True).items():
        y = m.predict(states[key], _features(p, cols, group), h=h, quantiles=q or None)
        if not isinstance(y, pl.DataFrame) or len(y) != h or "pred" not in y:
            raise ValueError("local predict must return h rows with a pred column")
        result.append(group.select(ids).hstack(y))
    return pl.concat(result)


@dataclass
class Leaf:
    model: Any
    data: Any
    panel: Panel
    states: dict[str, pl.DataFrame]
    keys: pl.DataFrame | None = None

    @classmethod
    def train(cls, m: Any, p: Panel, h: int, q: tuple, keys: pl.DataFrame | None = None) -> Leaf:
        if hasattr(m, "bind"):
            m = m.bind(p.freq)
        raw = restrict(p, keys)
        scaled, state = raw, {}
        if transforms(m):
            from .transforms import fit_transforms

            scaled, state = fit_transforms(transforms(m), raw)
        if getattr(m, "_batchable", False):
            data = m._fit_batches(
                _training_rows(scaled, inputs(m, scaled)),
                scaled.keys,
                scaled.time,
                scaled.target,
                batch_size(),
                defer_fitted=not q,
            )
        elif local(m):
            data = pl.concat(
                [_fit_local(m, b, h, q) for b in partitions(scaled)], how="vertical_relaxed"
            )
        elif isinstance(m, _Nested):
            data = m._fit(scaled, h, q)
        elif hasattr(m, "inputs"):
            data = m.fit(scaled, h, q or None)
        else:
            batches = (Batch(history(b, inputs(m, b)), p.roles) for b in partitions(scaled))
            data = m.fit(batches, h=h, quantiles=q or None)
        leaf = cls(m, data, scaled, state, keys)
        if any(getattr(stage, "bias", None) == "smearing" for stage in transforms(m)):
            from .transforms import smearing

            smearing(state, transforms(m), raw, leaf.insample(raw))
        return leaf

    def predict(
        self,
        p: Panel,
        h: int,
        q: tuple,
        update: bool = False,
        components: bool = False,
        errors: pl.DataFrame | None = None,
        seed: int | None = None,
        where: pl.Expr | None = None,
        future: pl.DataFrame | None = None,
    ) -> pl.DataFrame:
        m = self.model
        from .transforms import apply_transforms, invert_transforms

        panel = restrict(p, self.keys)
        scaled = (
            (apply_transforms(transforms(m), panel, self.states) if transforms(m) else panel)
            if update
            else self.panel
        )
        if where is not None and not update:
            from ._utils import subset

            scaled = subset(scaled, where)
        grid = None
        if future is not None and hasattr(m, "fit_frame") and not m.known:
            grid = future.select(*p.keys, p.time)
            if self.keys is not None:
                grid = grid.join(
                    self.keys, on=p.keys, how="semi", nulls_equal=True, maintain_order="left"
                )
        # A supplied grid has already passed the forecaster's known-data
        # validation. Any required column spanning the horizon proves all
        # future rows exist in that same panel, including for unseen keys.
        complete = (
            future is not None
            and scaled is p
            and any(c not in p._omitted and p.lead.get(c, h) >= h for c in p.known)
        )
        ext = scaled if grid is not None or complete else scaled.extend(h)
        if components and not hasattr(m, "fit_frame"):
            raise ValueError(f"{type(m).__name__} does not expose components")
        if local(m):
            pred = _predict_local(m, ext, self.data, h, q, update, components, grid)
        elif isinstance(m, _Nested):
            pred = m._predict(self.data, scaled, h, q, update)
        elif seed is not None and hasattr(self.data, "draw"):
            pred = self.data.draw(ext, h, seed)
        elif hasattr(m, "inputs"):
            kwargs = {} if errors is None else {"errors": errors}
            pred = self.data.predict(ext, h, q or None, **kwargs)
        else:
            batch = Batch(
                ext.frame.select(*p.keys, p.time, *inputs(m, p)).sort(*p.keys, p.time).collect(),
                p.roles,
            )
            pred = m.predict(self.data, batch, h=h, quantiles=q or None)
        if components or not transforms(m):
            return pred
        return invert_transforms(transforms(m), pred.sort(*p.keys, p.time), self.states, panel)

    def _insample_raw(self) -> pl.DataFrame:
        m, p = self.model, self.panel
        if hasattr(m, "insample_frame"):
            data = history(p, inputs(m, p))
            return m.insample_frame(self.data, data, list(p.keys), p.time)
        elif hasattr(self.data, "insample"):
            return self.data.insample()
        else:
            raise ValueError(f"{type(m).__name__} does not expose one-step in-sample predictions")

    def insample(self, p: Panel) -> pl.DataFrame:
        raw = self._insample_raw()
        m = self.model
        if not transforms(m):
            return raw
        from .transforms import invert_transforms

        return invert_transforms(transforms(m), raw, self.states, restrict(p, self.keys))
