"""Model boundaries. Each branch consumes a masked and preprocessed panel."""

from __future__ import annotations

import copy
import inspect
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from ._utils import batch_size, identity, qcols
from .base import Batch, Kernel
from .models.combined import Bag, Ensemble, Hurdle, Residual, Stack
from .models.tabular import Direct, Tabular
from .panel import Panel

NAMED = (Stack, Ensemble)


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
    if hasattr(m, "fit_frame"):
        known = tuple(m.known or ())
        if set(known) - set(p.known):
            raise ValueError(f"{type(m).__name__} known= must be declared in panel.known")
        return (p.target, *known)
    if isinstance(m, Bag):
        return inputs(m.model, p)
    if isinstance(m, Residual):
        return tuple(dict.fromkeys((*inputs(m.base, p), *inputs(m.model, p))))
    if isinstance(m, Hurdle):
        return Direct(m.regressor, features=m.features).inputs(p)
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
        x = [pl.col(c) for c in cols if c != p.target]
        return data.group_by(keys).agg(m.fit(pl.col(p.target), x or None).alias("state"))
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
        x = [c for c in cols if c != p.target]
        by_series = future.group_by(keys).agg(pl.col(c).sort_by(p.time) for c in x)
        state = state.join(by_series, on=keys, nulls_equal=True)
        expr = m.predict(pl.col("state"), h, [pl.col(c) for c in x] or None)
        out = state.sort(keys).select(expr.alias("pred")).explode("pred")
        return future.select(ids).hstack(out)
    state = state.join(future.select(keys), on=keys, how="semi", nulls_equal=True)
    states = {tuple(r.pop(c) for c in keys): r for r in state.to_dicts()}
    result = []
    for key, group in future.partition_by(keys, as_dict=True).items():
        y = m.predict(states[key], _features(p, cols, group), h=h, quantiles=q or None)
        if not isinstance(y, pl.DataFrame) or len(y) != h or "pred" not in y:
            raise ValueError("local predict must return h rows with a pred column")
        result.append(group.select(ids).hstack(y))
    return pl.concat(result)


def _seed(m: Any, seed: int) -> Any:
    if hasattr(m, "seed"):
        return m.replace(seed=seed)
    if isinstance(m, Tabular):
        est = copy.deepcopy(m.estimator)
        if hasattr(est, "set_params") and "random_state" in est.get_params():
            est.set_params(random_state=seed)
        else:
            raise ValueError("Bag needs an estimator with random_state")
        return m.replace(estimator=est)
    raise ValueError("Bag needs a model with seed or random_state")


@dataclass
class _Positive:
    estimator: Any

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs: Any) -> None:
        mask = y > 0
        if "sample_weight" in kwargs:
            kwargs["sample_weight"] = kwargs["sample_weight"][mask]
        if mask.any():
            self.estimator.fit(X[mask], y[mask], **kwargs)
        else:
            self.estimator = None

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.zeros(len(X)) if self.estimator is None else self.estimator.predict(X)


@dataclass
class _Probability:
    estimator: Any
    constant: float | None = None

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs: Any) -> None:
        labels = y > 0
        if labels.all() or not labels.any():
            self.constant = float(labels[0])
        else:
            self.estimator.fit(X, labels, **kwargs)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (
            np.full(len(X), self.constant)
            if self.constant is not None
            else self.estimator.predict_proba(X)[:, 1]
        )


def _residual_panel(p: Panel, base: Any) -> Panel:
    residuals = base.residuals().select(*p.keys, p.time, "residual")
    return p.replace(
        frame=p.frame.drop(p.target)
        .join(residuals.lazy(), on=[*p.keys, p.time], how="left", nulls_equal=True)
        .rename({"residual": p.target})
        # The base method has no one-step prediction during its warmup.
        .filter(
            pl.col(p.time)
            >= pl.col(p.time).filter(pl.col(p.target).is_not_null()).min().over(p.keys)
        )
    )


def _nested(m: Any, p: Panel, h: int, q: tuple) -> tuple:
    from .forecaster import Forecaster

    def fit(model: Any, panel: Panel = p) -> Any:
        return Forecaster({"inner": model}).fit(panel, h, q)

    if isinstance(m, Bag):
        seeds = range(m.seeds) if isinstance(m.seeds, int) else m.seeds
        if not seeds:
            raise ValueError("Bag requires at least one seed")
        return tuple(fit(_seed(m.model, s)) for s in seeds)
    if isinstance(m, Residual):
        base = fit(m.base)
        return (base, fit(m.model, _residual_panel(p, base)))
    features = m.features or [pl.col(p.time).cast(pl.Float64).alias("_time")]
    return (
        fit(Direct(_Probability(m.classifier), features=features)),
        fit(Direct(_Positive(m.regressor), features=features)),
    )


def _nested_pred(m: Any, payload: tuple, p: Panel, h: int, q: tuple, update: bool) -> pl.DataFrame:
    parts = []
    for i, inner in enumerate(payload):
        data = _residual_panel(p, payload[0]) if i and isinstance(m, Residual) else p
        parts.append(inner.predict(h=h, quantiles=q, data=data if update else None))
    ids = [*p.keys, p.time]
    values = ["pred", *qcols(parts[0])]
    combo = pl.col(*values)
    expr = (
        combo.mean()
        if isinstance(m, Bag)
        else combo.product()
        if isinstance(m, Hurdle)
        else combo.sum()
    )
    return pl.concat(parts).group_by(ids).agg(expr)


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
        elif isinstance(m, (Bag, Residual, Hurdle)):
            data = _nested(m, scaled, h, q)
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
        elif isinstance(m, (Bag, Residual, Hurdle)):
            pred = _nested_pred(m, self.data, scaled, h, q, update)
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

    def insample(self, p: Panel) -> pl.DataFrame:
        m = self.model
        if hasattr(m, "insample_frame"):
            data = history(self.panel, inputs(m, self.panel))
            raw = m.insample_frame(self.data, data, list(p.keys), p.time)
        elif hasattr(self.data, "insample"):
            raw = self.data.insample()
        else:
            raise ValueError(f"{type(m).__name__} does not expose one-step in-sample predictions")
        if not transforms(m):
            return raw
        from .transforms import invert_transforms

        return invert_transforms(transforms(m), raw, self.states, restrict(p, self.keys))


def matrix(frame: pl.DataFrame, members: tuple[str, ...], value: str) -> pl.DataFrame:
    idx = [k for k in identity(frame) if k != "model"]
    return (
        frame.pivot(on="model", index=idx, values=value)
        .select(*idx, *members)
        .drop_nulls(list(members))
        .sort(idx)
    )


def aggregate(m: Any, frame: pl.DataFrame, state: Any, name: str) -> pl.DataFrame:
    from .evaluation import combine

    ids = [k for k in identity(frame) if k != "model"]
    values = ["pred", *qcols(frame)]
    if isinstance(m, Stack):
        out = None
        for c in values:
            wide = matrix(frame, m.members, c)
            series = pl.Series(
                c,
                np.asarray(state.predict(wide.select(m.members).to_numpy())).reshape(-1),
                dtype=pl.Float64,
            )
            if out is None:
                out = wide.select(ids)
            out = out.with_columns(series)
    elif state is not None:
        return combine(frame, state, name)
    else:
        cols = pl.col(*values)
        if m.method == "median":
            expr = cols.median()
        elif m.method == "trimmed":
            k = int(m.trim * len(m.members))
            expr = cols.sort().slice(k, len(m.members) - 2 * k).mean()
        else:
            expr = cols.mean()
        out = frame.group_by(ids).agg(expr)
    assert out is not None
    return out.with_columns(model=pl.lit(name, dtype=pl.Categorical)).select(frame.columns)
