"""Calibration pools, trajectories and forecast distributions."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from math import ceil
from typing import Any

import numpy as np
import polars as pl

from . import _engine, uncertainty
from ._utils import identity, qname, series_batches
from .evaluation import backtest
from .models.statistical import Constant, Statistical
from .models.tabular import Direct, MultiOutput, Recursive
from .panel import Panel
from .transforms import apply_transforms, invert_transforms


def _scales(p: Panel) -> pl.DataFrame:
    hist = p._with_cutoff().filter(pl.col(p.time) <= pl.col("cutoff"))
    return (
        hist.group_by(p.keys)
        .agg(
            pl.col(p.target).abs().mean().replace(0, 1).fill_null(1).alias("_scale"),
            *[pl.col(s).drop_nulls().first() for s in p.static],
        )
        .collect()
    )


def calibrate(f: Any) -> pl.DataFrame:
    from .forecaster import _cv

    u = f.spec.uncertainty
    point = f.spec.replace(uncertainty=uncertainty.Uncertainty("_point"))
    bt = backtest(point, f.panel, _cv(u.cv, f.h)).drop_nulls(["actual", "pred"])
    info = _scales(f._history)
    bt = bt.join(info, on=f.panel.keys, nulls_equal=True)
    return bt.with_columns(
        error=pl.col("actual") - pl.col("pred"),
        score=(pl.col("actual") - pl.col("pred")) / pl.col("_scale"),
    )


def calibrated(f: Any, p: Panel, pred: pl.DataFrame, q: Sequence[float]) -> pl.DataFrame:
    u = f.spec.uncertainty
    scores = f.state["conformal"]
    groups = list(dict.fromkeys(["model", "step", *u.by]))
    required = ceil(max(1 / min(v, 1 - v) for v in q) - 1e-8)
    counts = scores.group_by(groups).len()
    if not len(counts) or counts["len"].min() < required:
        raise ValueError(
            f"conformal needs at least {required} residuals per pool and step. Increase cv or pool more series"
        )
    if u.method == "distribution":
        scores = pl.concat([scores, scores.with_columns(-pl.col("score"))])

    def offset(v: float) -> pl.Expr:
        score = pl.col("score")
        if u.method == "distribution":
            return score.quantile(v, interpolation="linear")
        # A lower/upper endpoint at v has central coverage |2v - 1|.
        # Error intervals use that quantile of absolute errors as a radius.
        radius = score.abs().quantile(abs(2 * v - 1), interpolation="linear")
        return ((v > 0.5) - (v < 0.5)) * radius

    def pool(by: list[str]) -> pl.DataFrame:
        return scores.group_by(by).agg([offset(v).alias(qname(v)) for v in q])

    joined = pred.join(_scales(p), on=p.keys, how="left", nulls_equal=True).join(
        pool(groups), on=groups, how="left", nulls_equal=True
    )
    if joined[qname(q[0])].null_count():
        if not u.transfer:
            raise ValueError(
                "conformal scores missing for new series or steps. Set transfer= or refit"
            )
        joined = joined.join(
            pool(["model", "step"]), on=["model", "step"], how="left", suffix="_pool"
        )
        joined = joined.with_columns(
            pl.col(qname(v)).fill_null(pl.col(qname(v) + "_pool")) for v in q
        )
    result = joined.select(
        *pred.columns,
        *[(pl.col("pred") + pl.col("_scale") * pl.col(qname(v))).alias(qname(v)) for v in q],
    )
    return _constraints(f, result)


def _constraints(f: Any, frame: pl.DataFrame) -> pl.DataFrame:
    """Keep simulated values in bounds after adding errors to adjusted forecasts."""
    for adjustment in f.spec.adjustments:
        if adjustment.kind in ("clip", "round"):
            frame = adjustment.apply(frame)
        if adjustment.kind == "reconcile":
            frame = adjustment.apply(frame, fitted=f)
    return frame


def path_quantiles(pred: pl.DataFrame, paths: pl.DataFrame, q: tuple) -> pl.DataFrame:
    on = identity(pred)
    dist = paths.group_by(on).agg(
        [pl.col("pred").quantile(v, interpolation="linear").alias(qname(v)) for v in q]
    )
    return pred.join(dist, on=on, how="left", nulls_equal=True)


def _draw(x: np.ndarray, kind: str, uniform: np.ndarray) -> np.ndarray:
    if not len(x):
        raise ValueError("sample needs residuals. Provide more history or use conformal")
    if kind == "bootstrap":
        return x[np.minimum((uniform * len(x)).astype(int), len(x) - 1)]
    if not np.ptp(x):
        return np.full_like(uniform, x[0])
    from scipy import stats

    dist = {
        "normal": stats.norm,
        "t": stats.t,
        "laplace": stats.laplace,
        "skew_normal": stats.skewnorm,
        "ged": stats.gennorm,
    }[kind]
    return dist.ppf(np.clip(uniform, np.finfo(float).eps, 1 - np.finfo(float).eps), *dist.fit(x))


def _cross_paths(
    f: Any, p: Panel, point: pl.DataFrame, count: int, rng: np.random.Generator, joint: bool
) -> pl.DataFrame:
    scores = f.state["conformal"]
    u = f.spec.uncertainty
    symmetric = u.method == "distribution"
    signs = rng.choice([-1.0, 1.0], count) if symmetric and joint else np.ones(count)
    ids = list(p.keys)
    idx = [*ids, "model"]
    by = [c for c in u.by if c != "step"]
    groups = idx if joint else [*by, "model"]
    pools = scores.partition_by(groups, as_dict=True)
    scales = _scales(p).partition_by(ids, as_dict=True)
    common = rng.random(count) if joint else np.empty(0)
    chunks = []
    for key, part in point.partition_by(idx, as_dict=True).items():
        info = scales[key[:-1]]
        group = key if joint else (*[info[c][0] for c in by], key[-1])
        pool = pools.get(group)
        if pool is None and u.transfer:
            pool = scores.filter(pl.col("model") == key[-1])
        if pool is None:
            raise ValueError("sample lacks conformal errors for a series")
        part = part.sort("step")
        matrix = pool.pivot(on="step", index=[*ids, "fold"], values="score").sort("fold", *ids)
        mat = matrix.select([str(v) for v in part["step"]]).drop_nulls().to_numpy()
        if not len(mat):
            raise ValueError("conformal sample requires at least one complete error path")
        draws = common if joint else rng.random(count)
        if symmetric and not joint:
            signs = rng.choice([-1.0, 1.0], count)
        errors = mat[(draws * len(mat)).astype(int)] * info["_scale"][0] * signs[:, None]
        chunks.append(_paths(part, errors))
    return _constraints(f, pl.concat(chunks))


def _paths(part: pl.DataFrame, errors: np.ndarray) -> pl.DataFrame:
    return (
        pl.DataFrame({"sample": np.arange(len(errors), dtype=np.uint32)})
        .join(part, how="cross")
        .with_columns((pl.col("pred") + pl.Series(errors.ravel())).alias("pred"))
    )


def _residuals(leaf: _engine.Leaf, joint: bool) -> pl.DataFrame:
    """Collect training innovations on the model scale, aligning dates for joint draws."""
    m, p = leaf.model, leaf.panel
    ids = [*p.keys, p.time]
    if isinstance(m, Statistical):
        history = _engine.history(p, _engine.inputs(m, p))
        fitted = m.insample_frame(leaf.data, history, p.keys, p.time)
    else:
        fitted = leaf.data.insample()
    actual = p.frame.select(*ids, pl.col(p.target).cast(pl.Float64).alias("actual"))
    errors = (
        fitted.lazy()
        .join(actual, on=ids, nulls_equal=True)
        .select(*ids, (pl.col("actual") - pl.col("pred")).alias("error"))
        .filter(pl.col("error").is_finite())
        .sort(ids)
        .collect()
    )
    if joint:
        count = fitted.select(pl.struct(*p.keys).n_unique()).item()
        errors = errors.filter(pl.len().over(p.time) == count)
        if not len(errors):
            raise ValueError(
                "joint sampling needs common residual dates. Try dependence='independent'"
            )
    return errors


def _statistical_paths(
    m: Statistical,
    leaf: _engine.Leaf,
    p: Panel,
    base: pl.DataFrame,
    innovations: pl.DataFrame,
    h: int,
    update: bool,
) -> pl.DataFrame:
    ids = [*p.keys, p.time]
    panel = _engine.restrict(p, leaf.keys)
    scaled = leaf.panel
    state = leaf.data
    if update:
        scaled = apply_transforms(m.transforms, panel, leaf.states) if m.transforms else panel
        training = _engine.history(scaled, _engine.inputs(m, scaled))
        state = m.update_frame(state, training, p.keys, p.time, p.target)
    if m.transforms:
        future = (
            scaled.extend(h)
            ._indexed()
            .filter(pl.col("__step").is_between(1, h))
            .select(*ids, *m.known)
            .collect()
        )
        point = m.predict_frame(state, future, p.keys, p.time)
        base = base.drop("pred").join(point, on=ids, nulls_equal=True)
    offsets = m._propagate(state, innovations, p.keys, p.time, h)
    paths = (
        base.join(offsets, on=ids, nulls_equal=True)
        .with_columns((pl.col("pred") + pl.col("error")).alias("pred"))
        .drop("error")
    )
    return invert_transforms(m.transforms, paths, leaf.states, panel)


def _direct_paths(
    f: Any,
    name: str,
    p: Panel,
    point: pl.DataFrame,
    common: np.ndarray,
    rng: np.random.Generator,
    joint: bool,
) -> pl.DataFrame:
    """Learn multi-step errors only if paths are requested and cache them across edits."""
    from .splits import expanding

    label = f"{name}.paths"
    if label not in f.state:
        fc = f.spec.replace(
            models={name: f.spec.models[name]},
            adjustments=(),
            uncertainty=uncertainty.Uncertainty("_point"),
        )
        size = (
            f._history._with_cutoff()
            .filter(pl.col(p.time) <= pl.col("cutoff"))
            .group_by(p.keys)
            .len()
            .select(pl.col("len").min())
            .collect()
            .item()
        )
        # Leave at least half the history for training each estimator.
        folds = min(4, int(size or 0) // (2 * f.h))
        if folds < 1:
            raise ValueError(
                f"{name} sample requires enough history for a complete validation horizon"
            )
        bt = backtest(fc, f.panel, expanding(f.h, folds))
        f.state[label] = bt.select(
            *p.keys, "fold", "step", (pl.col("actual") - pl.col("pred")).alias("error")
        )
    scores = f.state[label]
    if joint:
        complete = (
            scores.group_by("fold")
            .agg(pl.col("error").is_finite().fill_null(False).all().alias("_valid"))
            .filter("_valid")
        )
        scores = scores.join(complete, on="fold", how="semi")
    groups = scores.partition_by(p.keys, as_dict=True)
    results = []
    for key, part in point.partition_by(p.keys, as_dict=True).items():
        if key not in groups:
            raise ValueError(f"{name} needs complete backtest error paths for {key}")
        part = part.sort("step")
        matrix = groups[key].pivot(on="step", index="fold", values="error").sort("fold")
        errors = matrix.select([str(step) for step in part["step"]]).drop_nulls().to_numpy()
        if not len(errors):
            raise ValueError(f"{name} sample needs complete residual paths")
        draw = common[:, 0] if joint else rng.random(len(common))
        results.append(_paths(part, errors[(draw * len(errors)).astype(int)]))
    return pl.concat(results)


def sample(
    f: Any, p: Panel, n: int, h: int, seed: int | None, dependence: str, errors: str, update: bool
) -> Iterator[pl.DataFrame]:
    if n < 1 or dependence not in ("joint", "independent"):
        raise ValueError("sample requires positive n and joint or independent dependence")
    if p.roles != f.panel.roles or p.freq != f.panel.freq:
        raise ValueError("sample data must have the fitted panel roles and frequency")
    if errors not in ("bootstrap", "normal", "t", "laplace", "skew_normal", "ged") or (
        errors != "bootstrap"
        and any(
            not isinstance(leaf.model, Statistical)
            for leaves in f._leaves.values()
            for leaf in leaves
        )
    ):
        raise ValueError(
            "parametric errors require statistical models and a supported distribution"
        )
    u = f.spec.uncertainty
    if u.kind == "conformal" and h > f.h:
        raise ValueError("conformal calibration needs a larger fit horizon")
    seed = u.seed if seed is None else seed
    rng = np.random.default_rng(seed)
    point = f._run(p, h, (), update).sort(*p.keys, "model", "step")
    joint = dependence == "joint"
    if not len(point):
        yield point.with_columns(sample=pl.lit(0, pl.UInt32))
        return
    can_split = not f.spec._cross and (
        u.kind == "conformal"
        or all(
            isinstance(leaf.model, (Statistical, Direct, MultiOutput))
            for leaves in f._leaves.values()
            for leaf in leaves
        )
    )
    batches = series_batches(point, p) if can_split else iter([point])
    if u.kind == "conformal":
        for batch in batches:
            stream = np.random.default_rng(seed) if joint else rng
            yield _cross_paths(f, p, f._adjust(batch, p), n, stream, joint).select(
                *point.columns, "sample"
            )
        return

    # A joint draw indexes the same dates for every batch. Each independent
    # model has its own stream so interleaving batches never changes its draws.
    common = rng.random((n, h))
    streams = {name: np.random.default_rng(rng.integers(2**63)) for name in f._leaves}
    residuals: dict[int, dict] = {}
    for batch in batches:
        yield _simulate_batch(f, p, batch, n, h, errors, update, joint, common, streams, residuals)


def _simulate_batch(
    f: Any,
    p: Panel,
    point: pl.DataFrame,
    n: int,
    h: int,
    errors: str,
    update: bool,
    joint: bool,
    common: np.ndarray,
    streams: dict,
    residuals: dict,
) -> pl.DataFrame:
    out: dict[str, pl.DataFrame] = {}
    ids = [*p.keys, p.time]
    for name, model in f.spec.models.items():
        if isinstance(model, _engine.NAMED):
            frame = pl.concat([out[k] for k in model.members])
            out[name] = f._combine(name, model, frame, p)
            continue
        rng = streams[name]
        selected = point.filter(pl.col("model") == name)
        chunks = []
        for leaf in f._leaves[name]:
            m = leaf.model
            base = (
                selected
                if leaf.keys is None
                else selected.join(leaf.keys, on=p.keys, how="semi", nulls_equal=True)
            )
            if not len(base):
                continue
            if isinstance(m, Constant):
                chunks.append(
                    base.join(pl.DataFrame({"sample": np.arange(n, dtype=np.uint32)}), how="cross")
                )
                continue
            if getattr(getattr(m, "capabilities", None), "sampling", False) and hasattr(
                leaf.data, "draw"
            ):
                for i in range(n):
                    draw = leaf.predict(p, h, (), update, seed=int(rng.integers(2**31)))
                    chunks.append(
                        base.drop("pred")
                        .join(draw, on=ids, nulls_equal=True)
                        .with_columns(sample=pl.lit(i, pl.UInt32))
                    )
                continue
            if isinstance(m, (Direct, MultiOutput)):
                chunks.append(_direct_paths(f, name, p, base, common, rng, joint))
                continue
            if not isinstance(m, (Statistical, Recursive)):
                raise ValueError(
                    f"{name} sample requires conformal or a model with a sampling distribution"
                )
            if id(leaf) not in residuals:
                residuals[id(leaf)] = _residuals(
                    leaf, joint and errors == "bootstrap"
                ).partition_by(p.keys, as_dict=True)
            pools = residuals[id(leaf)]
            draws = []
            for key, part in base.sort(ids).partition_by(p.keys, as_dict=True).items():
                if key not in pools:
                    raise ValueError(
                        f"{name} sample has no residuals for {key}. Use conformal transfer or refit"
                    )
                udraw = common if joint else rng.random((n, h))
                innovations = _draw(pools[key]["error"].to_numpy(), errors, udraw)
                draws.append(
                    _paths(part.with_columns(pred=pl.lit(0.0)), innovations).select(
                        *ids, "sample", pl.col("pred").alias("error")
                    )
                )
            samples = pl.concat(draws)
            if isinstance(m, Statistical):
                chunks.append(_statistical_paths(m, leaf, p, base, samples, h, update))
            else:
                for i, e in enumerate(samples.sort("sample").partition_by("sample")):
                    y = leaf.predict(p, h, (), update, errors=e.drop("sample"))
                    chunks.append(
                        base.drop("pred")
                        .join(y, on=ids, nulls_equal=True)
                        .with_columns(sample=pl.lit(i, pl.UInt32))
                    )
        if chunks:
            out[name] = pl.concat([c.select(*point.columns, "sample") for c in chunks])
    return f._adjust(pl.concat(list(out.values())), p)
