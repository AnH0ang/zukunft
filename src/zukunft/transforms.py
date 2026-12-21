"""Invertible training transformations with frame-valued fitted parameters."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import polars as pl

from ._expressions import numerical
from ._utils import Spec, names, qcols
from .features import _rolling_scale
from .panel import Length, Names, Panel, _distance, _names, steps

__all__ = [
    "log1p",
    "boxcox",
    "diff",
    "auto_diff",
    "detrend",
    "deseasonalize",
    "scale",
    "custom",
    "Transform",
]


class Transform(Protocol):
    """Frame protocol for custom path-dependent transforms.

    Parameters
    ----------
    name : str
        Unique identifier of the state frame.

    Returns
    -------
    Transform
        A stage implementing fit, apply and invert.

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


@dataclass(frozen=True)
class Stage(Spec):
    """An invertible transformation with parameters learned from history."""

    kind: str
    name: str
    by: tuple[str, ...] = ()
    on: Names | None = None
    method: str = ""
    season: Length = 1
    max_diffs: int = 1
    window: Length | None = None
    bias: str | None = None
    lmbda: float | None = None
    state: tuple[pl.Expr, ...] = ()
    forward: pl.Expr | None = None
    inverse: pl.Expr | None = None

    def fit(self, panel: Panel) -> pl.LazyFrame:
        """Return the lazy state plan for this panel."""
        return _fit(self, panel)


def log1p(*, bias: str | None = None, on: Names | None = None, name: str = "log1p") -> Stage:
    """Transform values with the natural logarithm of one plus the value.

    Parameters
    ----------
    bias
        Use 'smearing' to correct the point forecast with fitted residuals.
    on
        Column names or selector. The default is the target.
    name
        Unique stage name.

    Returns
    -------
    Stage
        A logarithmic transform.

    Examples
    --------
    >>> stage = log1p(bias="smearing")
    """
    if bias not in (None, "smearing"):
        raise ValueError("log1p bias must be None or 'smearing'.")
    return Stage("log1p", name, bias=bias, on=on)


def boxcox(
    lmbda: float | None = None,
    *,
    by: str | Sequence[str] | None = None,
    on: Names | None = None,
    name: str = "boxcox",
) -> Stage:
    """Apply the Box-Cox power transform to positive data.

    Parameters
    ----------
    lmbda
        Box-Cox power. Leave unset to estimate it from history.
    by
        Columns sharing fitted parameters. The default uses all series together.
    on
        Column names or selector. The default is the target.
    name
        Unique stage name.

    Returns
    -------
    Stage
        An invertible power transform.

    Examples
    --------
    >>> stage = boxcox(by="store")
    """
    return Stage("boxcox", name, by=tuple(names(by)), on=on, lmbda=lmbda)


def diff(k: Length = 1, *, name: str = "diff") -> Stage:
    """Subtract the value k steps earlier and invert by accumulating forecasts.

    Parameters
    ----------
    k
        Positive lag in steps or an aligned duration.
    name
        Unique stage name.

    Returns
    -------
    Stage
        A path-dependent transform fitted per series.

    Examples
    --------
    >>> stage = diff(7)
    """
    if isinstance(k, int) and k < 1:
        raise ValueError("diff needs a positive lag.")
    return Stage("diff", name, season=k)


def auto_diff(max_diffs: int = 2, season: Length = 1, *, name: str = "auto_diff") -> Stage:
    """Determine differencing order per series using a stationarity test.

    Parameters
    ----------
    max_diffs
        Maximum number of successive differences.
    season
        Differencing lag. Use 'auto' to estimate the period.
    name
        Unique stage name.

    Returns
    -------
    Stage
        A path-dependent transformation.

    Examples
    --------
    >>> stage = auto_diff(max_diffs=2, season="auto")
    """
    if max_diffs < 1 or (isinstance(season, int) and season < 1):
        raise ValueError("auto_diff needs positive max_diffs and season.")
    return Stage("auto_diff", name, season=season, max_diffs=max_diffs)


def detrend(*, name: str = "detrend") -> Stage:
    """Remove a least-squares linear trend from each series.

    Parameters
    ----------
    name
        State name.

    Returns
    -------
    Stage
        A stage that restores extrapolated trends on inversion.

    Examples
    --------
    >>> stage = detrend()
    """
    return Stage("detrend", name)


def deseasonalize(
    season: Length, *, method: str = "additive", name: str = "deseasonalize"
) -> Stage:
    """Remove and restore a seasonal profile per series.

    Parameters
    ----------
    season
        Length of one seasonal cycle.
    method
        Use 'additive' to subtract the seasonal effect or 'multiplicative' to divide
        by it.
    name
        Unique stage name.

    Returns
    -------
    Stage
        A seasonal transformation.

    Examples
    --------
    >>> stage = deseasonalize(7)
    """
    if method not in ("additive", "multiplicative"):
        raise ValueError("deseasonalize method must be additive or multiplicative.")
    if isinstance(season, int) and season < 1:
        raise ValueError("deseasonalize needs a positive seasonal period.")
    return Stage("deseasonalize", name, season=season, method=method)


def scale(
    method: str = "standard",
    *,
    by: str | Sequence[str] | None = None,
    on: Names | None = None,
    window: Length | None = None,
    name: str = "scale",
) -> Stage:
    """Normalize numeric columns over the training history.

    Parameters
    ----------
    method
        standard, minmax, robust, robust_mad or mean_abs.
    by
        Columns sharing fitted parameters. The default uses all series together.
    on
        Column names or selector. The default is the target.
    window
        Optional trailing target window for the 'mean_abs' method.
    name
        Unique stage name.

    Returns
    -------
    Stage
        A linear rescaling with unit divisor for constant groups.

    Examples
    --------
    >>> stage = scale("robust", by=["store", "sku"])
    """
    if method not in {"standard", "minmax", "robust", "robust_mad", "mean_abs"}:
        raise ValueError("scale method must be standard, minmax, robust, robust_mad or mean_abs.")
    if window is not None and (
        method != "mean_abs" or on is not None or (isinstance(window, int) and window < 1)
    ):
        raise ValueError("scale window requires mean_abs on the target and a positive length.")
    return Stage("scale", name, by=tuple(names(by)), on=on, method=method, window=window)


def custom(
    state: Sequence[pl.Expr],
    apply: pl.Expr,
    invert: pl.Expr,
    *,
    by: str | Sequence[str] | None = None,
    name: str = "custom",
) -> Stage:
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
    return Stage(
        "custom",
        name,
        by=tuple(names(by)),
        on=apply.meta.output_name(),
        state=tuple(state),
        forward=apply,
        inverse=invert,
    )


def _inputs(stage: Stage, p: Panel) -> tuple[str, ...]:
    schema = p.frame.collect_schema()
    cols = _names(schema, stage.on) if stage.on is not None else (p.target,)
    if set(cols) - set(schema):
        raise ValueError(f"{stage.name} references an unknown column. Check on=.")
    if set(cols) & set((*p.keys, p.time)):
        raise ValueError(
            f"{stage.name} cannot transform keys or time. Select value columns with on=."
        )
    if set(stage.by) - set((*p.keys, *p.static)):
        raise ValueError(f"{stage.name} by= requires keys or static columns.")
    return tuple(c for c in cols if schema[c].is_numeric() or stage.kind != "scale")


def _groups(stage: Stage, p: Panel) -> tuple[str, ...]:
    if stage.window is not None or stage.kind in {"diff", "auto_diff", "detrend", "deseasonalize"}:
        return p.keys
    return stage.by


def _label(column: str, parameter: str, cols: tuple[str, ...]) -> str:
    return parameter if len(cols) == 1 else f"{column}_{parameter}"


def _stats(x: pl.Expr, method: str) -> tuple[pl.Expr, pl.Expr]:
    if method == "standard":
        return x.mean(), x.std(ddof=0)
    if method == "minmax":
        return x.min(), x.max() - x.min()
    if method == "robust":
        return x.median(), x.quantile(0.75, "linear") - x.quantile(0.25, "linear")
    if method == "robust_mad":
        return x.median(), (x - x.median()).abs().median()
    return pl.lit(0.0), x.abs().mean()


def _fit(stage: Stage, p: Panel) -> pl.LazyFrame:
    kind = stage.kind
    cols = _inputs(stage, p)
    by = _groups(stage, p)
    hist = p._indexed().filter(pl.col("__step") <= 0)
    if "_zk_flag" in hist.collect_schema():
        hist = hist.with_columns(
            pl.when(~pl.col("_zk_flag").fill_null(False)).then(pl.col(p.target)).alias(p.target)
        )
    y = pl.col(p.target).cast(pl.Float64)
    aggs: list[pl.Expr] = []
    if kind == "log1p":
        return pl.LazyFrame({"smearing": [1.0]})
    if kind == "custom":
        aggs = list(stage.state)
        if any(expr.meta.output_name() in p.frame.collect_schema() for expr in aggs):
            raise ValueError(
                f"{stage.name} has a state column that collides with panel data. Assign it an alias."
            )
    elif kind == "scale":
        for col in cols:
            x = pl.col(col).cast(pl.Float64)
            if stage.window is not None:
                x = x.tail(steps(stage.window, p.freq))
            center, scale_value = _stats(x, stage.method)
            zero = (scale_value == 0).fill_null(True)
            aggs.extend(
                [
                    center.alias(_label(col, "center", cols)),
                    pl.when(zero)
                    .then(1.0)
                    .otherwise(scale_value)
                    .alias(_label(col, "scale", cols)),
                    zero.alias(_label(col, "zero_variance", cols)),
                ]
            )
    elif kind == "boxcox":
        for col in cols:
            x = pl.col(col).cast(pl.Float64)
            power = (
                pl.lit(float(stage.lmbda))
                if stage.lmbda is not None
                else numerical(x.drop_nulls(), "boxcox_lambda")
            )
            aggs.append(power.alias(_label(col, "lambda", cols)))
    elif kind in {"diff", "auto_diff"}:
        period = steps(stage.season, p.freq) if stage.season != "auto" else 1
        lag = numerical(y, "season_length") if stage.season == "auto" else pl.lit(period)
        d = (
            numerical(y, "ndiffs", max_diffs=stage.max_diffs, season=period)
            if kind == "auto_diff"
            else pl.lit(1)
        )
        aggs.extend(
            [
                lag.cast(pl.Int64).alias("period"),
                d.cast(pl.Int64).alias("order"),
                y.tail(stage.max_diffs * period).alias("last")
                if stage.season != "auto"
                else y.alias("last"),
            ]
        )
    elif kind == "detrend":
        x = pl.col("__step").cast(pl.Float64).filter(y.is_not_null())
        slope = (pl.cov(x, y.drop_nulls()) / x.var()).fill_nan(0.0).fill_null(0.0)
        aggs = [
            pl.col("cutoff").first().alias("origin"),
            slope.alias("slope"),
            (y.mean() - slope * x.mean()).alias("intercept"),
        ]
    elif kind == "deseasonalize":
        season = steps(stage.season, p.freq)
        hist = hist.with_columns((pl.col("__step") % season).alias("_phase"))
        avg = y.mean().over(by)
        effects = y / avg if stage.method == "multiplicative" else y - avg
        hist = hist.with_columns(effects.alias("_effect"))
        phases = hist.group_by(*by, "_phase").agg(
            pl.col("_effect").mean().alias("_effect"), pl.col("cutoff").first().alias("origin")
        )
        return (
            phases.group_by(by)
            .agg(pl.col("origin").first(), pl.col("_effect").sort_by("_phase").alias("seasonal"))
            .sort(by)
        )
    if not aggs:
        return pl.LazyFrame({"_identity": [True]})
    return hist.group_by(by).agg(aggs).sort(by) if by else hist.select(aggs)


def _attach(frame: pl.LazyFrame, state: pl.LazyFrame, p: Panel, stage: Stage) -> pl.LazyFrame:
    by = _groups(stage, p)
    if stage.kind != "custom":
        state = state.rename(
            {name: f"_zk_{name}" for name in state.collect_schema() if name not in by}
        )
    missing = set(by) - set(frame.collect_schema())
    if missing:
        labels = p.frame.group_by(p.keys).agg(pl.col(c).drop_nulls().first() for c in missing)
        frame = frame.join(labels, on=p.keys, how="left", nulls_equal=True)
    if not by:
        return frame.join(state, how="cross")
    return frame.join(state, on=by, how="left", nulls_equal=True)


def _point(
    x: pl.Expr,
    col: str,
    cols: tuple[str, ...],
    stage: Stage,
    p: Panel,
    reverse: bool,
    correct_bias: bool = False,
) -> pl.Expr:
    def param(key: str) -> pl.Expr:
        return pl.col(f"_zk_{_label(col, key, cols)}")

    x = x.cast(pl.Float64)
    if stage.kind == "scale":
        scale_value = param("scale")
        center = param("center")
        return x * scale_value + center if reverse else (x - center) / scale_value
    if stage.kind == "log1p":
        correction = (
            pl.col("_zk_smearing") if stage.bias == "smearing" and correct_bias else pl.lit(1.0)
        )
        return x.exp() * correction - 1 if reverse else x.log1p()
    if stage.kind == "boxcox":
        power = param("lambda")
        if reverse:
            return (
                pl.when(power.abs() < 1e-10).then(x.exp()).otherwise((1 + power * x).pow(1 / power))
            )
        value = pl.when(power.abs() < 1e-10).then(x.log()).otherwise((x.pow(power) - 1) / power)
        return pl.when(x <= 0).then(float("nan")).otherwise(value)
    delta = _distance(pl.col("_zk_origin"), pl.col(p.time), p.freq, p._dtype)
    if stage.kind == "detrend":
        base = pl.col("_zk_slope") * delta + pl.col("_zk_intercept")
    else:
        phase = delta % steps(stage.season, p.freq)
        base = pl.col("_zk_seasonal").list.get(phase, null_on_oob=True)
        if stage.method == "multiplicative":
            return x * base if reverse else x / base
    return x + base if reverse else x - base


def _difference(
    frame: pl.LazyFrame, stage: Stage, p: Panel, limit: int | None = None
) -> pl.LazyFrame:
    target = pl.col(p.target).cast(pl.Float64)
    period = pl.col("_zk_period").first()
    for i in range(stage.max_diffs if limit is None else limit):
        diff_value = (target - target.shift(period)).over(p.keys, order_by=p.time)
        frame = frame.with_columns(
            pl.when(pl.col("_zk_order") > i).then(diff_value).otherwise(target).alias(p.target)
        )
    return frame


def _apply(stage: Stage, p: Panel, state: pl.LazyFrame) -> Panel:
    schema = p.frame.collect_schema().names()
    cols = _inputs(stage, p)
    frame = _attach(p.frame, state, p, stage)
    if stage.kind in {"diff", "auto_diff"}:
        frame = _difference(frame, stage, p)
    elif stage.kind == "custom":
        assert stage.forward is not None
        frame = frame.with_columns(stage.forward)
    elif stage.window is not None:
        n = steps(stage.window, p.freq)
        raw = f"_zk_mean_abs_{n}"
        scale_value = _rolling_scale(p, p.target, n, 1)
        frame = frame.with_columns(
            pl.col(p.target).alias(raw), (pl.col(p.target) / scale_value).alias(p.target)
        )
        schema.append(raw)
    else:
        frame = frame.with_columns(
            _point(pl.col(c), c, cols, stage, p, False).alias(c) for c in cols
        )
    return p.replace(frame=frame.select(schema).sort(*p.keys, p.time))


def _restore_path(
    frame: pl.LazyFrame, stage: Stage, p: Panel, state: pl.LazyFrame, values: list[str]
) -> pl.LazyFrame:
    """Undo each difference, using real lags in-sample and phase sums after cutoff."""
    ids = [*p.keys, p.time]
    path = [
        *p.keys,
        *[c for c in ("sample", "scenario", "model", "fold") if c in frame.collect_schema()],
    ]
    source = _attach(p._indexed().filter(pl.col("__step") <= 0), state, p, stage)
    frame = frame.join(
        p._cutoffs().rename({"cutoff": "_zk_cut"}), on=p.keys, how="left", nulls_equal=True
    )
    step = _distance(pl.col("_zk_cut"), pl.col(p.time), p.freq, p._dtype)
    period = pl.col("_zk_period")
    frame = frame.with_columns(step.alias("_zk_step"), (step % period).alias("_zk_phase"))
    for i in reversed(range(stage.max_diffs)):
        base = _difference(source, stage, p, i)
        prior = pl.col(p.target).shift(period.first()).over(p.keys, order_by=p.time)
        lags = base.select(*ids, prior.alias("_zk_prev"))
        last = base.group_by(p.keys).agg(
            pl.col(p.target).sort_by(p.time).alias("_zk_anchor_history")
        )
        frame = frame.join(lags, on=ids, how="left", nulls_equal=True).join(
            last, on=p.keys, how="left", nulls_equal=True
        )
        future = pl.col("_zk_step") > 0
        anchor = pl.col("_zk_anchor_history").list.get(
            ((step - 1) % period) - period, null_on_oob=True
        )
        for value in values:
            x = pl.col(value)
            acc = (
                pl.when(future)
                .then(x)
                .otherwise(0.0)
                .cum_sum()
                .over([*path, "_zk_phase"], order_by=p.time)
            )
            restored = pl.when(future).then(anchor + acc).otherwise(pl.col("_zk_prev") + x)
            frame = frame.with_columns(
                pl.when(pl.col("_zk_order") > i).then(restored).otherwise(x).alias(value)
            )
        frame = frame.drop("_zk_prev", "_zk_anchor_history")
    return frame


def _invert(stage: Stage, p: Panel, frame: pl.LazyFrame, state: pl.LazyFrame) -> pl.LazyFrame:
    schema = frame.collect_schema().names()
    cols = _inputs(stage, p)
    if p.target not in cols:
        return frame
    values = ["pred", *qcols(frame)]
    frame = _attach(frame, state, p, stage)
    if stage.kind in {"diff", "auto_diff"}:
        frame = _restore_path(frame, stage, p, state, values)
    elif stage.kind == "custom":
        assert stage.inverse is not None
        for c in values:
            frame = frame.with_columns(pl.col(c).alias(p.target)).with_columns(
                stage.inverse.alias(c)
            )
    elif stage.window is not None:
        n = steps(stage.window, p.freq)
        rolling = _rolling_scale(p, p.target, n, 1)
        divisors = p.frame.select(*p.keys, p.time, rolling.alias("_zk_rolling"))
        frame = frame.join(divisors, on=[*p.keys, p.time], how="left", nulls_equal=True)
        frame = frame.join(
            p._cutoffs().rename({"cutoff": "_zk_cut"}), on=p.keys, how="left", nulls_equal=True
        )
        factor = (
            pl.when(pl.col(p.time) > pl.col("_zk_cut"))
            .then(pl.col("_zk_scale"))
            .otherwise(pl.col("_zk_rolling"))
        )
        frame = frame.with_columns(pl.col(c) * factor for c in values)
    else:
        frame = frame.with_columns(
            _point(pl.col(c), p.target, cols, stage, p, True, c == "pred").alias(c) for c in values
        )
    return frame.select(schema)


def _run(
    stages: Sequence[Any], p: Panel, fit: bool, fitted: Mapping[str, pl.DataFrame] | None = None
) -> tuple[Panel, dict[str, pl.DataFrame]]:
    states: dict[str, pl.DataFrame] = {}
    for stage in stages:
        state = fitted[stage.name].lazy() if fitted is not None else stage.fit(p)
        if fit:
            if stage.name in states:
                raise ValueError(f"Duplicate transform name {stage.name!r}. Assign a unique name=.")
            states[stage.name] = state.collect()
            state = states[stage.name].lazy()
        if isinstance(stage, Stage):
            p = _apply(stage, p, state)
            cols = _inputs(stage, p)
        else:
            p = p.replace(frame=stage.apply(p.frame, state))
            cols = (p.target,)
        if (
            fit
            and cols
            and p.frame.select(
                pl.any_horizontal(pl.col(c).cast(pl.Float64).is_finite().not_() for c in cols).any()
            )
            .collect()
            .item()
        ):
            raise ValueError(
                f"Transform {stage.name!r} produced non-finite values. Check the input domain."
            )
    return p, states


def plan_transforms(stages: Sequence[Any], panel: Panel) -> Panel:
    return _run(stages, panel, False)[0]


def fit_transforms(stages: Sequence[Any], panel: Panel) -> tuple[Panel, dict[str, pl.DataFrame]]:
    return _run(stages, panel, True)


def apply_transforms(
    stages: Sequence[Any], panel: Panel, state: Mapping[str, pl.DataFrame]
) -> Panel:
    return _run(stages, panel, False, state)[0]


def invert_transforms(
    stages: Sequence[Any], pred: pl.DataFrame, state: Mapping[str, pl.DataFrame], panel: Panel
) -> pl.DataFrame:
    if not stages:
        return pred
    frame = pred.lazy().with_row_index("_zk_row")
    for i in reversed(range(len(stages))):
        stage = stages[i]
        params = state[stage.name].lazy()
        if isinstance(stage, Stage):
            p = (
                apply_transforms(stages[:i], panel, state)
                if stage.kind in {"diff", "auto_diff"} or stage.window
                else panel
            )
            frame = _invert(stage, p, frame, params)
        else:
            frame = stage.invert(frame, params)
    return frame.sort("_zk_row").drop("_zk_row").collect()


def smearing(
    states: dict[str, pl.DataFrame], stages: Sequence[Any], p: Panel, insample: pl.DataFrame
) -> None:
    """Estimate Duan's smearing factor from the fitted log residuals."""
    for stage in stages:
        if getattr(stage, "bias", None) == "smearing":
            ids = [*p.keys, p.time]
            data = p.frame.select(*ids, p.target).join(
                insample.lazy().select(*ids, "pred"), on=ids, nulls_equal=True
            )
            factor = (pl.col(p.target) + 1) / (pl.col("pred") + 1)
            states[stage.name] = data.select(
                factor.filter(factor.is_finite()).mean().fill_null(1.0).alias("smearing")
            ).collect()


def check_transform(stage: Any, panel: Panel) -> None:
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

    Examples
    --------
    >>> from zukunft import datasets
    >>> check_transform(scale("standard"), datasets.air_passengers().train)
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
