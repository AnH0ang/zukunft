"""Invertible training transformations with frame-valued fitted parameters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, Protocol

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


def _history(p: Panel) -> pl.LazyFrame:
    hist = p._indexed().filter(pl.col("__step") <= 0)
    if "_zk_flag" in hist.collect_schema():
        hist = hist.with_columns(
            pl.when(~pl.col("_zk_flag").fill_null(False)).then(pl.col(p.target)).alias(p.target)
        )
    return hist


def _prefix(column: str, cols: tuple[str, ...]) -> str:
    return "" if len(cols) == 1 else f"{column}_"


@dataclass(frozen=True)
class Stage(Spec, ABC):
    """An invertible transformation with parameters learned from history."""

    name: str
    by: tuple[str, ...] = field(default=(), kw_only=True)
    on: Names | None = field(default=None, kw_only=True)
    kind: ClassVar[str]
    differenced: ClassVar[bool] = False
    _per_series: ClassVar[bool] = False
    _numeric_only: ClassVar[bool] = False
    _prefix_state: ClassVar[bool] = True

    @property
    def needs_history(self) -> bool:
        """Whether inversion requires the preceding stages' transformed history."""
        return self.differenced

    def _inputs(self, p: Panel) -> tuple[str, ...]:
        schema = p.frame.collect_schema()
        cols = _names(schema, self.on) if self.on is not None else (p.target,)
        if set(cols) - set(schema):
            raise ValueError(f"{self.name} references an unknown column. Check on=.")
        if set(cols) & set((*p.keys, p.time)):
            raise ValueError(
                f"{self.name} cannot transform keys or time. Select value columns with on=."
            )
        if set(self.by) - set((*p.keys, *p.static)):
            raise ValueError(f"{self.name} by= requires keys or static columns.")
        return tuple(c for c in cols if not self._numeric_only or schema[c].is_numeric())

    def _groups(self, p: Panel) -> tuple[str, ...]:
        return p.keys if self._per_series else self.by

    def _aggregate(self, p: Panel, aggs: Sequence[pl.Expr]) -> pl.LazyFrame:
        if not aggs:
            return pl.LazyFrame({"_identity": [True]})
        by = self._groups(p)
        hist = _history(p)
        return hist.group_by(by).agg(aggs).sort(by) if by else hist.select(aggs)

    def _attach(self, frame: pl.LazyFrame, state: pl.LazyFrame, p: Panel) -> pl.LazyFrame:
        by = self._groups(p)
        if self._prefix_state:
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

    @abstractmethod
    def fit(self, panel: Panel) -> pl.LazyFrame:
        """Return the lazy state plan for this panel."""

    def apply(self, panel: Panel, state: pl.LazyFrame) -> Panel:
        """Map the panel to the model's training scale."""
        frame = self._attach(panel.frame, state, panel)
        result = self._apply(panel, frame).select(panel.frame.collect_schema().names())
        return panel.replace(frame=result.sort(*panel.keys, panel.time))

    @abstractmethod
    def _apply(self, p: Panel, frame: pl.LazyFrame) -> pl.LazyFrame:
        """Transform the frame after joining its fitted parameters."""

    def invert(self, panel: Panel, frame: pl.LazyFrame, state: pl.LazyFrame) -> pl.LazyFrame:
        """Return forecasts to the original target scale."""
        if panel.target not in self._inputs(panel):
            return frame
        schema = frame.collect_schema().names()
        values = ["pred", *qcols(frame)]
        joined = self._attach(frame, state, panel)
        return self._invert(panel, joined, state, values).select(schema)

    @abstractmethod
    def _invert(
        self, p: Panel, frame: pl.LazyFrame, state: pl.LazyFrame, values: list[str]
    ) -> pl.LazyFrame:
        """Restore the point prediction and every requested quantile."""


class _Point(Stage):
    """Apply one monotone expression to each selected column."""

    @abstractmethod
    def _point(
        self, x: pl.Expr, p: Panel, prefix: str, *, reverse: bool, correct_bias: bool = False
    ) -> pl.Expr:
        """Map a column using its fitted parameters."""

    def _apply(self, p: Panel, frame: pl.LazyFrame) -> pl.LazyFrame:
        cols = self._inputs(p)
        return frame.with_columns(
            self._point(
                pl.col(c).cast(pl.Float64), p, "_zk_" + _prefix(c, cols), reverse=False
            ).alias(c)
            for c in cols
        )

    def _invert(
        self, p: Panel, frame: pl.LazyFrame, state: pl.LazyFrame, values: list[str]
    ) -> pl.LazyFrame:
        prefix = "_zk_" + _prefix(p.target, self._inputs(p))
        return frame.with_columns(
            self._point(
                pl.col(c).cast(pl.Float64), p, prefix, reverse=True, correct_bias=c == "pred"
            ).alias(c)
            for c in values
        )


@dataclass(frozen=True)
class _Log1p(_Point):
    kind = "log1p"
    bias: str | None

    def __post_init__(self) -> None:
        if self.bias not in (None, "smearing"):
            raise ValueError("log1p bias must be None or 'smearing'.")

    def fit(self, panel: Panel) -> pl.LazyFrame:
        self._inputs(panel)
        return pl.LazyFrame({"smearing": [1.0]})

    def _point(
        self, x: pl.Expr, p: Panel, prefix: str, *, reverse: bool, correct_bias: bool = False
    ) -> pl.Expr:
        correction = (
            pl.col("_zk_smearing") if self.bias == "smearing" and correct_bias else pl.lit(1.0)
        )
        return x.exp() * correction - 1 if reverse else x.log1p()

    @staticmethod
    def smearing(p: Panel, insample: pl.DataFrame) -> pl.DataFrame:
        ids = [*p.keys, p.time]
        data = p.frame.select(*ids, p.target).join(
            insample.lazy().select(*ids, "pred"), on=ids, nulls_equal=True
        )
        factor = (pl.col(p.target) + 1) / (pl.col("pred") + 1)
        return data.select(
            factor.filter(factor.is_finite()).mean().fill_null(1.0).alias("smearing")
        ).collect()


def log1p(*, bias: str | None = None, on: Names | None = None, name: str = "log1p") -> _Log1p:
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
    return _Log1p(name, bias, on=on)


@dataclass(frozen=True)
class _BoxCox(_Point):
    kind = "boxcox"
    lmbda: float | None

    def fit(self, panel: Panel) -> pl.LazyFrame:
        cols = self._inputs(panel)
        aggs = []
        for col in cols:
            x = pl.col(col).cast(pl.Float64)
            power = (
                pl.lit(float(self.lmbda))
                if self.lmbda is not None
                else numerical(x.drop_nulls(), "boxcox_lambda")
            )
            aggs.append(power.alias(_prefix(col, cols) + "lambda"))
        return self._aggregate(panel, aggs)

    def _point(
        self, x: pl.Expr, p: Panel, prefix: str, *, reverse: bool, correct_bias: bool = False
    ) -> pl.Expr:
        power = pl.col(prefix + "lambda")
        if reverse:
            return (
                pl.when(power.abs() < 1e-10).then(x.exp()).otherwise((1 + power * x).pow(1 / power))
            )
        value = pl.when(power.abs() < 1e-10).then(x.log()).otherwise((x.pow(power) - 1) / power)
        return pl.when(x <= 0).then(float("nan")).otherwise(value)


def boxcox(
    lmbda: float | None = None,
    *,
    by: str | Sequence[str] | None = None,
    on: Names | None = None,
    name: str = "boxcox",
) -> _BoxCox:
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
    return _BoxCox(name, lmbda, by=tuple(names(by)), on=on)


@dataclass(frozen=True)
class _Difference(Stage):
    kind = "diff"
    differenced = True
    _per_series = True
    season: Length
    max_diffs: int = 1

    def __post_init__(self) -> None:
        if isinstance(self.season, int) and self.season < 1:
            raise ValueError("diff needs a positive lag.")

    def _order(self, y: pl.Expr, period: int) -> pl.Expr:
        return pl.lit(1)

    def fit(self, panel: Panel) -> pl.LazyFrame:
        y = pl.col(panel.target).cast(pl.Float64)
        period = steps(self.season, panel.freq) if self.season != "auto" else 1
        lag = numerical(y, "season_length") if self.season == "auto" else pl.lit(period)
        last = y if self.season == "auto" else y.tail(self.max_diffs * period)
        return self._aggregate(
            panel,
            [
                lag.cast(pl.Int64).alias("period"),
                self._order(y, period).cast(pl.Int64).alias("order"),
                last.alias("last"),
            ],
        )

    def _apply(self, p: Panel, frame: pl.LazyFrame, limit: int | None = None) -> pl.LazyFrame:
        target = pl.col(p.target).cast(pl.Float64)
        period = pl.col("_zk_period").first()
        for i in range(self.max_diffs if limit is None else limit):
            diff_value = (target - target.shift(period)).over(p.keys, order_by=p.time)
            frame = frame.with_columns(
                pl.when(pl.col("_zk_order") > i).then(diff_value).otherwise(target).alias(p.target)
            )
        return frame

    def _invert(
        self, p: Panel, frame: pl.LazyFrame, state: pl.LazyFrame, values: list[str]
    ) -> pl.LazyFrame:
        """Undo each difference, using real lags in-sample and phase sums after cutoff."""
        ids = [*p.keys, p.time]
        path = [
            *p.keys,
            *[c for c in ("sample", "scenario", "model", "fold") if c in frame.collect_schema()],
        ]
        source = self._attach(p._indexed().filter(pl.col("__step") <= 0), state, p)
        frame = frame.join(
            p._cutoffs().rename({"cutoff": "_zk_cut"}), on=p.keys, how="left", nulls_equal=True
        )
        step = _distance(pl.col("_zk_cut"), pl.col(p.time), p.freq, p._dtype)
        period = pl.col("_zk_period")
        frame = frame.with_columns(step.alias("_zk_step"), (step % period).alias("_zk_phase"))
        for i in reversed(range(self.max_diffs)):
            base = self._apply(p, source, i)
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


def diff(k: Length = 1, *, name: str = "diff") -> _Difference:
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
    return _Difference(name, k)


@dataclass(frozen=True)
class _AutoDifference(_Difference):
    kind = "auto_diff"

    def __post_init__(self) -> None:
        if self.max_diffs < 1 or (isinstance(self.season, int) and self.season < 1):
            raise ValueError("auto_diff needs positive max_diffs and season.")

    def _order(self, y: pl.Expr, period: int) -> pl.Expr:
        return numerical(y, "ndiffs", max_diffs=self.max_diffs, season=period)


def auto_diff(
    max_diffs: int = 2, season: Length = 1, *, name: str = "auto_diff"
) -> _AutoDifference:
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
    return _AutoDifference(name, season, max_diffs)


@dataclass(frozen=True)
class _Detrend(_Point):
    kind = "detrend"
    _per_series = True

    def fit(self, panel: Panel) -> pl.LazyFrame:
        y = pl.col(panel.target).cast(pl.Float64)
        x = pl.col("__step").cast(pl.Float64).filter(y.is_not_null())
        slope = (pl.cov(x, y.drop_nulls()) / x.var()).fill_nan(0.0).fill_null(0.0)
        aggs = [
            pl.col("cutoff").first().alias("origin"),
            slope.alias("slope"),
            (y.mean() - slope * x.mean()).alias("intercept"),
        ]
        return self._aggregate(panel, aggs)

    def _point(
        self, x: pl.Expr, p: Panel, prefix: str, *, reverse: bool, correct_bias: bool = False
    ) -> pl.Expr:
        delta = _distance(pl.col("_zk_origin"), pl.col(p.time), p.freq, p._dtype)
        base = pl.col("_zk_slope") * delta + pl.col("_zk_intercept")
        return x + base if reverse else x - base


def detrend(*, name: str = "detrend") -> _Detrend:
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
    return _Detrend(name)


@dataclass(frozen=True)
class _Deseasonalize(_Point):
    kind = "deseasonalize"
    _per_series = True
    season: Length
    method: str

    def __post_init__(self) -> None:
        if self.method not in ("additive", "multiplicative"):
            raise ValueError("deseasonalize method must be additive or multiplicative.")
        if isinstance(self.season, int) and self.season < 1:
            raise ValueError("deseasonalize needs a positive seasonal period.")

    def fit(self, panel: Panel) -> pl.LazyFrame:
        by = panel.keys
        hist = _history(panel)
        y = pl.col(panel.target).cast(pl.Float64)
        season = steps(self.season, panel.freq)
        hist = hist.with_columns((pl.col("__step") % season).alias("_phase"))
        avg = y.mean().over(by)
        effects = y / avg if self.method == "multiplicative" else y - avg
        hist = hist.with_columns(effects.alias("_effect"))
        phases = hist.group_by(*by, "_phase").agg(
            pl.col("_effect").mean().alias("_effect"), pl.col("cutoff").first().alias("origin")
        )
        return (
            phases.group_by(by)
            .agg(pl.col("origin").first(), pl.col("_effect").sort_by("_phase").alias("seasonal"))
            .sort(by)
        )

    def _point(
        self, x: pl.Expr, p: Panel, prefix: str, *, reverse: bool, correct_bias: bool = False
    ) -> pl.Expr:
        delta = _distance(pl.col("_zk_origin"), pl.col(p.time), p.freq, p._dtype)
        phase = delta % steps(self.season, p.freq)
        base = pl.col("_zk_seasonal").list.get(phase, null_on_oob=True)
        if self.method == "multiplicative":
            return x * base if reverse else x / base
        return x + base if reverse else x - base


def deseasonalize(
    season: Length, *, method: str = "additive", name: str = "deseasonalize"
) -> _Deseasonalize:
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
    return _Deseasonalize(name, season, method)


@dataclass(frozen=True)
class _Scale(_Point):
    kind = "scale"
    _numeric_only = True
    method: str
    window: Length | None

    def __post_init__(self) -> None:
        if self.method not in {"standard", "minmax", "robust", "robust_mad", "mean_abs"}:
            raise ValueError(
                "scale method must be standard, minmax, robust, robust_mad or mean_abs."
            )
        if self.window is not None and (
            self.method != "mean_abs"
            or self.on is not None
            or (isinstance(self.window, int) and self.window < 1)
        ):
            raise ValueError("scale window requires mean_abs on the target and a positive length.")

    @property
    def needs_history(self) -> bool:
        return self.window is not None

    def _groups(self, p: Panel) -> tuple[str, ...]:
        return p.keys if self.window is not None else self.by

    def _stats(self, x: pl.Expr) -> tuple[pl.Expr, pl.Expr]:
        if self.method == "standard":
            return x.mean(), x.std(ddof=0)
        if self.method == "minmax":
            return x.min(), x.max() - x.min()
        if self.method == "robust":
            return x.median(), x.quantile(0.75, "linear") - x.quantile(0.25, "linear")
        if self.method == "robust_mad":
            return x.median(), (x - x.median()).abs().median()
        return pl.lit(0.0), x.abs().mean()

    def fit(self, panel: Panel) -> pl.LazyFrame:
        cols = self._inputs(panel)
        aggs = []
        for col in cols:
            x = pl.col(col).cast(pl.Float64)
            if self.window is not None:
                x = x.tail(steps(self.window, panel.freq))
            center, scale_value = self._stats(x)
            zero = (scale_value == 0).fill_null(True)
            prefix = _prefix(col, cols)
            aggs.extend(
                [
                    center.alias(prefix + "center"),
                    pl.when(zero).then(1.0).otherwise(scale_value).alias(prefix + "scale"),
                    zero.alias(prefix + "zero_variance"),
                ]
            )
        return self._aggregate(panel, aggs)

    def _point(
        self, x: pl.Expr, p: Panel, prefix: str, *, reverse: bool, correct_bias: bool = False
    ) -> pl.Expr:
        scale_value = pl.col(prefix + "scale")
        center = pl.col(prefix + "center")
        return x * scale_value + center if reverse else (x - center) / scale_value

    def apply(self, panel: Panel, state: pl.LazyFrame) -> Panel:
        if self.window is None:
            return super().apply(panel, state)
        n = steps(self.window, panel.freq)
        raw = f"_zk_mean_abs_{n}"
        if raw in panel.frame.collect_schema():
            raise pl.exceptions.DuplicateError(
                f"{self.name} needs {raw!r} for target history, but that column already exists."
            )
        scale_value = _rolling_scale(panel, panel.target, n, 1)
        frame = panel.frame.with_columns(
            pl.col(panel.target).alias(raw),
            (pl.col(panel.target) / scale_value).alias(panel.target),
        )
        return panel.replace(frame=frame.sort(*panel.keys, panel.time))

    def _invert(
        self, p: Panel, frame: pl.LazyFrame, state: pl.LazyFrame, values: list[str]
    ) -> pl.LazyFrame:
        if self.window is None:
            return super()._invert(p, frame, state, values)
        n = steps(self.window, p.freq)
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
        return frame.with_columns(pl.col(c) * factor for c in values)


def scale(
    method: str = "standard",
    *,
    by: str | Sequence[str] | None = None,
    on: Names | None = None,
    window: Length | None = None,
    name: str = "scale",
) -> _Scale:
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
    return _Scale(name, method, window, by=tuple(names(by)), on=on)


@dataclass(frozen=True)
class _Custom(Stage):
    kind = "custom"
    _prefix_state = False
    state: tuple[pl.Expr, ...]
    forward: pl.Expr
    inverse: pl.Expr

    def fit(self, panel: Panel) -> pl.LazyFrame:
        self._inputs(panel)
        schema = panel.frame.collect_schema()
        if any(expr.meta.output_name() in schema for expr in self.state):
            raise ValueError(
                f"{self.name} has a state column that collides with panel data. Assign it an alias."
            )
        return self._aggregate(panel, self.state)

    def _apply(self, p: Panel, frame: pl.LazyFrame) -> pl.LazyFrame:
        return frame.with_columns(self.forward)

    def _invert(
        self, p: Panel, frame: pl.LazyFrame, state: pl.LazyFrame, values: list[str]
    ) -> pl.LazyFrame:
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
) -> _Custom:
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
    return _Custom(
        name,
        by=tuple(names(by)),
        on=apply.meta.output_name(),
        state=tuple(state),
        forward=apply,
        inverse=invert,
    )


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
            p = stage.apply(p, state)
            cols = stage._inputs(p)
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
            p = apply_transforms(stages[:i], panel, state) if stage.needs_history else panel
            frame = stage.invert(p, frame, params)
        else:
            frame = stage.invert(frame, params)
    return frame.sort("_zk_row").drop("_zk_row").collect()


def smearing(
    states: dict[str, pl.DataFrame], stages: Sequence[Any], p: Panel, insample: pl.DataFrame
) -> None:
    """Estimate Duan's smearing factor from the fitted log residuals."""
    for stage in stages:
        if getattr(stage, "bias", None) == "smearing":
            states[stage.name] = _Log1p.smearing(p, insample)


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
