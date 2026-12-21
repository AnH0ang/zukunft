"""One training and prediction path for panels and rolling evaluations."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, overload

import polars as pl

from . import _engine as engine
from . import uncertainty as unc
from ._utils import Frame, Spec, batch_size, finish, qcols, qname, sink_batches, subset
from ._utils import quantiles as levels
from .evaluation import _with_static, backtest, weights, with_actual
from .features import has_scope
from .models.combined import Ensemble, Stack
from .models.tabular import Direct, Recursive
from .panel import Length, Panel, steps
from .splits import Split, expanding

if TYPE_CHECKING:
    from .tuning import Routed, Tuned

__all__ = ["Forecaster", "Fitted", "explain", "load"]


def _cv(cv: Any, h: int) -> Split:
    return expanding(h, cv) if isinstance(cv, int) else cv


def _h(h: Length, p: Panel) -> int:
    n = steps(h, p.freq)
    if n < 1:
        raise ValueError("h must span at least one step")
    return n


def _prepare(panel: Panel, stages: Sequence[Any]) -> tuple[Panel, pl.DataFrame]:
    from .preprocessing import preprocess

    cutoff = panel.cutoff
    if cutoff is None:
        cut = panel._cutoffs().collect()["cutoff"]
        if cut.n_unique() != 1 or cut.null_count():
            raise ValueError(
                "Series end apart or have no target. Specify cutoff='latest', 'series', or a timestamp"
            )
        cutoff = cut[0]
    p = preprocess(stages, panel.as_of(cutoff))
    report = p.validate()
    bad = report.filter(
        (pl.col("duplicates") + pl.col("off_grid") + pl.col("gaps") > 0)
        | pl.col("varying_static")
        | pl.col("null_time")
    )
    if len(bad):
        raise ValueError(
            f"fit requires a regular grid and constant static columns. Inspect validate() and use preprocessing.fill_gaps() for gaps.\n{bad}"
        )
    return p, report.select(*p.keys, "length")


def _order(models: Mapping[str, Any]) -> list[str]:
    ordered = []
    visiting = set()

    def visit(name: str) -> None:
        if name in ordered:
            return
        if name not in models:
            raise ValueError(f"unknown ensemble member {name!r}, include it in models")
        if name in visiting:
            raise ValueError(f"circular ensemble dependency for {name!r}")
        visiting.add(name)
        for member in getattr(models[name], "members", ()):
            visit(member)
        visiting.remove(name)
        ordered.append(name)

    for name in models:
        visit(name)
    return ordered


def _model_q(kind: str, q: tuple) -> tuple:
    return q if kind in ("native", "quantile_regression") else ()


@dataclass(frozen=True)
class Forecaster(Spec):
    """Describe the named models and stages for an immutable forecast procedure.

    Parameters
    ----------
    models
        Mapping from output names to model specifications.
    preprocessing
        History corrections shared by every model.
    uncertainty
        Method used to compute intervals or sample paths.
    adjustments
        Ordered modifications to output forecasts.
    fallback
        Substitute model for series that cannot use the requested model.
    min_history
        Minimum number of observed targets required to attempt the requested model.

    Returns
    -------
    Forecaster
        A specification that can be fitted repeatedly.

    Examples
    --------
    >>> from zukunft import models
    >>> fc = Forecaster({"last": models.Naive()})
    >>> list(fc.models)
    ['last']
    """

    models: Mapping[str, Any]
    preprocessing: Sequence[Any] = field(default=(), kw_only=True)
    uncertainty: unc.Uncertainty = field(default_factory=unc.native, kw_only=True)
    adjustments: Sequence[Any] = field(default=(), kw_only=True)
    fallback: Any = field(default=None, kw_only=True)
    min_history: Length | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        """Check model dependencies and normalize immutable stage sequences."""
        if not self.models or not all(isinstance(n, str) and n for n in self.models):
            raise ValueError("Forecaster needs at least one named model")
        models = {n: self.models[n] for n in _order(self.models)}
        object.__setattr__(self, "models", MappingProxyType(models))
        object.__setattr__(self, "preprocessing", tuple(self.preprocessing))
        object.__setattr__(self, "adjustments", tuple(self.adjustments))
        for name, m in models.items():
            stages = engine.transforms(m)
            if len({s.name for s in stages}) != len(stages):
                raise ValueError(
                    f"{name} needs distinct transform names. Set name= on repeated stages"
                )
            if any(getattr(s, "kind", "") in ("diff", "auto_diff") for s in stages):
                if self.uncertainty.kind not in ("conformal", "bootstrap", "_point") or getattr(
                    m, "steps", None
                ):
                    raise ValueError(
                        f"{name} diff requires conformal or bootstrap and contiguous forecast steps"
                    )
            if isinstance(m, engine.NAMED):
                continue
            if self.uncertainty.kind == "quantile_regression":
                from .models._estimators import quantile_params

                if not isinstance(m, Direct):
                    raise ValueError(f"{name} quantile_regression requires Direct")
                quantile_params(m.estimator, 0.5)
            if self.uncertainty.kind == "bootstrap" and not (
                engine.local(m) or isinstance(m, Recursive)
            ):
                raise ValueError(f"{name} bootstrap requires a statistical or Recursive model")
        if any(s.kind == "reconcile" for s in self.adjustments[:-1]):
            raise ValueError("reconcile must be the last adjustment")

    def __getstate__(self) -> dict:
        """Serialize the model mapping as an ordinary dictionary."""
        return {**vars(self), "models": dict(self.models)}

    def __setstate__(self, state: dict) -> None:
        """Restore immutable model bindings and validate dependencies."""
        for k, v in state.items():
            object.__setattr__(self, k, v)
        self.__post_init__()

    @property
    def is_local(self) -> bool:
        """Whether every trained model is local."""
        return all(engine.local(m) for m in self.models.values() if not isinstance(m, engine.NAMED))

    @property
    def _cross(self) -> bool:
        return any(s.kind == "reconcile" for s in self.adjustments) or any(
            has_scope(getattr(m, "features", ()), "across") for m in self.models.values()
        )

    def inputs(self, panel: Panel) -> pl.DataFrame:
        """Resolve input names and role bindings without training."""
        roles = {
            panel.target: "target",
            **{c: role for role in ("static", "known", "observed") for c in getattr(panel, role)},
        }
        rows = []
        for name, m in self.models.items():
            if isinstance(m, engine.NAMED):
                rows.extend((name, s, "model") for s in m.members)
            else:
                rows.extend((name, c, roles.get(c, "feature")) for c in engine.inputs(m, panel))
        report = pl.DataFrame(
            rows, schema={"model": pl.String, "column": pl.String, "role": pl.String}, orient="row"
        )
        if panel._hierarchy is not None:
            report = report.with_columns(bottom_only=pl.col("column").is_in(panel._omitted))
        return report

    def training_frame(self, panel: Panel, model: str, step: Length = 1) -> pl.LazyFrame:
        """Inspect the transformed history for one model and step."""
        from .preprocessing import preprocess

        m = self.models[model]
        p = preprocess(self.preprocessing, panel.as_of(None))
        if engine.transforms(m):
            from .transforms import plan_transforms

            p = plan_transforms(engine.transforms(m), p)
        if hasattr(m, "training_frame"):
            return m.training_frame(p, _h(step, p))
        return (
            p._with_cutoff()
            .filter(pl.col(p.time) <= pl.col("cutoff"))
            .select(*p.keys, p.time, *engine.inputs(m, p))
        )

    def _members(self, m: Ensemble | Stack) -> Forecaster:
        """Use only the transitive inputs of a learned combination."""
        keep = set(m.members)
        for n in reversed(list(self.models)):
            if n in keep:
                keep.update(getattr(self.models[n], "members", ()))
        return self.replace(
            models={n: v for n, v in self.models.items() if n in keep},
            adjustments=(),
            uncertainty=unc.Uncertainty("_point"),
        )

    def _bind(self, panel: Panel, q: tuple) -> None:
        self.inputs(panel)
        allowed = {*panel.keys, *panel.static, "step"}
        for stage in (self.uncertainty, *self.adjustments):
            if set(getattr(stage, "by", ())) - allowed:
                raise ValueError(f"{stage.kind} by= must use keys, static columns or step")
        for name, m in self.models.items():
            if isinstance(m, Ensemble) and set(m.by) - allowed:
                raise ValueError(f"{name} by= must use keys, static columns or step")
            cap = getattr(m, "capabilities", None)
            if self.uncertainty.kind == "native" and q and cap is not None and not cap.quantiles:
                raise ValueError(
                    f"{name} cannot provide native quantiles. Use conformal or quantile_regression"
                )
        for stage in self.adjustments:
            if stage.kind == "reconcile" and panel._hierarchy != stage.hier:
                raise ValueError("reconcile requires panel.aggregate with the same hierarchy")

    def fit(self, panel: Panel, h: Length, quantiles: Sequence[float] | None = None) -> Fitted:
        """Train all models once at the panel cutoff."""
        q = levels(quantiles)
        self._bind(panel, q)
        if not q and self.uncertainty.kind == "quantile_regression":
            raise ValueError("quantile_regression requires quantiles= at fit")
        for name, model in self.models.items():
            if getattr(
                getattr(model, "capabilities", None), "requires_quantiles", False
            ) and not _model_q(self.uncertainty.kind, q):
                raise ValueError(f"{name} requires quantiles= and native uncertainty at fit")
        n = _h(h, panel)
        p, profile = _prepare(panel, self.preprocessing)
        result = Fitted(self, panel, p, n, q)
        result._train(profile)
        return result

    @overload
    def forecast(
        self,
        panel: Panel,
        h: Length,
        quantiles: Sequence[float] | None = None,
        where: pl.Expr | None = None,
        sink: None = None,
    ) -> pl.DataFrame: ...
    @overload
    def forecast(
        self,
        panel: Panel,
        h: Length,
        quantiles: Sequence[float] | None = None,
        where: pl.Expr | None = None,
        sink: str | Path | None = None,
    ) -> Frame: ...
    def forecast(
        self,
        panel: Panel,
        h: Length,
        quantiles: Sequence[float] | None = None,
        where: pl.Expr | None = None,
        sink: str | Path | None = None,
    ) -> Frame:
        """Fit and predict, restricting independent series before training."""
        local_fit = (
            self.is_local
            and not self._cross
            and not self.preprocessing
            and not self.adjustments
            and self.uncertainty.kind == "native"
            and not any(
                engine.transforms(m) or isinstance(m, engine.NAMED) for m in self.models.values()
            )
            and panel.cutoff not in (None, "latest")
        )
        p = subset(panel, where) if local_fit else panel
        return self.fit(p, h, quantiles).predict(where=None if local_fit else where, sink=sink)


def _missing(panel: Panel, h: int, grid: pl.DataFrame | None = None) -> pl.DataFrame:
    idx = [*panel.keys, panel.time]
    if not panel.known:
        return (
            panel.frame.select(*idx, pl.lit(None, dtype=pl.String).alias("column"))
            .limit(0)
            .collect()
        )
    # Restrict the lookup to the actual forecast grid. A timestamp between
    # grid points can have the same integer step as a requested timestamp.
    source = panel._masked if panel._masked is not None else panel.frame
    if panel.cutoff not in (None, "series", "latest"):
        source = source.filter(pl.col(panel.time) > pl.lit(panel.cutoff).cast(panel._dtype))
    expected = panel._future(h) if grid is None else grid.lazy()
    future = expected.select(*idx, pl.col("step").alias("__step")).join(
        source.select(*idx, *panel.known), on=idx, how="left", nulls_equal=True
    )
    return (
        pl.concat(
            [
                future.filter(
                    pl.col(c).is_null()
                    & (pl.col("__step") <= panel.lead.get(c, h))
                    & (
                        (pl.col("level") == "/".join(panel._hierarchy.levels[-1]))
                        if c in panel._omitted
                        else pl.lit(True)
                    )
                ).select(*idx, pl.lit(c).alias("column"))
                for c in panel.known
            ]
        )
        .sort(*idx, "column")
        .collect()
    )


@dataclass
class Fitted:
    """Trained models, parameter frames, and the original forecast specification.

    Parameters
    ----------
    spec
        Forecasting procedure that produced the fit.
    panel
        Panel used for fitting.
    h
        Horizon in steps resolved during fitting.
    quantiles
        Probability levels requested at fit time.
    state
        Frames of fitted parameters, calibration scores and model weights by name.

    Returns
    -------
    Fitted
        Use Forecaster.fit to construct a fitted object.

    Examples
    --------
    >>> import zukunft as zk
    >>> d = zk.datasets.air_passengers()
    >>> fc = zk.Forecaster({"last": zk.models.Naive()})
    >>> f = fc.fit(d.train, 2)
    >>> f.predict().height
    2
    """

    spec: Forecaster
    panel: Panel
    _history: Panel
    h: int
    quantiles: tuple[float, ...]
    state: dict[str, pl.DataFrame] = field(default_factory=dict)
    _leaves: dict[str, list[engine.Leaf]] = field(default_factory=dict)
    _reports: list[pl.DataFrame] = field(default_factory=list)
    _meta: dict[str, Any] = field(default_factory=dict)

    def _train(self, profile: pl.DataFrame) -> None:
        fc = self.spec
        p = self._history
        q = _model_q(fc.uncertainty.kind, self.quantiles)
        for name, m in fc.models.items():
            if isinstance(m, engine.NAMED):
                eligible = (
                    profile
                    if fc.fallback is not None
                    else profile.filter(pl.col("length") >= steps(fc.min_history or 0, p.freq))
                )
                if len(eligible):
                    self._fit_combination(name, m)
                    self._report(eligible.select(p.keys), name, m)
                if len(eligible) != len(profile):
                    omitted = profile.join(
                        eligible.select(p.keys), on=p.keys, how="anti", nulls_equal=True
                    )
                    self._report(omitted.select(p.keys), name, m, "skipped", "min_history")
                continue
            self._leaves[name] = []
            threshold = steps(fc.min_history or 0, p.freq)
            short = profile.filter(pl.col("length") < threshold).select(p.keys)
            regular = profile.filter(pl.col("length") >= threshold).select(p.keys)
            if len(short):
                self._substitute(name, short, "min_history")
            if not len(regular):
                continue
            try:
                leaf = engine.Leaf.train(m, p, self.h, q, regular if len(short) else None)
            except Exception:
                if fc.fallback is None:
                    raise
                # A failed group must not replace the other successful series.
                for keys in regular.iter_slices(1):
                    try:
                        leaf = engine.Leaf.train(m, p, self.h, q, keys)
                    except Exception as e:
                        self._substitute(name, keys, str(e))
                    else:
                        self._record(name, leaf, keys)
            else:
                self._record(name, leaf, regular)
        for stage in fc.adjustments:
            if stage.kind == "multiplier":
                inner = fc.replace(adjustments=(), uncertainty=unc.Uncertainty("_point"))
                bt = backtest(inner, self.panel, _cv(stage.cv, self.h)).drop_nulls(
                    ["actual", "pred"]
                )
                bt = _with_static(bt, p, stage.by)
                self.state["multiplier"] = bt.group_by("model", *stage.by).agg(
                    (pl.col("actual").sum() / pl.col("pred").sum().replace(0, None))
                    .fill_null(1)
                    .alias("_factor")
                )
        if fc.uncertainty.kind == "conformal":
            from ._paths import calibrate

            self.state["conformal"] = calibrate(self)

    def _record(self, name: str, leaf: engine.Leaf, keys: pl.DataFrame) -> None:
        self._leaves[name].append(leaf)
        self._report(keys, name, leaf.model)
        for stage, state in leaf.states.items():
            zero = [c for c in state.columns if c.endswith("zero_variance")]
            if not zero:
                continue
            by = [k for k in keys.columns if k in state]
            affected = state.filter(pl.any_horizontal(pl.col(*zero)))
            if affected.height:
                report = self._reports[-1]
                flag = f"{stage} zero variance, used scale 1"
                if by:
                    report = report.join(
                        affected.select(*by, pl.lit(flag).alias("_reason")),
                        on=by,
                        how="left",
                        nulls_equal=True,
                    )
                    report = report.with_columns(
                        pl.coalesce("reason", "_reason").alias("reason")
                    ).drop("_reason")
                else:
                    report = report.with_columns(reason=pl.lit(flag))
                self._reports[-1] = report
        frames = {f"{name}.{k}": v for k, v in leaf.states.items()}
        if isinstance(leaf.data, pl.DataFrame):
            frames[name] = leaf.data
        for key, val in frames.items():
            self.state[key] = (
                pl.concat([self.state[key], val], how="diagonal_relaxed")
                if key in self.state
                else val
            )

    def _report(
        self,
        keys: pl.DataFrame,
        name: str,
        m: Any,
        status: str = "fitted",
        reason: str | None = None,
    ) -> None:
        self._reports.append(
            keys.with_columns(
                model=pl.lit(name, dtype=pl.Categorical),
                status=pl.lit(status),
                reason=pl.lit(reason, dtype=pl.String),
                used=pl.lit(type(m).__name__),
                checkpoint=pl.lit(
                    str(m.checkpoint) if getattr(m, "checkpoint", None) else None, dtype=pl.String
                ),
                revision=pl.lit(getattr(m, "revision", None), dtype=pl.String),
            )
        )

    def _substitute(self, name: str, keys: pl.DataFrame, reason: str) -> None:
        m = self.spec.fallback
        if m is None:
            self._report(keys, name, self.spec.models[name], "skipped", reason)
            return
        self._leaves[name].append(
            engine.Leaf.train(
                m, self._history, self.h, _model_q(self.spec.uncertainty.kind, self.quantiles), keys
            )
        )
        self._report(keys, name, m, "fallback", reason)

    def _fit_combination(self, name: str, m: Any) -> None:
        if isinstance(m, Ensemble) and m.method not in ("inverse_error", "best"):
            return
        fc = self.spec._members(m)
        bt = backtest(fc, self.panel, _cv(m.cv, self.h)).filter(pl.col("model").is_in(m.members))
        if isinstance(m, Stack):
            x = engine.matrix(bt, m.members, "pred")
            data = with_actual(x, self.panel).drop_nulls("actual")
            est = copy.deepcopy(m.meta)
            est.fit(data.select(m.members).to_numpy(), data["actual"].to_numpy())
            self._meta[name] = est
        else:
            self.state[name] = weights(bt, m.metric, m.by, self.panel, m.method)

    def report(self) -> pl.DataFrame:
        """Return one status and any substitution reason per series and model."""
        report = pl.concat(self._reports)
        extras = []
        for name, leaves in self._leaves.items():
            for leaf in leaves:
                unseen = getattr(leaf.data, "unseen", None)
                if isinstance(unseen, pl.DataFrame):
                    extras.append(unseen.with_columns(model=pl.lit(name, dtype=pl.Categorical)))
        if extras:
            report = report.join(
                pl.concat(extras), on=[*self.panel.keys, "model"], how="left", nulls_equal=True
            )
        return report.sort(*self.panel.keys, "model")

    def missing(self, h: Length | None = None) -> pl.DataFrame:
        """List missing future covariates within their declared lead times."""
        return _missing(self._history, self.h if h is None else _h(h, self.panel))

    def _run(
        self,
        p: Panel,
        n: int,
        q: tuple,
        update: bool = False,
        components: bool = False,
        where: pl.Expr | None = None,
    ) -> pl.DataFrame:
        if n > self.h:
            for name, model in self.spec.models.items():
                if getattr(getattr(model, "capabilities", None), "requires_h", False):
                    raise ValueError(
                        f"{name} requested horizon exceeds fitted horizon, increase h during fit"
                    )
        ids = [*p.keys, p.time]
        # For a common integer cutoff only the keys and frequency are needed.
        if p is self._history and isinstance(p.cutoff, int) and self._reports:
            known_keys = (
                pl.concat([r.select(p.keys) for r in self._reports]).unique().sort(p.keys)
                if len(self._reports) > 1
                else self._reports[0].select(p.keys)
            )
            step = pl.Series("step", range(1, n + 1), dtype=pl.UInt32)
            grid = pl.DataFrame([step]).with_columns(
                pl.lit(p.cutoff, dtype=p._dtype).alias("cutoff"),
                (pl.col("step").cast(pl.Int64) * int(p.freq[:-1]) + p.cutoff)
                .cast(p._dtype)
                .alias(p.time),
            )
            future = known_keys.join(grid, how="cross")
        else:
            future = p._future(n).collect()
        if p.known and len(bad := _missing(p, n, future)):
            raise ValueError(
                f"predict needs future known values. Fill the rows in fitted.missing().\n{bad.head()}"
            )
        predictions = {}
        values = (
            ["trend", "seasonal", "covariates"] if components else ["pred", *[qname(v) for v in q]]
        )
        for name, m in self.spec.models.items():
            if future.is_empty():
                break
            if isinstance(m, engine.NAMED):
                if not components and all(k in predictions for k in m.members):
                    frame = pl.concat([predictions[k] for k in m.members])
                    predictions[name] = self._combine(name, m, frame, p)
                continue
            leaves = self._leaves[name]
            if not leaves:
                continue
            frames = [
                leaf.predict(p, n, q, update, components, where=where, future=future)
                for leaf in leaves
                if leaf.keys is None
                or where is None
                or not leaf.keys.join(
                    future.select(p.keys), on=p.keys, how="semi", nulls_equal=True
                ).is_empty()
            ]
            if not frames:
                continue
            raw = pl.concat(frames, how="vertical_relaxed")
            if len(raw) == len(future) and future.select(ids).equals(raw.select(ids)):
                out = raw.hstack(future.select("cutoff", "step"))
            else:
                out = future.join(raw, on=ids, nulls_equal=True, validate="1:1")
            out = out.with_columns(model=pl.lit(name, dtype=pl.Categorical))
            if any(c not in out for c in values):
                raise ValueError(f"{name} did not return the requested columns {values}")
            predictions[name] = out.select(
                *ids,
                "model",
                "cutoff",
                pl.col("step").cast(pl.UInt32),
                pl.col(*values).cast(pl.Float64),
            )
        if not predictions:
            return future.head(0).select(
                *ids,
                pl.lit(None, dtype=pl.Categorical).alias("model"),
                "cutoff",
                "step",
                *[pl.lit(None, dtype=pl.Float64).alias(c) for c in values],
            )
        return pl.concat(list(predictions.values()))

    def _combine(self, name: str, model: Any, frame: pl.DataFrame, panel: Panel) -> pl.DataFrame:
        grouped = _with_static(frame, panel, getattr(model, "by", ()))
        state = self._meta.get(name, self.state.get(name))
        return engine.aggregate(model, grouped, state, name).select(frame.columns)

    def _adjust(self, frame: pl.DataFrame, panel: Panel) -> pl.DataFrame:
        for a in self.spec.adjustments:
            if a.kind == "reconcile":
                frame = a.apply(frame, fitted=self)
            else:
                grouped = _with_static(frame, panel, a.by)
                frame = a.apply(grouped, self.state.get(a.kind)).select(frame.columns)
        return frame

    @overload
    def _limit(
        self, pred: pl.DataFrame, p: Panel, where: pl.Expr | None, sink: None
    ) -> pl.DataFrame: ...
    @overload
    def _limit(
        self, pred: pl.DataFrame, p: Panel, where: pl.Expr | None, sink: str | Path | None
    ) -> Frame: ...
    def _limit(
        self, pred: pl.DataFrame, p: Panel, where: pl.Expr | None, sink: str | Path | None
    ) -> Frame:
        if where is not None:
            selected = subset(p, where).frame.select(p.keys).unique().collect()
            pred = pred.join(selected, on=p.keys, how="semi", nulls_equal=True)
        if "level" in pred:
            pred = pred.select(pl.exclude("level"), pl.col("level").cast(pl.Categorical))
        return finish(pred, p, sink)

    @overload
    def predict(
        self,
        h: Length | None = None,
        quantiles: Sequence[float] | None = None,
        data: Panel | None = None,
        where: pl.Expr | None = None,
        sink: None = None,
    ) -> pl.DataFrame: ...
    @overload
    def predict(
        self,
        h: Length | None = None,
        quantiles: Sequence[float] | None = None,
        data: Panel | None = None,
        where: pl.Expr | None = None,
        sink: str | Path | None = None,
    ) -> Frame: ...
    def predict(
        self,
        h: Length | None = None,
        quantiles: Sequence[float] | None = None,
        data: Panel | None = None,
        where: pl.Expr | None = None,
        sink: str | Path | None = None,
    ) -> Frame:
        """Forecast from the trained parameters, optionally updating the history."""
        n = self.h if h is None else _h(h, self.panel)
        q = self.quantiles if quantiles is None else levels(quantiles)
        method = self.spec.uncertainty
        p = self._history if data is None else _prepare(data, self.spec.preprocessing)[0]
        if p.roles != self.panel.roles or p.freq != self.panel.freq:
            raise ValueError("predict data must have the fitted panel roles and frequency")
        if method.kind == "conformal" and n > self.h:
            raise ValueError("conformal calibration needs a larger fit horizon")
        if method.kind == "quantile_regression" and not set(q) <= set(self.quantiles):
            raise ValueError("fit the requested quantiles first")
        reconcile = any(s.kind == "reconcile" for s in self.spec.adjustments)
        model_q = () if reconcile else _model_q(method.kind, q)
        self.spec._bind(p, model_q)
        independent = not self.spec._cross and not any(
            getattr(m, "multivariate", False) for m in self.spec.models.values()
        )
        pushdown = where is not None and independent
        if pushdown:
            p = subset(p, where)
        if sink is not None and independent and not (q and method.kind == "bootstrap"):
            size = batch_size()
            keys = p.frame.select(p.keys).unique().sort(p.keys).collect()
            if keys.height > size:
                return sink_batches(
                    (
                        self.predict(
                            n, q, data, where=pl.struct(*p.keys).is_in(batch.to_struct().implode())
                        )
                        for batch in keys.iter_slices(size)
                    ),
                    p,
                    sink,
                )
        pred = self._run(p, n, model_q, data is not None, where=where if pushdown else None)
        if q and (method.kind == "bootstrap" or reconcile):
            from ._paths import path_quantiles

            paths = self.sample(method.n, h=n, data=data)
            pred = path_quantiles(self._adjust(pred, p), paths, q)
        else:
            pred = self._adjust(pred, p)
            if q and method.kind == "conformal":
                from ._paths import calibrated

                pred = calibrated(self, p, pred, q)
        cols = qcols(pred)
        if len(cols) > 1:
            sorted_values = pl.concat_list(cols).list.sort()
            pred = pred.with_columns(sorted_values.list.get(i).alias(c) for i, c in enumerate(cols))
        return self._limit(pred, p, where, sink)

    @overload
    def sample(
        self,
        n: int,
        h: Length | None = None,
        seed: int | None = None,
        dependence: str = "joint",
        errors: str = "bootstrap",
        where: pl.Expr | None = None,
        sink: None = None,
        *,
        data: Panel | None = None,
    ) -> pl.DataFrame: ...
    @overload
    def sample(
        self,
        n: int,
        h: Length | None = None,
        seed: int | None = None,
        dependence: str = "joint",
        errors: str = "bootstrap",
        where: pl.Expr | None = None,
        sink: str | Path | None = None,
        *,
        data: Panel | None = None,
    ) -> Frame: ...
    def sample(
        self,
        n: int,
        h: Length | None = None,
        seed: int | None = None,
        dependence: str = "joint",
        errors: str = "bootstrap",
        where: pl.Expr | None = None,
        sink: str | Path | None = None,
        *,
        data: Panel | None = None,
    ) -> Frame:
        """Simulate reproducible joint or independent forecast paths."""
        from ._paths import sample

        panel = self._history if data is None else _prepare(data, self.spec.preprocessing)[0]
        batches = sample(
            self,
            panel,
            n,
            self.h if h is None else _h(h, panel),
            seed,
            dependence,
            errors,
            data is not None,
        )
        if sink is not None:
            return sink_batches(
                (self._limit(batch, panel, where, None) for batch in batches), panel, sink
            )
        return self._limit(pl.concat(list(batches)), panel, where, None)

    def insample(self) -> pl.DataFrame:
        """Collect one-step predictions with raw observations."""
        p = self._history
        rows = []
        for name, leaves in self._leaves.items():
            for leaf in leaves:
                values = leaf.insample(p)
                rows.append(
                    values.with_columns(
                        model=pl.lit(name, dtype=pl.Categorical),
                        cutoff=pl.col(p.time),
                        step=pl.lit(1, dtype=pl.UInt32),
                    )
                )
        result = pl.concat(rows, how="vertical_relaxed")
        from .panel import offset

        result = result.with_columns(offset(pl.col(p.time), -1, p.freq).alias("cutoff"))
        return with_actual(
            result.select(*p.keys, p.time, "model", "cutoff", "step", "pred").sort(
                *p.keys, "model", p.time
            ),
            self.panel,
        )

    def residuals(self) -> pl.DataFrame:
        """Subtract fitted values from observations."""
        return self.insample().with_columns((pl.col("actual") - pl.col("pred")).alias("residual"))

    def importance(self) -> pl.DataFrame:
        """Collect available estimator importances by step."""
        frames = [
            leaf.data.importance().with_columns(model=pl.lit(name))
            for name, leaves in self._leaves.items()
            for leaf in leaves
            if hasattr(leaf.data, "importance")
        ]
        if not frames:
            raise ValueError("importance requires a fitted estimator with feature importances")
        return pl.concat(frames)

    def components(self) -> pl.DataFrame:
        """Decompose predictions into trend, seasonality and regressor contributions."""
        return finish(self._run(self._history, self.h, (), components=True), self.panel)

    def save(self, path: str | Path) -> None:
        """Write a version-stamped spec, Parquet states and model payloads."""
        from ._persistence import save

        save(self, Path(path))


def load(path: str | Path) -> Fitted:
    """Load a trusted fitted directory after checking package versions.

    Parameters
    ----------
    path
        Directory written by Fitted.save. Only load trusted files.

    Returns
    -------
    Fitted
        Restored models with their trained state.

    Examples
    --------
    >>> import zukunft as zk
    >>> d = zk.datasets.air_passengers()
    >>> fc = zk.Forecaster({"last": zk.models.Naive()})
    >>> f = fc.fit(d.train, 2)
    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as path:
    ...     f.save(path)
    ...     assert zk.load(path).predict().equals(f.predict())
    """
    from ._persistence import restore

    return restore(Path(path))


def explain(
    fc: Forecaster | Tuned | Routed, panel: Panel, h: Length | None = None, cv: Split | None = None
) -> pl.DataFrame:
    """Validate schema bindings and list model fits without training.

    Parameters
    ----------
    fc
        Forecast procedure to inspect.
    panel
        Panel whose schema will be used to bind model inputs.
    h
        Optional forecast horizon for the plan.
    cv
        Optional evaluation schedule for counting outer fits.

    Returns
    -------
    DataFrame
        Rows identifying models, outer folds and inner fits. For a search, a
        seeded trial represents the model structure before scores are known.
        Routes are listed even when no series will match their predicates.

    Examples
    --------
    >>> import zukunft as zk
    >>> d = zk.datasets.air_passengers()
    >>> fc = zk.Forecaster({"last": zk.models.Naive()})
    >>> zk.explain(fc, d.train, h=2)['model'].to_list()
    ['last']
    """
    from .transforms import plan_transforms
    from .tuning import Routed, Tuned

    n = _h(h if h is not None else (cv.h if cv else 1), panel)

    def plan(spec: Forecaster | Tuned | Routed, horizon: int) -> list[tuple[str, int | None, str]]:
        fits: list[tuple[str, int | None, str]] = []

        def inner(child: Forecaster, schedule: Split, source: str) -> None:
            inner_h = _h(schedule.h, panel) + steps(schedule.gap, panel.freq)
            subplan = plan(child, inner_h)
            for i in range(schedule.folds):
                for name, fold, stage in subplan:
                    if fold is None:
                        fits.append((name, i, source))
                    else:
                        fits.append((name, fold, f"{source}[{i}].{stage}"))

        if isinstance(spec, Routed):
            for _, route in spec.rules:
                fits.extend(plan(route, horizon))
            return fits + plan(spec.default, horizon)
        if isinstance(spec, Tuned):
            import optuna

            trial = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=spec.seed)).ask()
            template = spec.build(trial)
            inner(template, _cv(spec.cv, horizon), "tune")
            return fits * spec.n_trials + plan(template, horizon)

        spec._bind(panel, ())
        for name, model in spec.models.items():
            if stages := engine.transforms(model):
                plan_transforms(stages, panel.as_of(None)).frame.collect_schema()
            if isinstance(model, Direct):
                model._plan(panel, horizon)
            if hasattr(model, "bind"):
                model.bind(panel.freq)
            fits.append((name, None, "fit"))
            if (
                isinstance(model, Stack)
                or isinstance(model, Ensemble)
                and model.method in ("best", "inverse_error")
            ):
                inner(spec._members(model), _cv(model.cv, horizon), name)
        point = unc.Uncertainty("_point")
        for stage in spec.adjustments:
            if stage.kind == "multiplier":
                inner(
                    spec.replace(adjustments=(), uncertainty=point),
                    _cv(stage.cv, horizon),
                    stage.kind,
                )
        if spec.uncertainty.kind == "conformal":
            inner(spec.replace(uncertainty=point), _cv(spec.uncertainty.cv, horizon), "conformal")
        return fits

    fits = plan(fc, n + (steps(cv.gap, panel.freq) if cv else 0))
    rows = [
        (name, f if cv else None, i, stage)
        for f in range(cv.folds if cv else 1)
        for name, i, stage in fits
    ]
    return pl.DataFrame(
        rows,
        schema={"model": pl.String, "fold": pl.UInt32, "inner_fold": pl.UInt32, "stage": pl.String},
        orient="row",
    )
