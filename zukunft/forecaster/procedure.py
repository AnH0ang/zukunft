"""Validate, plan and fit a panel forecasting procedure."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Self, TypedDict, Unpack, overload

import polars as pl
from attrs import evolve, field, frozen

from .. import uncertainty as unc
from ..base.batches import inputs as model_inputs
from ..base.frames import Frame, subset
from ..base.frames import quantiles as levels
from ..evaluation import backtest
from ..features import has_across
from ..models.combined import BaseNamedModel
from ..models.tabular import Tabular
from ..panel import Length, Panel, steps
from ..preprocessing import Stage, preprocess
from ..splits import Split, cv_split
from ..transforms import plan_transforms
from .engine import FittedModel, transforms
from .fitted import Fitted
from .local import local
from .origin import horizon, prepare
from .planning import Calibrated, FitPlan, inner_fits
from .reports import fit_report

if TYPE_CHECKING:
    from ..adjustments import Adjustment
    from ..hierarchy import Reconciliation
    from .engine import Model, Trainable


class Settings(TypedDict, total=False):
    """Forecaster settings that can be changed together with replace()."""

    models: Mapping[str, Model]
    preprocessing: Iterable[Stage]
    uncertainty: unc.Uncertainty
    adjustments: Iterable[Adjustment | Reconciliation]
    fallback: Trainable | None
    min_history: Length | None


def order_models(models: Mapping[str, Model]) -> Mapping[str, Model]:
    """Keep declaration order except where a member must precede its ensemble."""
    if not models or not all(isinstance(n, str) and n for n in models):
        raise ValueError("Forecaster needs at least one named model")
    ordered = {}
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
        ordered[name] = models[name]

    for name in models:
        visit(name)
    return MappingProxyType(ordered)


@frozen(kw_only=True, slots=False)
class Forecaster:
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

    models: Mapping[str, Model] = field(converter=order_models, kw_only=False)
    preprocessing: tuple[Stage, ...] = field(default=(), converter=tuple)
    uncertainty: unc.Uncertainty = field(factory=unc.native)
    adjustments: tuple[Adjustment | Reconciliation, ...] = field(default=(), converter=tuple)
    fallback: Trainable | None = None
    min_history: Length | None = None

    def replace(self, **changes: Unpack[Settings]) -> Self:
        """Return a copy with the named settings changed."""
        return evolve(self, **changes)

    def __attrs_post_init__(self) -> None:
        """Check that the models and stages can run together."""
        for name, m in self.models.items():
            stages = transforms(m)
            if len({s.name for s in stages}) != len(stages):
                raise ValueError(
                    f"{name} needs distinct transform names. Set name= on repeated stages"
                )
            if any(getattr(s, "differenced", False) for s in stages):
                if self.uncertainty._model_intervals or getattr(m, "steps", None):
                    raise ValueError(
                        f"{name} diff requires conformal or bootstrap and contiguous forecast steps"
                    )
            if not isinstance(m, BaseNamedModel):
                self.uncertainty.check_model(name, m)
        if any(s.reconciles for s in self.adjustments[:-1]):
            raise ValueError("reconcile must be the last adjustment")

    def __getstate__(self) -> dict[str, object]:
        """Serialize the model mapping as an ordinary dictionary."""
        return {**vars(self), "models": dict(self.models)}

    def __setstate__(self, state: Settings) -> None:
        """Restore immutable model bindings and validate dependencies."""
        self.__init__(**state)

    @property
    def is_local(self) -> bool:
        """Whether every trained model is local."""
        return all(local(m) for m in self.models.values() if not isinstance(m, BaseNamedModel))

    @property
    def reconciles(self) -> bool:
        """Whether the last adjustment reconciles the hierarchy."""
        return any(s.reconciles for s in self.adjustments)

    @property
    def uses_multiple_series(self) -> bool:
        """Whether a prediction depends on other series in the panel."""
        return self.reconciles or any(
            has_across(getattr(m, "features", ())) for m in self.models.values()
        )

    def inputs(self, panel: Panel) -> pl.DataFrame:
        """Resolve input names and role bindings without training."""
        roles = {
            panel.target: "target",
            **{c: role for role in ("static", "known", "observed") for c in getattr(panel, role)},
        }
        rows = []
        for name, m in self.models.items():
            if isinstance(m, BaseNamedModel):
                rows.extend((name, s, "model") for s in m.members)
            else:
                rows.extend((name, c, roles.get(c, "feature")) for c in model_inputs(m, panel))
        report = pl.DataFrame(
            rows, schema={"model": pl.String, "column": pl.String, "role": pl.String}, orient="row"
        )
        if panel._hierarchy is not None:
            report = report.with_columns(bottom_only=pl.col("column").is_in(panel._omitted))
        return report

    def training_frame(self, panel: Panel, model: str, step: Length = 1) -> pl.LazyFrame:
        """Inspect the transformed history for one model and step."""
        m = self.models[model]
        if isinstance(m, BaseNamedModel):
            raise ValueError(f"{model} combines member forecasts and has no training frame")
        p = preprocess(self.preprocessing, panel.as_of(None))
        p = plan_transforms(transforms(m), p)
        if hasattr(m, "training_frame"):
            return m.training_frame(p, horizon(step, p))
        return (
            p.with_cutoff()
            .filter(pl.col(p.time) <= pl.col("cutoff"))
            .select(*p.keys, p.time, *model_inputs(m, p))
        )

    def dependencies(self, names: Sequence[str]) -> dict[str, Model]:
        """Select outputs and their transitive members in training order."""
        keep = set(names)
        for name, model in reversed(tuple(self.models.items())):
            if name in keep and isinstance(model, BaseNamedModel):
                keep.update(model.members)
        return {name: model for name, model in self.models.items() if name in keep}

    def plan_fits(self, panel: Panel, horizon: int) -> FitPlan:
        """Validate the forecast plan and list all required model fits."""
        self._bind(panel, ())
        fits: FitPlan = []
        for name, model in self.models.items():
            if stages := transforms(model):
                plan_transforms(stages, panel.as_of(None)).frame.collect_schema()
            if isinstance(model, Tabular):
                model.plan(panel, horizon)
            if hasattr(model, "bind"):
                model.bind(panel.freq)
            fits.append((name, None, "fit"))
            if isinstance(model, BaseNamedModel) and model.learned:
                inner, schedule = model.calibration(self, horizon)
                fits.extend(inner_fits(inner, panel, schedule, name))
        for stage, child, schedule in self.calibrations(horizon):
            fits.extend(inner_fits(child, panel, schedule, stage.kind))
        return fits

    def calibrations(self, horizon: int) -> Iterator[tuple[Calibrated, Forecaster, Split]]:
        """Plan inner backtests once for both explain and fit."""
        for stage in (*self.adjustments, self.uncertainty):
            if isinstance(stage, Calibrated):
                yield stage, stage.calibration(self), cv_split(stage.cv, horizon)

    def _bind(self, panel: Panel, q: tuple[float, ...]) -> None:
        self.inputs(panel)
        allowed = {*panel.keys, *panel.static, "step"}
        for stage in (self.uncertainty, *self.adjustments):
            if set(getattr(stage, "by", ())) - allowed:
                raise ValueError(f"{stage.kind} by= must use keys, static columns or step")
        for name, m in self.models.items():
            if isinstance(m, BaseNamedModel) and set(getattr(m, "by", ())) - allowed:
                raise ValueError(f"{name} by= must use keys, static columns or step")
            cap = getattr(m, "capabilities", None)
            if self.uncertainty._native and q and cap is not None and not cap.quantiles:
                raise ValueError(
                    f"{name} cannot provide native quantiles. Use conformal or quantile_regression"
                )
        for stage in self.adjustments:
            if stage.reconciles is True and panel._hierarchy != stage.hier:
                raise ValueError("reconcile requires panel.aggregate with the same hierarchy")

    def fit(self, panel: Panel, h: Length, quantiles: Sequence[float] | None = None) -> Fitted:
        """Train all models once at the panel cutoff."""
        q = levels(quantiles)
        self._bind(panel, q)
        self.uncertainty.check_fit(q)
        model_q = self.uncertainty.model_quantiles(q)
        for name, model in self.models.items():
            capabilities = getattr(model, "capabilities", None)
            if getattr(capabilities, "requires_quantiles", False) and not model_q:
                raise ValueError(f"{name} requires quantiles= and native uncertainty at fit")
        n = horizon(h, panel)
        history, profile = prepare(panel, self.preprocessing)
        result = Fitted(self, panel, history, n, q)
        threshold = steps(self.min_history or 0, history.freq)
        short = profile.filter(pl.col("length") < threshold).select(history.keys)
        regular = profile.filter(pl.col("length") >= threshold).select(history.keys)

        for name, model in self.models.items():
            if isinstance(model, BaseNamedModel):
                eligible = profile.select(history.keys) if self.fallback is not None else regular
                if self.fallback is None and len(short):
                    result._reports.append(fit_report(short, name, model, "skipped", "min_history"))
                if eligible.is_empty():
                    continue
                result._reports.append(fit_report(eligible, name, model))
                if model.learned:
                    inner, schedule = model.calibration(self, n)
                    bt = backtest(inner, panel, schedule)
                    state = model.fit_members(
                        bt.filter(pl.col("model").is_in(model.members)), panel
                    )
                    if isinstance(state, pl.DataFrame):
                        result.state[name] = state
                    else:
                        result._meta[name] = state
                continue

            result._fits[name] = []
            if len(short):
                result._substitute(name, short, "min_history")
            if regular.is_empty():
                continue
            try:
                fit = FittedModel.train(model, history, n, model_q, regular if len(short) else None)
            except Exception:
                if self.fallback is None:
                    raise
                # Isolate failures so a bad series cannot replace its neighbors.
                for keys in regular.iter_slices(1):
                    try:
                        fit = FittedModel.train(model, history, n, model_q, keys)
                    except Exception as error:
                        result._substitute(name, keys, str(error))
                    else:
                        result._record(name, fit, keys)
            else:
                result._record(name, fit, regular)

        for stage, inner, schedule in self.calibrations(n):
            bt = backtest(inner, panel, schedule).drop_nulls(["actual", "pred"])
            result.state[stage.kind] = stage.fit(bt, history)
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
            and not self.uses_multiple_series
            and not self.preprocessing
            and not self.adjustments
            and self.uncertainty._native
            and not any(
                transforms(m) or isinstance(m, BaseNamedModel) for m in self.models.values()
            )
            and panel.cutoff not in (None, "latest")
        )
        p = subset(panel, where) if local_fit else panel
        return self.fit(p, h, quantiles).predict(where=None if local_fit else where, sink=sink)
