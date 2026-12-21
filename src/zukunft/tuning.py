"""Optuna objectives and profile-based model selection."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, Self

import numpy as np
import polars as pl

from .base.batches import restrict
from .base.frames import Frame, finish
from .evaluation import evaluate, iter_folds
from .forecaster import Fitted, Forecaster
from .forecaster.planning import FitPlan, inner_fits
from .metrics import Metric
from .panel import Length, Panel, steps
from .splits import cv_split

__all__ = ["objective", "tune", "Tuned", "Routed", "Result"]


@dataclass(frozen=True)
class Objective:
    build: Callable
    panel: Panel
    cv: Any
    metrics: tuple[Metric, ...]
    quantiles: Sequence[float] | None

    @property
    def direction(self) -> str:
        """Direction of a scalar objective."""
        return self.metrics[0].direction

    @property
    def directions(self) -> list[Literal["minimize", "maximize"]]:
        """Optimization directions in metric order."""
        return [m.direction for m in self.metrics]

    def __call__(self, trial: Any) -> float | tuple[float, ...]:
        import optuna

        fc = self.build(trial)
        scores = []
        for i, fold in enumerate(iter_folds(fc, self.panel, self.cv, quantiles=self.quantiles)):
            result = evaluate(fold, self.metrics, by=None, panel=self.panel)
            scores.append(result.row(0))
            trial.set_user_attr("folds", scores.copy())
            if len(self.metrics) == 1:
                trial.report(float(np.mean(scores)), i)
                if trial.should_prune():
                    raise optuna.TrialPruned()
        means = np.mean(scores, axis=0).tolist()
        return means[0] if len(means) == 1 else tuple(means)


def objective(
    build: Callable,
    panel: Panel,
    cv: Any,
    metric: Metric | Sequence[Metric],
    *,
    quantiles: Sequence[float] | None = None,
) -> Objective:
    """Create an ordinary Optuna callable with one pruning step per fold.

    Parameters
    ----------
    build
        Callable from trial to forecaster.
    panel
        Panel used for all trial evaluations.
    cv
        Evaluation schedule for scoring each trial.
    metric
        One metric or a sequence of objectives, in score order.
    quantiles
        Levels needed by the requested metrics.

    Returns
    -------
    Objective
        Callable with direction metadata.

    Examples
    --------
    >>> import zukunft as zk
    >>> d = zk.datasets.air_passengers()
    >>> def build(trial):
    ...     return zk.Forecaster({"mean": zk.models.WindowAverage(window=trial.suggest_int("w", 2, 4))})
    >>> zk.objective(build, d.panel, zk.splits.holdout(2), zk.metrics.mae()).direction
    'minimize'
    """
    metrics = (metric,) if isinstance(metric, Metric) else tuple(metric)
    if not metrics or any(not isinstance(m, Metric) for m in metrics):
        raise TypeError("objective requires one or more Metric values")
    return Objective(build, panel, cv, metrics, quantiles)


@dataclass(frozen=True)
class Result:
    """An Optuna study and reproducible model-building function."""

    study: Any
    build: Callable

    @property
    def trials(self) -> pl.DataFrame:
        """Show parameters, per-fold scores and trial duration."""
        return pl.DataFrame(
            [
                dict(
                    trial=t.number,
                    parameters=t.params,
                    folds=t.user_attrs.get("folds"),
                    scores=t.values,
                    state=t.state.name,
                    seconds=t.duration.total_seconds() if t.duration else None,
                )
                for t in self.study.trials
            ],
            infer_schema_length=None,
            strict=False,
        )

    @property
    def best(self) -> Forecaster:
        """Rebuild the best model on a fixed trial."""
        from optuna.trial import FixedTrial

        return self.build(FixedTrial(self.study.best_params))

    @property
    def pareto(self) -> list[Forecaster]:
        """Rebuild each model on the Pareto front."""
        from optuna.trial import FixedTrial

        return [self.build(FixedTrial(t.params)) for t in self.study.best_trials]


def tune(
    build: Callable,
    panel: Panel,
    cv: Any,
    metric: Metric | Sequence[Metric],
    n_trials: int = 30,
    *,
    study: Any = None,
    log: Callable | None = None,
    quantiles: Sequence[float] | None = None,
    seed: int = 0,
    **options: Any,
) -> Result:
    """Optimize model specifications and return a study with a Polars view.

    Parameters
    ----------
    build
        Create a forecaster for one Optuna trial.
    panel
        Panel used for all trial evaluations.
    cv
        Evaluation schedule for scoring each trial.
    metric
        One metric or a sequence of objectives, in score order.
    n_trials
        Maximum number of trials to run.
    study
        Existing Optuna study to continue.
    seed
        Seed for the default TPE sampler.
    log
        Additional Optuna callback accepting a study and a completed trial.
    quantiles
        Levels needed by the requested metrics.
    options
        Options forwarded to Optuna study creation or optimization.

    Returns
    -------
    Result
        Study, trials and rebuilt forecasters.

    Examples
    --------
    >>> import zukunft as zk
    >>> d = zk.datasets.air_passengers()
    >>> def build(trial):
    ...     return zk.Forecaster({"mean": zk.models.WindowAverage(window=trial.suggest_int("w", 2, 4))})
    >>> result = zk.tune(build, d.panel, zk.splits.holdout(2), zk.metrics.mae(), n_trials=2)
    >>> result.trials.height
    2
    """
    import optuna

    obj = objective(build, panel, cv, metric, quantiles=quantiles)
    if study is None:
        creation = {
            k: options.pop(k)
            for k in ("storage", "sampler", "pruner", "study_name", "load_if_exists")
            if k in options
        }
        creation.setdefault("sampler", optuna.samplers.TPESampler(seed=seed))
        study = optuna.create_study(directions=obj.directions, **creation)
    if log is not None:
        options["callbacks"] = [*(options.get("callbacks") or ()), log]
    study.optimize(obj, n_trials=n_trials, **options)
    return Result(study, build)


class BaseProcedure(ABC):
    @abstractmethod
    def fit(self, panel: Panel, h: Length, quantiles: Sequence[float] | None = None) -> Any: ...
    def forecast(
        self, panel: Panel, h: Length, quantiles: Sequence[float] | None = None, **kwargs: Any
    ) -> Frame:
        """Fit and predict at the requested horizon."""
        return self.fit(panel, h, quantiles).predict(**kwargs)


@dataclass(frozen=True)
class Tuned(BaseProcedure):
    """Run a fresh study entirely inside each training cutoff.

    Parameters
    ----------
    build
        Trial-dependent forecaster constructor.
    cv
        Inner validation schedule or number of expanding folds.
    metric
        Metric used to choose the winning trial.
    n_trials
        Maximum number of trials per fit.
    seed
        Seed for the TPE sampler.

    Returns
    -------
    Tuned
        A procedure that performs a search during fit.

    Examples
    --------
    >>> import zukunft as zk
    >>> def build(trial):
    ...     return zk.Forecaster({"mean": zk.models.WindowAverage(window=trial.suggest_int("w", 2, 4))})
    >>> zk.Tuned(build, cv=2, metric=zk.metrics.mae()).n_trials
    30
    """

    build: Callable
    cv: Any
    metric: Metric
    n_trials: int = 30
    seed: int = 0

    def replace(self, **changes: Any) -> Self:
        """Return a copy with the named settings changed."""
        return replace(self, **changes)

    def plan_fits(self, panel: Panel, horizon: int) -> FitPlan:
        """List the model fits required by this procedure and its child forecasts."""
        import optuna

        trial = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=self.seed)).ask()
        template = self.build(trial)
        trial_fits = inner_fits(template, panel, cv_split(self.cv, horizon), "tune")
        return trial_fits * self.n_trials + template.plan_fits(panel, horizon)

    def fit(self, panel: Panel, h: Length, quantiles: Sequence[float] | None = None) -> Fitted:
        """Rebuild and fit the winning specification on all available history."""
        result = tune(
            self.build,
            panel,
            cv_split(self.cv, steps(h, panel.freq)),
            self.metric,
            self.n_trials,
            seed=self.seed,
            quantiles=quantiles,
        )
        return result.best.fit(panel, h, quantiles)


@dataclass(frozen=True, init=False)
class Routed(BaseProcedure):
    """Partition series by the first matching predicate on their training profiles.

    Parameters
    ----------
    rules
        Ordered pairs of profile predicates and forecasters.
    default
        Procedure for unmatched series.

    Returns
    -------
    Routed
        A forecast procedure selecting a route per series.

    Examples
    --------
    >>> import zukunft as zk
    >>> d = zk.datasets.air_passengers()
    >>> fc = zk.Forecaster({"last": zk.models.Naive()})
    >>> routed = zk.Routed((pl.col('length') < 10, fc), default=fc)
    >>> routed.forecast(d.train, 2).height
    2
    """

    rules: tuple[tuple[pl.Expr, Any], ...]
    default: Any

    def __init__(self, *rules: tuple[pl.Expr, Any], default: Any):
        object.__setattr__(self, "rules", rules)
        object.__setattr__(self, "default", default)

    def replace(self, **changes: Any) -> Routed:
        """Return a variant of the routing rules."""
        return Routed(
            *changes.get("rules", self.rules), default=changes.get("default", self.default)
        )

    def plan_fits(self, panel: Panel, horizon: int) -> FitPlan:
        """List the model fits required by this procedure and its child forecasts."""
        fits: FitPlan = []
        for _, route in self.rules:
            fits.extend(route.plan_fits(panel, horizon))
        return fits + self.default.plan_fits(panel, horizon)

    def fit(self, panel: Panel, h: Length, quantiles: Sequence[float] | None = None) -> Routes:
        """Fit each procedure using only its assigned keys."""
        profile = panel.as_of(None).profile()
        routes = []
        for condition, fc in (*self.rules, (pl.lit(True), self.default)):
            selected = profile.filter(condition).select(panel.keys)
            if selected.height:
                routes.append((selected, fc.fit(restrict(panel, selected), h, quantiles)))
            profile = profile.filter(~condition.fill_null(False))
        return Routes(panel, routes)


@dataclass
class Routes:
    panel: Panel
    routes: list

    def dispatch(self, method: str, **kwargs: Any) -> Frame:
        frames = []
        data = kwargs.pop("data", None)
        sink = kwargs.pop("sink", None)
        for keys, fitted in self.routes:
            if data is not None:
                kwargs["data"] = restrict(data, keys)
            frames.append(getattr(fitted, method)(**kwargs))
        return finish(pl.concat(frames, how="diagonal_relaxed"), self.panel, sink)

    def predict(self, **kwargs: Any) -> Frame:
        return self.dispatch("predict", **kwargs)

    def sample(self, n: int, **kwargs: Any) -> Frame:
        return self.dispatch("sample", n=n, **kwargs)

    def report(self) -> Frame:
        return self.dispatch("report")

    def insample(self) -> Frame:
        return self.dispatch("insample")
