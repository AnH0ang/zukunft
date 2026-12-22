"""Run Optuna studies and rebuild forecasters from completed trials."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, TypedDict, Unpack

import polars as pl
from attrs import frozen

from zukunft.forecaster import Forecaster
from zukunft.metrics import Metric
from zukunft.panel import Panel
from zukunft.splits import Split

from .objectives import Builder, objective

if TYPE_CHECKING:
    from optuna import Study
    from optuna.pruners import BasePruner
    from optuna.samplers import BaseSampler
    from optuna.storages import BaseStorage
    from optuna.trial import FrozenTrial

type Callback = Callable[[Study, FrozenTrial], None]


class OptimizeOptions(TypedDict, total=False):
    """Options for optimizing a new or existing study."""

    timeout: float | None
    n_jobs: int
    catch: Iterable[type[Exception]] | type[Exception]
    callbacks: Iterable[Callback] | None
    gc_after_trial: bool
    show_progress_bar: bool


class StudyOptions(OptimizeOptions, total=False):
    """Allow configuration of the sampler and storage when creating a study."""

    storage: str | BaseStorage | None
    sampler: BaseSampler | None
    pruner: BasePruner | None
    study_name: str | None
    load_if_exists: bool


@frozen
class Result:
    """An Optuna study and reproducible model-building function."""

    study: Study
    build: Builder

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
    build: Builder,
    panel: Panel,
    cv: Split,
    metric: Metric | Sequence[Metric],
    n_trials: int = 30,
    *,
    study: Study | None = None,
    log: Callback | None = None,
    quantiles: Sequence[float] | None = None,
    seed: int = 0,
    **options: Unpack[StudyOptions],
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
    ...     window = trial.suggest_int("w", 2, 4)
    ...     return zk.Forecaster({"mean": zk.models.WindowAverage(window=window)})
    >>> result = zk.tune(build, d.panel, zk.splits.holdout(2), zk.metrics.mae(), n_trials=2)
    >>> result.trials.height
    2
    """
    import optuna

    obj = objective(build, panel, cv, metric, quantiles=quantiles)
    if study is None:
        if "sampler" not in options:
            options["sampler"] = optuna.samplers.TPESampler(seed=seed)
        study = optuna.create_study(
            directions=obj.directions,
            sampler=options.pop("sampler"),
            storage=options.pop("storage", None),
            pruner=options.pop("pruner", None),
            study_name=options.pop("study_name", None),
            load_if_exists=options.pop("load_if_exists", False),
        )
    if log is not None:
        options["callbacks"] = [*(options.get("callbacks") or ()), log]
    optimize: OptimizeOptions = options
    study.optimize(obj, n_trials=n_trials, **optimize)
    return Result(study, build)
