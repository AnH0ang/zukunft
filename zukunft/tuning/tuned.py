"""Select a forecaster by running a new study at each training cutoff."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Self, TypedDict, Unpack

from attrs import evolve, frozen

from zukunft.forecaster import Fitted
from zukunft.forecaster.planning import FitPlan, inner_fits
from zukunft.metrics import Metric
from zukunft.panel import Length, Panel, steps
from zukunft.splits import Split, cv_split

from .objectives import Builder
from .procedure import BaseProcedure
from .study import tune


class TuningChanges(TypedDict, total=False):
    """Search settings accepted by Tuned.replace."""

    build: Builder
    cv: int | Split
    metric: Metric
    n_trials: int
    seed: int


@frozen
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
    ...     window = trial.suggest_int("w", 2, 4)
    ...     return zk.Forecaster({"mean": zk.models.WindowAverage(window=window)})
    >>> zk.Tuned(build, cv=2, metric=zk.metrics.mae()).n_trials
    30
    """

    build: Builder
    cv: int | Split
    metric: Metric
    n_trials: int = 30
    seed: int = 0

    def replace(self, **changes: Unpack[TuningChanges]) -> Self:
        """Return a copy with the named settings changed."""
        return evolve(self, **changes)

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
