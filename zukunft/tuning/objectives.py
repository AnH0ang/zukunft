"""Score a trial across validation folds and report progress for pruning."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Literal

import numpy as np
from attrs import frozen

from zukunft.evaluation import evaluate, iter_folds
from zukunft.forecaster import Forecaster
from zukunft.metrics import Metric
from zukunft.panel import Panel
from zukunft.splits import Split

if TYPE_CHECKING:
    from optuna.trial import BaseTrial

type Builder = Callable[[BaseTrial], Forecaster]


@frozen
class Objective:
    """Evaluate one trial on the same sequence of folds for each metric."""

    build: Builder
    panel: Panel
    cv: Split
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

    def __call__(self, trial: BaseTrial) -> float | tuple[float, ...]:
        """Return the mean score per metric and report scalar scores for pruning."""
        import optuna

        folds = iter_folds(self.build(trial), self.panel, self.cv, quantiles=self.quantiles)
        scores = []
        for i, fold in enumerate(folds):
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
    build: Builder,
    panel: Panel,
    cv: Split,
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
    ...     window = trial.suggest_int("w", 2, 4)
    ...     return zk.Forecaster({"mean": zk.models.WindowAverage(window=window)})
    >>> zk.objective(build, d.panel, zk.splits.holdout(2), zk.metrics.mae()).direction
    'minimize'
    """
    metrics = (metric,) if isinstance(metric, Metric) else tuple(metric)
    if not metrics or any(not isinstance(m, Metric) for m in metrics):
        raise TypeError("objective requires one or more Metric values")
    return Objective(build, panel, cv, metrics, quantiles)
