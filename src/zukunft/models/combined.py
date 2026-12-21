"""Declarative combinations of named and nested forecasters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Self

from .._utils import Names, Spec, names
from ..metrics import Metric, mae

__all__ = ["Ensemble", "Stack", "Bag", "Residual", "Hurdle"]


@dataclass(frozen=True, init=False)
class Ensemble(Spec):
    """Combine named members on their original target scale.

    Parameters
    ----------
    members
        Names of models in the same forecaster.
    method
        Aggregation rule. Choose mean, median, trimmed, inverse_error or best.
    trim
        Fraction removed from each tail for the trimmed mean.
    metric
        Score used to learn weights or choose a member.
    by
        Grouping columns for separate weights.
    cv
        Inner validation schedule or number of expanding folds.

    Returns
    -------
    Ensemble
        A combination on the original scale.

    Examples
    --------
    >>> import zukunft as zk
    >>> zk.models.Ensemble('a', 'b').members
    ('a', 'b')
    """

    members: tuple[str, ...]
    method: str
    by: tuple[str, ...]
    metric: Metric
    cv: Any
    trim: float
    transforms: tuple = ()

    def __init__(
        self,
        *members: str,
        method: str = "mean",
        by: Names = None,
        metric: Metric | None = None,
        cv: Any = 3,
        trim: float = 0.1,
    ):
        if not members or len(set(members)) != len(members):
            raise ValueError("Ensemble requires distinct members")
        if method not in ("mean", "median", "trimmed", "inverse_error", "best"):
            raise ValueError("unknown Ensemble method")
        if not 0 <= trim < 0.5:
            raise ValueError("Ensemble trim must be between zero and one half")
        for key, value in dict(
            members=members,
            method=method,
            metric=metric or mae(),
            by=tuple(names(by)),
            cv=cv,
            trim=trim,
        ).items():
            object.__setattr__(self, key, value)

    def replace(self, **changes: Any) -> Self:
        """Return a variant of the combination."""
        options = {**vars(self), **changes}
        return type(self)(*options.pop("members"), **options)


@dataclass(frozen=True, init=False)
class Stack(Spec):
    """Fit a meta-regressor on out-of-fold predictions.

    Parameters
    ----------
    members
        Names of input models.
    meta
        Estimator fitted on out-of-fold predictions.
    cv
        Inner evaluation schedule.

    Returns
    -------
    Stack
        A learned combination of named forecasts.

    Examples
    --------
    >>> import zukunft as zk
    >>> from sklearn.linear_model import Ridge
    >>> zk.models.Stack('a', 'b', meta=Ridge()).cv
    5
    """

    members: tuple[str, ...]
    meta: Any
    cv: Any
    transforms: tuple = ()

    def __init__(self, *members: str, meta: Any, cv: Any = 5):
        if not members or len(set(members)) != len(members):
            raise ValueError("Stack requires distinct members")
        object.__setattr__(self, "members", members)
        object.__setattr__(self, "meta", meta)
        object.__setattr__(self, "cv", cv)

    def replace(self, **changes: Any) -> Self:
        """Return a variant of the stack."""
        options = {**vars(self), **changes}
        return type(self)(*options.pop("members"), **options)


@dataclass(frozen=True)
class Bag(Spec):
    """Refit a stochastic model with several independent seeds.

    Parameters
    ----------
    model
        Model with a configurable random seed.
    seeds
        Number of replicas or explicit seeds.
    transforms
        Target transformations before fitting the replicas.

    Returns
    -------
    Bag
        Average over independent fits.

    Examples
    --------
    >>> import zukunft as zk
    >>> zk.models.Bag(zk.models.MLP(context=12), seeds=4).seeds
    4
    """

    model: Any
    seeds: int | tuple[int, ...] = 5
    transforms: tuple = ()


@dataclass(frozen=True)
class Residual(Spec):
    """Model the one-step errors left by the base model.

    Parameters
    ----------
    base
        Model that supplies the initial forecast.
    model
        Correction model fitted to the base model's residuals.
    transforms
        Shared outer transformations.

    Returns
    -------
    Residual
        Additive forecast of level and corrections.

    Examples
    --------
    >>> import zukunft as zk
    >>> from sklearn.linear_model import Ridge
    >>> correction = zk.models.Direct(Ridge(), features=[zk.lag('y', 1)])
    >>> pair = zk.models.Residual(zk.models.Naive(), correction)
    """

    base: Any
    model: Any
    transforms: tuple = ()


@dataclass(frozen=True)
class Hurdle(Spec):
    """Multiply the probability of nonzero demand by conditional positive demand.

    Parameters
    ----------
    classifier
        Classifier estimating the probability of positive demand.
    regressor
        Regressor estimating demand size when positive.
    features
        Derived inputs evaluated in order on the available history.
    transforms
        Ordered transformations applied before fitting and reversed after
        prediction.

    Returns
    -------
    Hurdle
        Conditional mean weighted by positive demand probability.

    Examples
    --------
    >>> import zukunft as zk
    >>> from sklearn.linear_model import LogisticRegression, Ridge
    >>> m = zk.models.Hurdle(LogisticRegression(), Ridge(), features=[zk.lag('y', 1)])
    """

    classifier: Any
    regressor: Any
    features: tuple = ()
    transforms: tuple = ()
