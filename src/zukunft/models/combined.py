"""Training and inference for combinations of named and nested forecasters."""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Self

import numpy as np
import polars as pl

from .._utils import Names, Spec, identity, names, qcols
from ..evaluation import combine, weights, with_actual
from ..metrics import Metric, mae
from ..panel import Panel
from .tabular import Direct

__all__ = ["Ensemble", "Stack", "Bag", "Residual", "Hurdle"]


@dataclass(frozen=True, init=False)
class _Named(Spec, ABC):
    """Combine the outputs of other named models in the same forecast."""

    members: tuple[str, ...]
    cv: Any

    @property
    def _learned(self) -> bool:
        return True

    @abstractmethod
    def _fit(self, bt: pl.DataFrame, panel: Panel) -> Any: ...

    @abstractmethod
    def _aggregate(self, frame: pl.DataFrame, state: Any, name: str) -> pl.DataFrame: ...


@dataclass(frozen=True, init=False)
class Ensemble(_Named):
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

    method: str
    by: tuple[str, ...]
    metric: Metric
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

    @property
    def _learned(self) -> bool:
        return self.method in ("inverse_error", "best")

    def _fit(self, bt: pl.DataFrame, panel: Panel) -> pl.DataFrame:
        return weights(bt, self.metric, self.by, panel, self.method)

    def _aggregate(
        self, frame: pl.DataFrame, state: pl.DataFrame | None, name: str
    ) -> pl.DataFrame:
        if state is not None:
            return combine(frame, state, name)
        ids = [k for k in identity(frame) if k != "model"]
        cols = pl.col("pred", *qcols(frame))
        if self.method == "median":
            expr = cols.median()
        elif self.method == "trimmed":
            k = int(self.trim * len(self.members))
            expr = cols.sort().slice(k, len(self.members) - 2 * k).mean()
        else:
            expr = cols.mean()
        return frame.group_by(ids).agg(expr).with_columns(model=pl.lit(name, dtype=pl.Categorical))


@dataclass(frozen=True, init=False)
class Stack(_Named):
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

    meta: Any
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

    def _matrix(self, frame: pl.DataFrame, value: str) -> pl.DataFrame:
        ids = [k for k in identity(frame) if k != "model"]
        return (
            frame.pivot(on="model", index=ids, values=value)
            .select(*ids, *self.members)
            .drop_nulls(list(self.members))
            .sort(ids)
        )

    def _fit(self, bt: pl.DataFrame, panel: Panel) -> Any:
        data = with_actual(self._matrix(bt, "pred"), panel).drop_nulls("actual")
        est = copy.deepcopy(self.meta)
        est.fit(data.select(self.members).to_numpy(), data["actual"].to_numpy())
        return est

    def _aggregate(self, frame: pl.DataFrame, state: Any, name: str) -> pl.DataFrame:
        ids = [k for k in identity(frame) if k != "model"]
        out = None
        for c in ["pred", *qcols(frame)]:
            wide = self._matrix(frame, c)
            series = pl.Series(
                c,
                np.asarray(state.predict(wide.select(self.members).to_numpy())).reshape(-1),
                dtype=pl.Float64,
            )
            if out is None:
                out = wide.select(ids)
            out = out.with_columns(series)
        assert out is not None
        return out.with_columns(model=pl.lit(name, dtype=pl.Categorical))


def _fit_inner(model: Any, panel: Panel, h: int, q: tuple) -> Any:
    from ..forecaster import Forecaster

    return Forecaster({"inner": model}).fit(panel, h, q)


class _Nested(Spec, ABC):
    """Fit independent child forecasters and combine their values on the same grid."""

    @abstractmethod
    def _fit(self, panel: Panel, h: int, q: tuple) -> tuple: ...

    @abstractmethod
    def _reduce(self, values: pl.Expr) -> pl.Expr: ...

    def _panels(self, panel: Panel, fits: tuple) -> tuple[Panel, ...]:
        return (panel,) * len(fits)

    def _predict(self, fits: tuple, panel: Panel, h: int, q: tuple, update: bool) -> pl.DataFrame:
        panels = self._panels(panel, fits) if update else (None,) * len(fits)
        parts = [
            inner.predict(h=h, quantiles=q, data=data)
            for inner, data in zip(fits, panels, strict=True)
        ]
        values = pl.col("pred", *qcols(parts[0]))
        return pl.concat(parts).group_by(*panel.keys, panel.time).agg(self._reduce(values))


@dataclass(frozen=True)
class Bag(_Nested):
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

    def inputs(self, panel: Panel) -> tuple[str, ...]:
        """Resolve the columns used by each replica."""
        from .._engine import inputs

        return inputs(self.model, panel)

    def _replica(self, seed: int) -> Any:
        if hasattr(self.model, "seed"):
            return self.model.replace(seed=seed)
        if hasattr(self.model, "_seeded"):
            return self.model._seeded(seed)
        raise ValueError("Bag needs a model with seed or random_state")

    def _fit(self, panel: Panel, h: int, q: tuple) -> tuple:
        seeds = range(self.seeds) if isinstance(self.seeds, int) else self.seeds
        if not seeds:
            raise ValueError("Bag requires at least one seed")
        return tuple(_fit_inner(self._replica(seed), panel, h, q) for seed in seeds)

    def _reduce(self, values: pl.Expr) -> pl.Expr:
        return values.mean()


@dataclass(frozen=True)
class Residual(_Nested):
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

    @staticmethod
    def _residual_panel(p: Panel, base: Any) -> Panel:
        residuals = base.residuals().select(*p.keys, p.time, "residual")
        return p.replace(
            frame=p.frame.drop(p.target)
            .join(residuals.lazy(), on=[*p.keys, p.time], how="left", nulls_equal=True)
            .rename({"residual": p.target})
            # The base method has no one-step prediction during its warmup.
            .filter(
                pl.col(p.time)
                >= pl.col(p.time).filter(pl.col(p.target).is_not_null()).min().over(p.keys)
            )
        )

    def inputs(self, panel: Panel) -> tuple[str, ...]:
        """Resolve inputs of both the base model and its correction."""
        from .._engine import inputs

        return tuple(dict.fromkeys((*inputs(self.base, panel), *inputs(self.model, panel))))

    def _fit(self, panel: Panel, h: int, q: tuple) -> tuple:
        base = _fit_inner(self.base, panel, h, q)
        return base, _fit_inner(self.model, self._residual_panel(panel, base), h, q)

    def _panels(self, panel: Panel, fits: tuple) -> tuple[Panel, Panel]:
        return panel, self._residual_panel(panel, fits[0])

    def _reduce(self, values: pl.Expr) -> pl.Expr:
        return values.sum()


@dataclass
class _Positive:
    estimator: Any

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs: Any) -> None:
        mask = y > 0
        if "sample_weight" in kwargs:
            kwargs["sample_weight"] = kwargs["sample_weight"][mask]
        if mask.any():
            self.estimator.fit(X[mask], y[mask], **kwargs)
        else:
            self.estimator = None

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.zeros(len(X)) if self.estimator is None else self.estimator.predict(X)


@dataclass
class _Probability:
    estimator: Any
    constant: float | None = None

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs: Any) -> None:
        labels = y > 0
        if labels.all() or not labels.any():
            self.constant = float(labels[0])
        else:
            self.estimator.fit(X, labels, **kwargs)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (
            np.full(len(X), self.constant)
            if self.constant is not None
            else self.estimator.predict_proba(X)[:, 1]
        )


@dataclass(frozen=True)
class Hurdle(_Nested):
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

    def inputs(self, panel: Panel) -> tuple[str, ...]:
        """Resolve the shared inputs of the probability and size models."""
        return Direct(self.regressor, features=self.features).inputs(panel)

    def _fit(self, panel: Panel, h: int, q: tuple) -> tuple:
        features = self.features or [pl.col(panel.time).cast(pl.Float64).alias("_time")]
        return (
            _fit_inner(Direct(_Probability(self.classifier), features=features), panel, h, q),
            _fit_inner(Direct(_Positive(self.regressor), features=features), panel, h, q),
        )

    def _reduce(self, values: pl.Expr) -> pl.Expr:
        return values.product()
