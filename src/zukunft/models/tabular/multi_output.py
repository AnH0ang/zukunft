"""Fit a single regressor with a matrix of targets."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl

from ...features import (
    featurize,
)
from ...panel import Panel
from ._base import Tabular
from ._fitted import _Fitted
from ._frames import _clean, _groups


@dataclass(frozen=True, kw_only=True)
class MultiOutput(Tabular):
    """Fit a single regressor with a matrix of targets.

    Parameters
    ----------
    estimator
        A regressor accepting a two-dimensional target.
    features
        Derived inputs evaluated in order on the available history.
    transforms
        Ordered transformations applied before fitting and reversed after
        prediction.
    by
        Key or static columns defining estimator groups.
    min_series
        Minimum series per group. Smaller groups share a pooled estimator.
    history
        Limit training rows per series after building features.
    exclude
        Omit the named columns from the estimator input.
    dropna
        Drop training rows with null inputs. Rows with missing targets are always
        removed.
    weight
        Weight expression multiplied by any sample weights on the panel.
    early_stopping
        Optional holdout split for selecting the number of boosting rounds.
    refit_full
        Refit on all eligible rows after choosing an iteration count.
    monotone
        Feature names mapped to decreasing (-1), unrestricted (0) or increasing (1)
        effects.
    fit_kwargs
        Extra keyword arguments passed to the estimator's fit method.
    dtype
        Numeric type of the estimator matrix.

    Returns
    -------
    MultiOutput
        Estimator strategy for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> from importlib.util import find_spec
    >>> if find_spec("sklearn"):
    ...     from sklearn.linear_model import Ridge
    ...     model = zk.models.MultiOutput(Ridge(), features=zk.lags("sales", 1, 7))
    """

    def _importance_steps(self, fitted: _Fitted, clamp: int) -> Sequence[int]:
        return range(1, fitted.h + 1)

    def _targets(self, p: Panel, h: int) -> list[str]:
        return [p.target, *(f"_zk_target_{i}" for i in range(1, h))]

    def _labels(self, df: pl.DataFrame, targets: list[str]) -> np.ndarray:
        # Keep a two-dimensional array even for a horizon of one.
        return df.select(targets).to_numpy()

    def _predict(
        self,
        fitted: _Fitted,
        panel: Panel,
        h: int,
        quantiles: Sequence[float],
        errors: pl.DataFrame | None,
    ) -> pl.DataFrame:
        ids = [*panel.keys, panel.time]
        names = fitted._columns(panel)
        parts = []
        index = panel._indexed()
        future = index.filter(pl.col("__step").is_between(1, h))
        bounded = panel.replace(frame=index.filter(pl.col("__step") <= h).drop("cutoff", "__step"))
        frame = (
            featurize(bounded, self.features, ordered=True)
            .select(names)
            .join(
                future.filter(pl.col("__step") == 1).select(ids),
                on=ids,
                how="semi",
                nulls_equal=True,
            )
            .collect()
        )
        _clean(frame, fitted.names)
        times = future.select(*ids, "__step").collect()
        for group, df in _groups(frame, self.by or (), fitted.merged).items():
            if (1, group) not in fitted.models:
                raise ValueError(f"No fitted estimator for group {group}, refit the model")
            model = fitted.models[1, group]
            X, unseen = model.encoder.encode(df)
            values = np.asarray(model.point.predict(X), dtype=float)
            if values.size != len(df) * fitted.h:
                raise ValueError(f"MultiOutput estimator must predict {fitted.h} values per row")
            values = values.reshape(len(df), fitted.h)[:, :h]
            wide = df.select(panel.keys).with_columns(
                unseen,
                pl.Series("pred", values).arr.to_list(),
                pl.int_ranges(1, h + 1).alias("__step"),
            )
            long = wide.explode("pred", "__step")
            parts.append(
                times.join(long, on=[*panel.keys, "__step"], nulls_equal=True).drop("__step")
            )
        return fitted._finish(panel, parts)
