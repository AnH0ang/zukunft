"""Fit one independent regressor per horizon step or block."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import polars as pl

from ...features import (
    _rolling_source,
)
from ...panel import Panel
from ._base import Tabular
from ._estimators import quantile_params
from ._fitted import _Fitted
from ._frames import _positive, _training_grid


@dataclass(frozen=True, kw_only=True)
class Direct(Tabular):
    """Fit one independent regressor per horizon step or block.

    Parameters
    ----------
    estimator
        A regressor with fit and predict methods.
    block
        Number of steps sharing an estimator or "all" for a single estimator.
    steps
        Optional list of steps to forecast instead of the full horizon.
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
    Direct
        Estimator strategy for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> from importlib.util import find_spec
    >>> if find_spec("sklearn"):
    ...     from sklearn.linear_model import Ridge
    ...     model = zk.models.Direct(Ridge(), features=zk.lags("sales", 1, 7))
    """

    block: int | str = 1
    steps: Sequence[int | str] | None = None

    # Horizon models consume whole matrices. Preserve column layout for
    # backends that accept it.
    _column_major = True

    def __post_init__(self) -> None:
        """Validate estimator options and normalize feature settings."""
        super().__post_init__()
        if self.steps is not None:
            if self.block != 1 or not self.steps or len(set(self.steps)) != len(self.steps):
                raise ValueError("Direct steps must be nonempty and unique, with no block")
            object.__setattr__(self, "steps", tuple(self.steps))
        if isinstance(self.block, int) and self.block < 1:
            raise ValueError("Direct block must be positive or 'all'")

    def _plan(self, p: Panel, h: int) -> dict[int, list[int]]:
        if self.steps:
            chosen = sorted(_positive(x, p.freq) for x in self.steps)
            if chosen[-1] > h or len(set(chosen)) != len(chosen):
                raise ValueError("Direct steps must be distinct and inside h")
            return {n: [n] for n in chosen}
        width = h if self.block == "all" else _positive(self.block, p.freq)
        return {
            min(i + width, h): list(range(i + 1, min(i + width, h) + 1)) for i in range(0, h, width)
        }

    def _clamp(self, panel: Panel, step: int, h: int | None) -> int:
        if not h:
            return step
        return next(n for n, ss in self._plan(panel, h).items() if step in ss)

    def _check_quantile(self, q: float) -> None:
        quantile_params(self.estimator, q)

    def _training_frames(self, fitted: _Fitted) -> Iterator[tuple[int, pl.DataFrame]]:
        if len(fitted.plan) == 1:
            yield from super()._training_frames(fitted)
            return
        panel, names, h = fitted.training, fitted.names, fitted.h
        grid = _training_grid(panel, h)
        training = panel.replace(frame=grid)
        future_steps = None
        if panel.known and panel._masked is not None and _rolling_source(panel) is None:
            future_steps = grid["__step"]
        for clamp, forecast_steps in fitted.plan.items():
            features = None
            if future_steps is not None:
                # The feature pass for training already evaluated the future
                # covariates on the masked panel. Keep only the rows assigned
                # to this estimator, never the full training matrix.
                matrix = self._inputs(training, names, clamp).collect()
                fitted.future_rows[clamp] = matrix[future_steps.is_in(forecast_steps).arg_true()]
                features = matrix.lazy()
            yield (
                clamp,
                self._frame(training, names, clamp, h, indexed=True, features=features).collect(),
            )

    def _predict(
        self,
        fitted: _Fitted,
        panel: Panel,
        h: int,
        quantiles: Sequence[float],
        errors: pl.DataFrame | None,
    ) -> pl.DataFrame:
        if panel is fitted.training and h == fitted.h and fitted.future_rows:
            parts = [
                fitted._run(frame, [*panel.keys, panel.time], clamp, quantiles)
                for clamp, frame in fitted.future_rows.items()
            ]
            return fitted._finish(panel, parts)
        return super()._predict(fitted, panel, h, quantiles, errors)
