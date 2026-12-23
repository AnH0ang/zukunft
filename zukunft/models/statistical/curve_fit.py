"""Nonlinear least squares on a numeric time coordinate."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Literal

import numpy as np
import polars as pl
from attrs import field, frozen, validators

from zukunft.models.capabilities import Capabilities
from zukunft.models.window import Window, WindowModel

type Curve = Callable[..., np.ndarray | float]


def _index(time: pl.Series, origin: int, step: int | None) -> np.ndarray:
    ticks = time.cast(pl.Int64).to_numpy() - origin
    if step is not None:
        # Divide integer ticks before converting to days. This keeps small
        # subsecond differences exact even far from the Unix epoch.
        return (ticks // step).astype(float)
    if isinstance(time.dtype, pl.Datetime):
        units = {"ms": 1000, "us": 1_000_000, "ns": 1_000_000_000}
        return ticks / (86400 * units[time.dtype.time_unit])
    return ticks.astype(float)


def _evaluate(function: Curve, x: np.ndarray, params: np.ndarray) -> np.ndarray:
    values = np.asarray(function(x, *params), dtype=float)
    if values.ndim == 0:
        values = np.full(len(x), values.item())
    if values.shape != x.shape or not np.isfinite(values).all():
        raise ValueError("CurveFit function must return one finite value per timestamp")
    return values


@frozen(eq=False)
class _Fit:
    function: Curve
    origin: int
    step: int | None
    params: np.ndarray
    fitted: np.ndarray

    def forecast(
        self, dates: pl.Series, x: np.ndarray | None, quantiles: Sequence[float]
    ) -> dict[str, np.ndarray]:
        """Extrapolate on the same numeric axis as training."""
        time = _index(dates, self.origin, self.step)
        return {"pred": _evaluate(self.function, time, self.params)}

    def insample(self) -> np.ndarray:
        """Return the training curve for residual analysis."""
        return self.fitted


@frozen
class CurveFit(WindowModel):
    """Fit a user-supplied curve to each series with SciPy nonlinear least squares.

    The model converts timestamps to numbers and estimates the curve
    parameters that minimize the sum of squared residuals. It evaluates
    the fitted function at future timestamps on the same time scale.

    Parameters
    ----------
    function
        Callable with signature function(x, a, b, ...) returning the target
        at the numeric time values x. Use a module-level function to save
        and restore the fitted forecaster.
    curve_fit_params
        Options for scipy.optimize.curve_fit, including p0, bounds and maxfev.
    origin
        "unix_zero" uses integer index values directly and measures calendar
        dates in days since 1970-01-01 UTC. "first_index" subtracts the
        first training timestamp of each series.
    normalise_index
        Use whole intervals of the first observed time difference as the unit.
    transforms
        Reversible stages applied to the target before fitting.

    Returns
    -------
    CurveFit
        A local point forecaster.

    References
    ----------
    [SciPy developers. "scipy.optimize.curve_fit" API
    reference](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.curve_fit.html).
    """

    function: Curve = field(validator=validators.is_callable())
    curve_fit_params: Mapping[str, object] | None = field(
        default=None, validator=validators.optional(validators.instance_of(Mapping))
    )
    origin: Literal["unix_zero", "first_index"] = field(
        default="unix_zero", validator=validators.in_(("unix_zero", "first_index"))
    )
    normalise_index: bool = field(default=False, validator=validators.instance_of(bool))
    known: tuple[str, ...] = field(default=(), init=False)

    @property
    def capabilities(self) -> Capabilities:
        """Declare a time-only curve without a predictive distribution."""
        return super().capabilities.replace(known=False, quantiles=False)

    def fit_window(self, window: Window, h: int) -> _Fit:
        """Estimate curve parameters from the available observations."""
        from scipy.optimize import curve_fit

        ticks = window.time.cast(pl.Int64)
        origin = int(ticks[0]) if self.origin == "first_index" else 0
        step = None
        if self.normalise_index and len(ticks) > 1:
            step = int(ticks[1]) - int(ticks[0])
        x = _index(window.time, origin, step)
        solve: Callable[..., tuple[np.ndarray, *tuple[object, ...]]] = curve_fit
        params = solve(self.function, x, window.y, **(self.curve_fit_params or {}))[0]
        return _Fit(self.function, origin, step, params, _evaluate(self.function, x, params))
