"""Arps rate decline and cumulative production forecasts."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from math import isfinite
from typing import ClassVar, Literal

import numpy as np
import polars as pl
from attrs import field, frozen, validators

from zukunft import _kernels
from zukunft.frames import qname
from zukunft.models.capabilities import Capabilities
from zukunft.models.window import Window, WindowModel

from .parameters import positive_integer


def _elapsed(dates: pl.Series, origin: int) -> np.ndarray:
    elapsed = dates.cast(pl.Int64).to_numpy() - origin
    if isinstance(dates.dtype, pl.Datetime):
        units = {"ms": 1e3, "us": 1e6, "ns": 1e9}[dates.dtype.time_unit]
        return elapsed / (86400 * units)
    return elapsed.astype(float)


@frozen(eq=False)
class _Curve:
    spec: _Arps
    origin: int
    params: np.ndarray
    covariance: np.ndarray | None
    fitted: np.ndarray
    scale: float
    shift: float

    def forecast(
        self, dates: pl.Series, x: np.ndarray | None, quantiles: Sequence[float]
    ) -> dict[str, np.ndarray]:
        """Evaluate the fitted curve and draw parameters for marginal quantiles."""
        time = _elapsed(dates, self.origin)
        model = self.spec
        params = self.params[None, :]
        if quantiles and self.covariance is not None:
            rng = np.random.default_rng(model.random_state)
            samples = rng.multivariate_normal(self.params, self.covariance, size=model.n_samples)
            samples[:, 0] = samples[:, 0].clip(min=0)
            samples[:, 1] = samples[:, 1].clip(min=1e-10)
            if model._exponent is None:
                samples[:, 2] = samples[:, 2].clip(1e-10, 2)
            params = np.vstack((params, samples))
        cumulative = model.output == "cumulative"
        curves = model._evaluate(time, params, cumulative) * self.scale + self.shift
        if cumulative:
            curves = curves - curves[:, :1] + model.base_np
        result = {"pred": curves[0]}
        if quantiles:
            draws = curves[1:] if len(curves) > 1 else curves
            bounds = np.quantile(draws, quantiles, axis=0, method="inverted_cdf")
            result.update({qname(q): row for q, row in zip(quantiles, bounds, strict=True)})
        return result

    def insample(self) -> np.ndarray:
        """Keep historical residuals in the observed rate units."""
        return self.fitted


@frozen
class _Arps(WindowModel):
    qi_init: float | None = None
    di_init: float = 0.1
    n_samples: int = field(default=1000, kw_only=True, validator=positive_integer)
    random_state: int | None = field(default=None, kw_only=True)
    output: str = field(
        default="rate", kw_only=True, validator=validators.in_(("rate", "cumulative"))
    )
    anchor: str | Literal[False] = field(default=False, kw_only=True)
    base_np: float = field(default=0.0, kw_only=True)
    max_fit_retries: int = field(default=3, kw_only=True)
    _exponent: ClassVar[float | None] = None

    @property
    def capabilities(self) -> Capabilities:
        """Require only the observed rate history."""
        return super().capabilities.replace(known=False)

    def __attrs_post_init__(self) -> None:
        """Validate initial estimates, random seed and output options."""
        if self.known:
            raise ValueError("Arps decline curves do not support known regressors")
        if self.anchor is not False and self.anchor not in ("additive", "multiplicative"):
            raise ValueError("anchor must be False, 'additive' or 'multiplicative'")
        if self.qi_init is not None and (not isfinite(self.qi_init) or self.qi_init < 0):
            raise ValueError("qi_init must be finite and nonnegative")
        if not isfinite(self.di_init) or self.di_init < 1e-10:
            raise ValueError("di_init must be finite and at least 1e-10")
        if not isfinite(self.base_np):
            raise ValueError("base_np must be finite")
        if type(self.max_fit_retries) is not int or self.max_fit_retries < 0:
            raise ValueError("max_fit_retries must be a nonnegative integer")
        if self.random_state is not None and (
            type(self.random_state) is not int or self.random_state < 0
        ):
            raise ValueError("random_state must be a nonnegative integer or None")

    def _evaluate(self, time: np.ndarray, params: np.ndarray, cumulative: bool) -> np.ndarray:
        """Evaluate one or more curves at elapsed integer units or calendar days."""
        if self._exponent is not None:
            params = np.column_stack((params, np.full(len(params), self._exponent)))
        return np.asarray(_kernels.arps_curves(time.tolist(), params.tolist(), cumulative))

    def _fit(self, time: np.ndarray, rates: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        from scipy.optimize import curve_fit

        def curve(t: np.ndarray, *params: float) -> np.ndarray:
            return self._evaluate(t, np.asarray([params]), False)[0]

        qi = max(float(rates[0]), 1e-10) if self.qi_init is None else self.qi_init
        decline = self.di_init
        if 0 < rates[-1] < rates[0]:
            decline = max(float(np.log(rates[0] / rates[-1]) / time[-1]), 1e-10)
        initial = np.array(
            [qi, decline, self.b_init] if isinstance(self, ArpsHyperbolic) else [qi, decline]
        )
        lower = np.full(len(initial), 1e-10)
        lower[0] = 0
        guess = initial
        rng = np.random.default_rng(self.random_state)
        for attempt in range(self.max_fit_retries + 1):
            if attempt:
                guess = np.maximum(
                    lower, initial * np.exp(rng.uniform(-np.log(2), np.log(2), len(initial)))
                )
            try:
                fit: tuple[np.ndarray, np.ndarray] = curve_fit(
                    curve, time, rates, p0=guess, bounds=(lower, np.inf), maxfev=50000
                )
            except RuntimeError:
                continue
            params, covariance = fit
            return params, covariance if np.isfinite(covariance).all() else None
        warnings.warn(
            "Arps fit failed. Using initial rates and point intervals.",
            RuntimeWarning,
            stacklevel=2,
        )
        return initial, None

    def fit_window(self, window: Window, h: int) -> _Curve:
        """Estimate a bounded least-squares rate curve for one series."""
        origin = int(window.time.cast(pl.Int64)[0])
        time = _elapsed(window.time, origin)
        params, covariance = self._fit(time, window.y)
        fitted = self._evaluate(time, params[None, :], False)[0]
        scale, shift = 1.0, 0.0
        if self.anchor == "multiplicative" and fitted[-1] != 0:
            scale = float(window.y[-1] / fitted[-1])
        elif self.anchor == "additive":
            shift = float(window.y[-1] - fitted[-1])
        return _Curve(self, origin, params, covariance, fitted, scale, shift)


@frozen
class ArpsExponential(_Arps):
    """Forecast rates with a constant fractional decline per unit time.

    The model fits the initial production rate and decline by bounded
    least squares. The rate falls by the same fraction in every equal
    time interval, so cumulative production approaches a finite limit.

    Parameters
    ----------
    qi_init, di_init
        Initial rate and nominal decline guesses. Declining endpoint rates
        supply the initial decline when available.
    output, base_np
        Forecast "rate" or "cumulative" production. Cumulative values start
        at base_np on the first forecast date.
    anchor
        Use "additive" or "multiplicative" to match the last observed rate,
        or False for the fitted curve.
    n_samples, random_state
        Number of parameter draws for quantiles and optional integer seed.
    max_fit_retries
        Retry failed fits from perturbed initial estimates.
    transforms
        Reversible target transforms.

    Returns
    -------
    ArpsExponential
        A rate curve with exponent zero.

    References
    ----------
    [J. J. Arps (1945). "Analysis of Decline Curves"](https://doi.org/10.2118/945228-G).
    """

    _exponent: ClassVar[float | None] = 0.0


@frozen
class ArpsHarmonic(_Arps):
    """Forecast a harmonic decline with exponent one.

    The model fits the initial rate and decline by bounded least squares.
    The reciprocal of the production rate grows linearly with elapsed time,
    so integrating the curve gives logarithmic growth in cumulative production.

    Parameters
    ----------
    qi_init, di_init
        Initial rate and nominal decline guesses.
    output, base_np
        Forecast "rate" or "cumulative" production starting at base_np.
    anchor
        Match the last rate with "additive" or "multiplicative", or use False.
    n_samples, random_state
        Parameter draw count and optional integer seed for native quantiles.
    max_fit_retries
        Retry failed fits from perturbed initial estimates.
    transforms
        Reversible target transforms.

    Returns
    -------
    ArpsHarmonic
        A harmonic production decline curve.

    References
    ----------
    [J. J. Arps (1945). "Analysis of Decline Curves"](https://doi.org/10.2118/945228-G).
    """

    _exponent: ClassVar[float | None] = 1.0


@frozen
class ArpsHyperbolic(_Arps):
    """Estimate a hyperbolic rate curve with a free decline exponent.

    Bounded least squares fits the initial production rate, initial decline
    and exponent jointly. The exponent controls how quickly the fractional
    decline slows over time. The model evaluates the fitted rate curve or
    integrates it to forecast cumulative production.

    Parameters
    ----------
    qi_init, di_init, b_init
        Initial rate, nominal decline and exponent guesses.
    output, base_np
        Forecast "rate" or "cumulative" production starting at base_np.
    anchor
        Match the last rate with "additive" or "multiplicative", or use False.
    n_samples, random_state
        Parameter draw count and optional integer seed for native quantiles.
    max_fit_retries
        Retry failed fits from perturbed initial estimates.
    transforms
        Reversible target transforms.

    Returns
    -------
    ArpsHyperbolic
        A fitted hyperbolic production decline curve.

    References
    ----------
    [J. J. Arps (1945). "Analysis of Decline Curves"](https://doi.org/10.2118/945228-G).
    """

    b_init: float = 0.5

    def __attrs_post_init__(self) -> None:
        """Check the initial hyperbolic exponent."""
        super().__attrs_post_init__()
        if not isfinite(self.b_init) or self.b_init < 1e-10:
            raise ValueError("b_init must be finite and at least 1e-10")
