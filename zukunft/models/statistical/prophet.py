"""Segmented trends, Fourier seasonality and known regressors."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from math import isfinite

import numpy as np
import polars as pl
from attrs import field, frozen, validators

from zukunft import _kernels
from zukunft.frames import qname
from zukunft.models.window import Window, WindowModel

from .parameters import positive_integer

type Seasonality = bool | int | str
type Cycle = tuple[float, int]


def _days(time: pl.Series, origin: int) -> np.ndarray:
    # Form differences before casting so nanosecond steps survive conversion.
    values = (time.cast(pl.Int64).to_numpy() - origin).astype(float)
    if isinstance(time.dtype, pl.Datetime):
        values /= 86400 * {"ms": 1e3, "us": 1e6, "ns": 1e9}[time.dtype.time_unit]
    return values


def _cycles(value: Sequence[Cycle]) -> tuple[Cycle, ...]:
    return tuple((period, order) for period, order in value)


@frozen(eq=False)
class _Basis:
    origin: int
    span: float
    scale: float
    cap: float | None
    changes: np.ndarray
    cycles: tuple[Cycle, ...]
    center: np.ndarray
    spread: np.ndarray
    flat: bool
    multiply: bool

    def matrices(self, days: np.ndarray, x: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        """Build the trend basis and separate seasonal and regression effects."""
        t = days / self.span
        columns = [np.ones(len(t))]
        if not self.flat:
            columns.append(t)
        columns.extend(np.maximum(t - c, 0) for c in self.changes)
        features = [np.empty((len(t), 0))]
        for period, order in self.cycles:
            phase = np.outer(days, np.arange(1, order + 1)) * (2 * np.pi / period)
            features.extend((np.sin(phase), np.cos(phase)))
        if x is not None:
            features.append((x - self.center) / self.spread)
        return np.column_stack(columns), np.column_stack(features)

    def trend(self, z: np.ndarray) -> np.ndarray:
        """Map continuous log odds to the specified carrying capacity."""
        if self.cap is None:
            return z
        from scipy.special import expit

        return self.cap * expit(z)

    def combine(self, trend: np.ndarray, effect: np.ndarray) -> np.ndarray:
        """Combine effects on the scaled observation axis."""
        return trend * (1 + effect) if self.multiply else trend + effect


@frozen(eq=False)
class _Fit:
    spec: Prophet
    basis: _Basis
    growth: np.ndarray
    weights: np.ndarray
    sigma: float
    fitted: np.ndarray

    def insample(self) -> np.ndarray:
        """Return historical estimates at observed timestamps."""
        return self.fitted

    def forecast(
        self, dates: pl.Series, x: np.ndarray | None, quantiles: Sequence[float]
    ) -> dict[str, np.ndarray]:
        """Simulate future slope changes and observation noise for marginal quantiles."""
        b = self.basis
        days = _days(dates, b.origin)
        trend, features = b.matrices(days, x)
        z = trend @ self.growth
        effect = 0.0 * z if self.spec.trend_only else features @ self.weights
        out = {"pred": b.scale * b.combine(b.trend(z), effect)}
        if not quantiles:
            return out
        rng = np.random.default_rng(self.spec.seed)
        n = self.spec.n_samples
        simulated = np.broadcast_to(z, (n, len(z))).copy()
        count = len(b.changes)
        if count:
            # Slope jumps follow a Poisson process on normalized future time.
            horizons = days / b.span - 1
            width = np.mean(np.abs(self.growth[-count:]))
            if width > 0:
                for row, num in zip(
                    simulated, rng.poisson(count * horizons[-1], size=n), strict=True
                ):
                    jumps = np.sort(rng.uniform(0, float(horizons[-1]), int(num)))
                    deltas = rng.laplace(0.0, float(width), int(num))
                    idx = np.searchsorted(jumps, horizons)
                    row += (
                        horizons * np.r_[0.0, deltas.cumsum()][idx]
                        - np.r_[0.0, (deltas * jumps).cumsum()][idx]
                    )
        samples = b.combine(b.trend(simulated), effect)
        if not self.spec.trend_only:
            samples += rng.normal(0, self.sigma, samples.shape)
        for q, values in zip(quantiles, np.quantile(samples, quantiles, axis=0), strict=True):
            out[qname(q)] = b.scale * values
        return out


@frozen(kw_only=True)
class Prophet(WindowModel):
    """Fit a continuous segmented trend with sparse slope changes and Fourier terms.

    Prophet fits the trend, seasonal cycles and known regressors together,
    penalizing changes in slope at candidate changepoints. It extends the
    final trend segment and evaluates the seasonal and regressor effects
    at each future date. These effects can add to the trend or scale it.

    Parameters
    ----------
    growth
        Choose "linear", "flat" or "logistic". Logistic growth has a zero floor.
    cap
        Positive carrying capacity on the fitted scale for logistic growth.
    n_changepoints
        Candidate slope changes spaced across the early training observations.
    changepoint_range
        Fraction of the history eligible for automatic changepoints.
    changepoints
        Optional explicit zero-based training positions. Overrides the automatic grid.
    changepoint_prior_scale
        Laplace prior scale on slope changes. Smaller values favor fewer changes.
    yearly_seasonality, weekly_seasonality, daily_seasonality
        Use "auto", a boolean or a positive Fourier order. Calendar periods are
        in days. An integer time index uses one day per integer unit.
    seasonalities
        Extra (period, Fourier order) pairs, for example ((30.5, 3),).
    seasonality_mode
        Use "additive" or "multiplicative" effects for seasons and regressors.
    seasonality_prior_scale
        Gaussian prior scale for Fourier and known regressor coefficients.
    trend_only
        Return just the estimated trend after jointly fitting seasonal effects.
    known
        Numeric regressors such as holiday indicators, available through the horizon.
    transforms
        Reversible target transforms.
    n_samples, seed
        Number of uncertainty simulations and random seed for forecast quantiles.
    max_iter
        Maximum number of joint slope, regressor and variance updates.

    Returns
    -------
    Prophet
        A local model specification with a Rust penalized regression solver.

    References
    ----------
    [Sean J. Taylor and Benjamin Letham (2018).
    "Forecasting at Scale"](https://doi.org/10.1080/00031305.2017.1380080).
    """

    growth: str = field(default="linear", validator=validators.in_(("linear", "flat", "logistic")))
    cap: float | None = None
    n_changepoints: int = 25
    changepoint_range: float = 0.8
    changepoints: tuple[int, ...] | None = field(
        default=None, converter=lambda v: None if v is None else tuple(v)
    )
    changepoint_prior_scale: float = 0.05
    yearly_seasonality: Seasonality = "auto"
    weekly_seasonality: Seasonality = "auto"
    daily_seasonality: Seasonality = "auto"
    seasonalities: tuple[Cycle, ...] = field(default=(), converter=_cycles)
    seasonality_mode: str = field(
        default="additive", validator=validators.in_(("additive", "multiplicative"))
    )
    seasonality_prior_scale: float = 10.0
    trend_only: bool = field(default=False, validator=validators.instance_of(bool))
    n_samples: int = field(default=1000, validator=positive_integer)
    seed: int = 0
    max_iter: int = field(default=100, validator=positive_integer)

    def __attrs_post_init__(self) -> None:
        """Validate calendar settings and prior scales."""
        if (self.growth == "logistic") != (self.cap is not None) or (
            self.cap is not None and (not isfinite(self.cap) or self.cap <= 0)
        ):
            raise ValueError("A positive cap is required exclusively for logistic growth")
        if type(self.n_changepoints) is not int or self.n_changepoints < 0:
            raise ValueError("n_changepoints requires a nonnegative integer")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed requires a nonnegative integer")
        if not 0 < self.changepoint_range <= 1:
            raise ValueError("changepoint_range must be in (0, 1]")
        if self.changepoints is not None and (
            any(type(i) is not int or i <= 0 for i in self.changepoints)
            or tuple(sorted(set(self.changepoints))) != self.changepoints
            or (self.growth == "flat" and self.changepoints)
        ):
            raise ValueError(
                "changepoints require strictly increasing positive positions and a non-flat trend"
            )
        if any(
            not isfinite(s) or s <= 0
            for s in (self.changepoint_prior_scale, self.seasonality_prior_scale)
        ):
            raise ValueError("Prior scales must be finite and positive")
        for value in (self.yearly_seasonality, self.weekly_seasonality, self.daily_seasonality):
            if (
                value != "auto"
                and not isinstance(value, bool)
                and (type(value) is not int or value < 1)
            ):
                raise ValueError("Seasonality requires auto, a boolean or a positive Fourier order")
        if any(
            not isfinite(p) or p <= 0 or type(o) is not int or o <= 0 for p, o in self.seasonalities
        ):
            raise ValueError("Custom seasonality requires a positive period and integer order")

    def _basis(self, window: Window, days: np.ndarray) -> _Basis:
        span = float(days[-1] - days[0])
        if len(days) < 2 or span <= 0:
            raise ValueError("Prophet needs at least two distinct dates")
        spacing = np.diff(days).min()
        cycles = list(self.seasonalities)
        for setting, period, default, auto in (
            (self.yearly_seasonality, 365.25, 10, span >= 730),
            (self.weekly_seasonality, 7.0, 3, span >= 14 and spacing < 7),
            (self.daily_seasonality, 1.0, 4, span >= 2 and spacing < 1),
        ):
            if setting == "auto":
                setting = bool(auto)
            if setting:
                cycles.append((period, default if setting is True else int(setting)))
        if self.changepoints is not None:
            if any(i >= len(days) - 1 for i in self.changepoints):
                raise ValueError("changepoints must be inside the training history")
            indices = np.array(self.changepoints, dtype=int)
        else:
            end = max(0, min(len(days) - 2, int(len(days) * self.changepoint_range) - 1))
            count = 0 if self.growth == "flat" else min(self.n_changepoints, end)
            indices = np.linspace(0, end, count + 1)[1:].round().astype(int)
        x = window.x if window.x is not None else np.empty((len(days), 0))
        spread = x.std(axis=0, ddof=1)
        standardize = (spread > 0) & ~np.isin(x, [0, 1]).all(axis=0)
        scale = float(np.max(np.abs(window.y))) or 1.0
        return _Basis(
            int(window.time.cast(pl.Int64)[0]),
            span,
            scale,
            None if self.cap is None else self.cap / scale,
            (days[indices] - days[0]) / span,
            tuple(cycles),
            np.where(standardize, x.mean(axis=0), 0),
            np.where(standardize, spread, 1),
            self.growth == "flat",
            self.seasonality_mode == "multiplicative",
        )

    def fit_window(self, window: Window, h: int) -> _Fit:
        """Alternate a penalized Gauss-Newton fit and a noise variance update."""
        days = _days(window.time, int(window.time.cast(pl.Int64)[0]))
        b = self._basis(window, days)
        trend, features = b.matrices(days, window.x)
        y = window.y / b.scale
        base = 1 if b.flat else 2
        scales = [5.0] * base + [self.seasonality_prior_scale] * features.shape[1]
        growth = np.zeros(trend.shape[1])
        growth[0] = y.mean() if b.cap is None else 0.0
        weights = np.zeros(features.shape[1])
        variance = max(1e-10, float(y.var()))
        fitted = b.trend(trend @ growth)

        def penalty(g: np.ndarray, w: np.ndarray) -> float:
            # Twice the negative log prior, excluding constants.
            return float(
                np.sum((g[:base] / 5.0) ** 2)
                + np.sum((w / self.seasonality_prior_scale) ** 2)
                + 2 * np.abs(g[base:]).sum() / self.changepoint_prior_scale
            )

        nonlinear = b.multiply or b.cap is not None
        for _ in range(self.max_iter):
            z, effect = trend @ growth, features @ weights
            level = b.trend(z)
            derivative = np.ones_like(y) if b.cap is None else level * (1 - level / b.cap)
            if b.multiply:
                derivative *= 1 + effect
            reg = features * level[:, None] if b.multiply else features
            target = y - fitted + derivative * z + reg @ weights
            slopes = trend * derivative[:, None]
            design = np.column_stack((slopes[:, :base], reg, slopes[:, base:]))
            coef = np.array(
                _kernels.prophet_step(
                    design.T.tolist(),
                    target.tolist(),
                    scales,
                    self.changepoint_prior_scale,
                    variance,
                )
            )
            new_growth = np.r_[coef[:base], coef[len(scales) :]]
            new_weights = coef[base : len(scales)]
            # A change in the prior can justify a small increase in squared error.
            # Test the full objective when damping a nonlinear step.
            step = 1.0
            objective = np.sum((y - fitted) ** 2) + variance * penalty(growth, weights)
            while True:
                g = growth + step * (new_growth - growth)
                w = weights + step * (new_weights - weights)
                fitted = b.combine(b.trend(trend @ g), features @ w)
                error = float(np.sum((y - fitted) ** 2))
                candidate = error + variance * penalty(g, w)
                if not nonlinear or step == 0.0 or candidate <= objective + 1e-14:
                    break
                step = 0.0 if step <= 1e-8 else step / 2
            # Half-normal prior with standard deviation 0.5 on observation noise.
            updated = max(1e-14, 2 * error / (len(y) + np.sqrt(len(y) ** 2 + 16 * error)))
            change = max(
                np.max(abs(g - growth)),
                np.max(abs(w - weights), initial=0),
                abs(updated - variance),
            )
            # At saturation the log odds may keep changing while the posterior
            # and the observable trend have already stabilized.
            stable = (
                abs(candidate - objective) < 1e-10 * max(objective, 1e-12)
                and abs(updated - variance) < 1e-8 * variance
            )
            growth, weights, variance = g, w, updated
            if change < 1e-8 or stable:
                break
        else:
            warnings.warn("Prophet reached its iteration limit", RuntimeWarning, stacklevel=2)
        if self.trend_only:
            fitted = b.trend(trend @ growth)
        return _Fit(self, b, growth, weights, float(np.sqrt(variance)), b.scale * fitted)
