"""Gaussian likelihood estimation and forecasting on contiguous time series."""

from __future__ import annotations

import warnings
from abc import abstractmethod
from collections.abc import Callable, Mapping, Sequence
from statistics import NormalDist

import numpy as np
import polars as pl
from attrs import Attribute, field, frozen
from numpy.typing import NDArray

from zukunft import _kernels
from zukunft.frames import qname
from zukunft.models.window import Window as Window
from zukunft.models.window import WindowModel

type Pair = tuple[list[float], list[float]]


def integer(minimum: int) -> Callable[[object, Attribute[int], int], None]:
    """Require an integer of at least the specified size, excluding booleans."""

    def validate(_: object, attr: Attribute[int], value: int) -> None:
        if type(value) is not int or value < minimum:
            raise ValueError(f"{attr.name} requires an integer >= {minimum}")

    return validate


def orders(size: int) -> Callable[[object, Attribute[tuple[int, ...]], tuple[int, ...]], None]:
    """Validate a fixed number of nonnegative lag orders."""

    def validate(_: object, attr: Attribute[tuple[int, ...]], value: tuple[int, ...]) -> None:
        if len(value) != size or any(type(n) is not int or n < 0 for n in value):
            raise ValueError(f"{attr.name} requires {size} nonnegative integers")

    return validate


def intervals(
    mean: np.ndarray, scale: np.ndarray, quantiles: Sequence[float]
) -> dict[str, np.ndarray]:
    """Compute marginal Gaussian quantiles on the fitted scale."""
    result = {"pred": mean}
    for q in quantiles:
        result[qname(q)] = mean + NormalDist().inv_cdf(q) * scale
    return result


@frozen(kw_only=True)
class Native(WindowModel):
    """Common settings for state-space and regression estimators."""

    fit_kwargs: Mapping[str, object] = field(factory=dict, converter=dict)


def _flat(array: np.ndarray | None) -> list[float]:
    return [] if array is None else array.ravel().tolist()


def stationary_covariance(
    transition: NDArray[np.float64], state_cov: NDArray[np.float64]
) -> np.ndarray:
    """Solve the discrete Lyapunov equation for a stationary state block."""
    from scipy.linalg import solve_discrete_lyapunov

    if len(transition) == 1:
        if abs(transition[0, 0]) >= 1:
            raise ValueError("Stationary state requires a stable transition")
        return state_cov / (1 - transition**2)
    return solve_discrete_lyapunov(transition, state_cov)


@frozen(eq=False)
class System:
    """Linear Gaussian dynamics and intercepts for a single window."""

    transition: np.ndarray
    design: np.ndarray
    state_cov: np.ndarray
    obs_cov: np.ndarray
    initial_state: np.ndarray | None = None
    initial_cov: np.ndarray | None = None
    state_intercept: np.ndarray | None = None
    obs_intercept: np.ndarray | None = None
    burn: int = 0

    def _prior(self) -> Pair:
        cov = self.initial_cov
        if cov is None:
            cov = stationary_covariance(self.transition, self.state_cov)
        mean = self.initial_state if self.initial_state is not None else np.zeros(len(cov))
        return _flat(mean), _flat(cov)

    def run(
        self, n: int, *, y: np.ndarray | None = None, prior: Pair | None = None, store: bool = True
    ) -> tuple[float, Pair, Pair]:
        """Run the Rust filter or propagate an existing prior without observations."""
        return _kernels.kalman(
            (
                _flat(self.transition),
                _flat(self.design),
                _flat(self.state_cov),
                _flat(self.obs_cov),
            ),
            (_flat(self.state_intercept), _flat(self.obs_intercept)),
            self._prior() if prior is None else prior,
            None if y is None else _flat(y),
            n,
            self.burn if y is not None else 0,
            store,
        )


@frozen(eq=False)
class Filtered:
    """Fitted state and one-step predictions in the original window order."""

    model: StateSpace
    params: np.ndarray
    prior: Pair
    fitted: np.ndarray

    def forecast(
        self, dates: pl.Series, x: np.ndarray | None, quantiles: Sequence[float]
    ) -> dict[str, np.ndarray]:
        """Propagate the conditional state and covariance for each future date."""
        h, k = len(dates), self.fitted.shape[1]
        system = self.model.system(self.params, x, len(self.fitted), h, k)
        _, (mean, variance), _ = system.run(h, prior=self.prior)
        scale = np.sqrt(np.maximum(0.0, np.asarray(variance))).reshape(h, k)
        return intervals(np.asarray(mean).reshape(h, k), scale, quantiles)

    def insample(self) -> np.ndarray:
        """Return historical one-step conditional means."""
        return self.fitted


@frozen(kw_only=True)
class StateSpace(Native):
    """Estimate unconstrained parameters using the Gaussian innovations likelihood."""

    @abstractmethod
    def system(
        self, params: np.ndarray, x: np.ndarray | None, start: int, n: int, k: int
    ) -> System:
        """Build the transition, observation and noise matrices."""

    @abstractmethod
    def estimate(self, window: Window) -> np.ndarray:
        """Initialize and estimate model-specific parameters."""

    def loss(self, params: np.ndarray, window: Window) -> float:
        """Return the negative log likelihood per training date."""
        n = len(window.time)
        try:
            system = self.system(params, window.x, 0, n, len(window.keys))
            value, _, _ = system.run(n, y=window.y, store=False)
        except (ValueError, FloatingPointError):
            return 1e30
        return value / n

    def optimize(
        self, initial: np.ndarray, window: Window, *, maxiter: int = 50, tol: float | None = None
    ) -> np.ndarray:
        """Minimize the mean innovations loss with finite-difference L-BFGS."""
        from scipy.optimize import minimize

        iterations = self.fit_kwargs.get("maxiter", maxiter)
        tolerance = self.fit_kwargs.get("tol", tol)
        if type(iterations) is not int or iterations < 1:
            raise ValueError("maxiter requires a positive integer")
        if tolerance is not None and (
            isinstance(tolerance, bool)
            or not isinstance(tolerance, (float, int))
            or not 0 < tolerance < float("inf")
        ):
            raise ValueError("tol must be positive and finite")
        result = minimize(
            self.loss,
            initial,
            args=(window,),
            method="L-BFGS-B",
            tol=tolerance,
            options={"maxiter": iterations, "eps": 1e-5},
        )
        if not result.success:
            warnings.warn(
                f"{type(self).__name__} optimization stopped before convergence. "
                f"Using the last parameter estimates. {result.message}",
                RuntimeWarning,
                stacklevel=3,
            )
        return np.asarray(result.x)

    def fit_window(self, window: Window, h: int) -> Filtered:
        """Estimate parameters and save the conditional distribution at the cutoff."""
        if unknown := self.fit_kwargs.keys() - {"maxiter", "tol"}:
            raise ValueError(f"Unknown fit options: {sorted(unknown)}")
        n, k = len(window.time), len(window.keys)
        params = self.estimate(window)
        system = self.system(params, window.x, 0, n, k)
        _, (values, _), prior = system.run(n, y=window.y)
        return Filtered(self, params, prior, np.asarray(values).reshape(n, k))
