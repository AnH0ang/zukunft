"""Intervals estimated from simulated forecast trajectories."""

from __future__ import annotations

from typing import TYPE_CHECKING

from attrs import frozen

from .base import Uncertainty

if TYPE_CHECKING:
    from zukunft.models.dispatch import Trainable


@frozen
class Bootstrap(Uncertainty):
    """Simulate paths by drawing errors from the fitted residuals."""

    kind = "bootstrap"
    _path_intervals = True

    def __attrs_post_init__(self) -> None:
        """Require at least one path."""
        if self.n < 1:
            raise ValueError("bootstrap requires n >= 1")

    def check_model(self, name: str, model: Trainable) -> None:
        """Reject models without support for residual simulation."""
        from zukunft.models.dispatch import uses_local_interface
        from zukunft.models.multivariate import VAR, VECM
        from zukunft.models.tabular import Recursive

        if not (uses_local_interface(model) or isinstance(model, (Recursive, VAR, VECM))):
            raise ValueError(
                f"{name} bootstrap requires a statistical, VAR, VECM or Recursive model"
            )


def bootstrap(n: int = 500, seed: int = 0) -> Bootstrap:
    """Estimate forecast quantiles from n simulated paths.

    Parameters
    ----------
    n
        Number of simulated paths.
    seed
        Random seed for reproducible simulations.

    Returns
    -------
    Uncertainty
        An interval method for a forecaster.
    """
    return Bootstrap(n=n, seed=seed)
