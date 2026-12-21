"""Routing between nonlinear basis experts for each series."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from attrs import frozen

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from .network import Network


@frozen(kw_only=True)
class RMoK(Neural):
    """Routing between nonlinear basis experts for each series.

    Parameters
    ----------
    context
        Number of previous time steps per window.
    loss
        Point, quantile or distribution training objective.
    scaler
        Per-window normalization method. Use None to retain input units.
    max_updates
        Maximum number of optimizer updates.
    batch_size
        Number of sampled windows per update.
    learning_rate
        Initial step size for Adam.
    grid_size
        Number of nonlinear basis functions per input.

    Returns
    -------
    RMoK
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.RMoK(context=24, max_updates=10)
    """

    multivariate: ClassVar[bool] = True
    grid_size: int = 8

    def build_network(self, shape: NetworkShape) -> Network:
        """Build a mixture of spline, Gaussian and sinusoidal projections."""
        import jax.numpy as jnp
        from flax import linen as nn
        from jax import Array

        from .network import Network

        spec = self

        class RMoKNetwork(Network):
            @nn.compact
            def __call__(
                self,
                x: Array,
                mask: Array | None = None,
                cov: Array | None = None,
                *,
                training: bool = False,
            ) -> Array:
                z = x[..., None] - jnp.linspace(-2, 2, spec.grid_size)
                spline = nn.relu(1 - jnp.abs(z) * (spec.grid_size - 1) / 4)
                bases = (spline, jnp.exp(-jnp.square(z)), jnp.sin(z))
                outputs = self.h * self.d
                result = nn.Dense(outputs)(nn.silu(x))
                weights = nn.softmax(nn.Dense(len(bases))(x), axis=-1)
                for i, basis in enumerate(bases):
                    mapped = nn.Dense(outputs)(basis.reshape(*x.shape[:2], -1))
                    result = result + weights[..., i : i + 1] * mapped
                return result.reshape(*x.shape[:2], self.h, self.d)

        return RMoKNetwork(shape)


def rmok(trial: Any) -> RMoK:
    """Search context, width, dropout and learning rate for RMoK.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    RMoK
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = rmok(trial)
    ...     assert type(model).__name__ == "RMoK"
    """
    return RMoK(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
