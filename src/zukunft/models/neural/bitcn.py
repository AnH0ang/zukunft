"""Forward and backward temporal convolution stacks."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from attrs import frozen

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from .network import Network


@frozen(kw_only=True)
class BiTCN(Neural):
    """Forward and backward temporal convolution stacks.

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
    kernel_size
        Number of time steps in each filter.

    Returns
    -------
    BiTCN
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.BiTCN(context=24, max_updates=10)
    """

    kernel_size: int = 3

    def build_network(self, shape: NetworkShape) -> Network:
        """Build two causal convolution stacks for opposite time directions."""
        import jax.numpy as jnp
        from flax import linen as nn
        from jax import Array

        from .network import Network
        from .tcn import _causal_stack

        m = self

        class BiTCNNetwork(Network):
            @nn.compact
            def __call__(
                self,
                x: Array,
                mask: Array | None = None,
                cov: Array | None = None,
                *,
                training: bool = False,
            ) -> Array:
                sequence = nn.Conv(m.hidden_size, (1,))(x[..., None])
                forward = _causal_stack(sequence, m.kernel_size, m.n_layers)
                backward = _causal_stack(sequence[..., ::-1, :], m.kernel_size, m.n_layers)
                out = nn.Dense(self.h * self.d)(jnp.concatenate((forward, backward), axis=-1))
                return out.reshape(*x.shape[:2], self.h, self.d)

        return BiTCNNetwork(shape)


def bitcn(trial: Any) -> BiTCN:
    """Search context, width, dropout and learning rate for BiTCN.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    BiTCN
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = bitcn(trial)
    ...     assert type(model).__name__ == "BiTCN"
    """
    return BiTCN(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
