"""Stacked recurrent layers with exponentially spaced transitions."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from attrs import frozen

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from .network import Network


@frozen(kw_only=True)
class DilatedRNN(Neural):
    """Stacked recurrent layers with exponentially spaced transitions.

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
    dilation
        Base for the exponentially increasing spacing between recurrent inputs.

    Returns
    -------
    DilatedRNN
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.DilatedRNN(context=24, max_updates=10)
    """

    dilation: int = 2

    def build_network(self, shape: NetworkShape) -> Network:
        """Build a GRU stack with increasing gaps between observations."""
        import jax.numpy as jnp
        from flax import linen as nn
        from jax import Array

        from .network import Network

        m = self

        class DilatedRNNNetwork(Network):
            @nn.compact
            def __call__(
                self,
                x: Array,
                mask: Array | None = None,
                cov: Array | None = None,
                *,
                training: bool = False,
            ) -> Array:
                b, s, c = x.shape
                sequence = x[..., None]
                for i in range(m.n_layers):
                    # Process each phase of the dilation as a separate sequence.
                    k = m.dilation**i
                    padded = jnp.pad(sequence, ((0, 0), (0, 0), (0, -c % k), (0, 0)))
                    phases = padded.reshape(b, s, -1, k, sequence.shape[-1]).swapaxes(2, 3)
                    _, states = nn.RNN(nn.GRUCell(m.hidden_size), return_carry=True)(phases)
                    sequence = states.swapaxes(2, 3).reshape(b, s, -1, m.hidden_size)[:, :, :c]
                out = nn.Dense(self.h * self.d)(sequence[..., -1, :])
                return out.reshape(b, s, self.h, self.d)

        return DilatedRNNNetwork(shape)


def dilatedrnn(trial: Any) -> DilatedRNN:
    """Search context, width, dropout and learning rate for DilatedRNN.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    DilatedRNN
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = dilatedrnn(trial)
    ...     assert type(model).__name__ == "DilatedRNN"
    """
    return DilatedRNN(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
