"""Elman recurrent encoder."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from attrs import frozen

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from .network import Network


@frozen(kw_only=True)
class RNN(Neural):
    """Elman recurrent encoder.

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

    Returns
    -------
    RNN
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.RNN(context=24, max_updates=10)
    """

    def build_network(self, shape: NetworkShape) -> Network:
        """Build a recurrent encoder with a linear readout of its final state."""
        from flax import linen as nn
        from jax import Array

        from .network import Network
        from .recurrent import StackedRNN

        m = self

        class RNNNetwork(Network):
            @nn.compact
            def __call__(
                self,
                x: Array,
                mask: Array | None = None,
                cov: Array | None = None,
                *,
                training: bool = False,
            ) -> Array:
                rnn = StackedRNN(nn.SimpleCell, m.hidden_size, m.n_layers, m.dropout)
                sequence, _ = rnn(x[..., None], training=training)
                out = nn.Dense(self.h * self.d)(sequence[..., -1, :])
                return out.reshape(*x.shape[:2], self.h, self.d)

        return RNNNetwork(shape)


def rnn(trial: Any) -> RNN:
    """Search context, width, dropout and learning rate for RNN.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    RNN
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = rnn(trial)
    ...     assert type(model).__name__ == "RNN"
    """
    return RNN(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
