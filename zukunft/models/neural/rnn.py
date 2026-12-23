"""Elman recurrent encoder."""

from __future__ import annotations

from typing import TYPE_CHECKING

from attrs import frozen

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from optuna.trial import BaseTrial

    from .network import Network


@frozen(kw_only=True)
class RNN(Neural):
    """Encode a window with an Elman recurrent network.

    The network reads the history in time order. At each step it combines the current
    input and previous hidden state through a learned linear transformation and a
    hyperbolic tangent. A linear layer maps the final hidden state to the full
    forecast horizon.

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

    References
    ----------
    [Jeffrey L. Elman (1990). "Finding Structure in
    Time"](https://doi.org/10.1207/s15516709cog1402_1).
    """

    def build_network(self, shape: NetworkShape) -> Network:
        """Build a recurrent encoder with a linear readout of its final state."""
        from torch import Tensor, nn

        from .network import Network

        h, d = shape.horizon, shape.outputs

        class RNNNetwork(Network):
            def __init__(self, m: RNN):
                super().__init__(shape)
                w = m.hidden_size
                self.out = nn.Linear(w, h * d)
                self.rnn = nn.RNN(
                    1, w, m.n_layers, batch_first=True, dropout=m.dropout if m.n_layers > 1 else 0.0
                )

            def forward(
                self, x: Tensor, mask: Tensor | None = None, cov: Tensor | None = None
            ) -> Tensor:
                batch, series, context = x.shape
                sequence = x.reshape(-1, context, 1)
                last = self.rnn(sequence)[0][:, -1]
                return self.out(last).reshape(batch, series, h, d)

        return RNNNetwork(self)


def rnn(trial: BaseTrial) -> RNN:
    """Search context, width, dropout and learning rate for RNN.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    RNN
        A neural model specification with the trial's sampled settings.
    """
    return RNN(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
