"""Gated recurrent encoder."""

from __future__ import annotations

from typing import TYPE_CHECKING

from attrs import frozen

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from optuna.trial import BaseTrial

    from .network import Network


@frozen(kw_only=True)
class GRU(Neural):
    """Summarize the history with gated recurrent units.

    At each step a reset gate controls how much past information enters the candidate
    state. An update gate blends that candidate with the previous state. The final
    state feeds a linear layer that predicts the entire horizon.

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
    GRU
        Network specification for a Forecaster.

    References
    ----------
    [Kyunghyun Cho et al. (2014). "Learning Phrase Representations using RNN Encoder-Decoder
    for Statistical Machine Translation"](https://arxiv.org/abs/1406.1078).
    """

    def build_network(self, shape: NetworkShape) -> Network:
        """Build a GRU encoder and project its final state over the horizon."""
        from torch import Tensor, nn

        from .network import Network

        h, d = shape.horizon, shape.outputs

        class GRUNetwork(Network):
            def __init__(self, m: GRU):
                super().__init__(shape)
                w = m.hidden_size
                self.out = nn.Linear(w, h * d)
                self.rnn = nn.GRU(
                    1, w, m.n_layers, batch_first=True, dropout=m.dropout if m.n_layers > 1 else 0.0
                )

            def forward(
                self, x: Tensor, mask: Tensor | None = None, cov: Tensor | None = None
            ) -> Tensor:
                batch, series, context = x.shape
                sequence = x.reshape(-1, context, 1)
                last = self.rnn(sequence)[0][:, -1]
                return self.out(last).reshape(batch, series, h, d)

        return GRUNetwork(self)


def gru(trial: BaseTrial) -> GRU:
    """Search context, width, dropout and learning rate for GRU.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    GRU
        A neural model specification with the trial's sampled settings.
    """
    return GRU(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
