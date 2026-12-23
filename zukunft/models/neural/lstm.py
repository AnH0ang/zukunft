"""Long short-term memory encoder."""

from __future__ import annotations

from typing import TYPE_CHECKING

from attrs import frozen

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from optuna.trial import BaseTrial

    from .network import Network


@frozen(kw_only=True)
class LSTM(Neural):
    """Encode the history with long short-term memory cells.

    As the network reads the window, input and forget gates control which new values
    to store and which past values to retain. An output gate controls how much of that
    memory enters the hidden state. A linear layer predicts every forecast step from
    the final hidden state.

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
    LSTM
        Network specification for a Forecaster.

    References
    ----------
    [Sepp Hochreiter and Jürgen Schmidhuber (1997). "Long Short-Term
    Memory"](https://doi.org/10.1162/neco.1997.9.8.1735).
    """

    def build_network(self, shape: NetworkShape) -> Network:
        """Build an LSTM encoder with a direct readout for all forecast steps."""
        from torch import Tensor, nn

        from .network import Network

        h, d = shape.horizon, shape.outputs

        class LSTMNetwork(Network):
            def __init__(self, m: LSTM):
                super().__init__(shape)
                w = m.hidden_size
                self.out = nn.Linear(w, h * d)
                self.rnn = nn.LSTM(
                    1, w, m.n_layers, batch_first=True, dropout=m.dropout if m.n_layers > 1 else 0.0
                )

            def forward(
                self, x: Tensor, mask: Tensor | None = None, cov: Tensor | None = None
            ) -> Tensor:
                batch, series, context = x.shape
                sequence = x.reshape(-1, context, 1)
                last = self.rnn(sequence)[0][:, -1]
                return self.out(last).reshape(batch, series, h, d)

        return LSTMNetwork(self)


def lstm(trial: BaseTrial) -> LSTM:
    """Search context, width, dropout and learning rate for LSTM.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    LSTM
        A neural model specification with the trial's sampled settings.
    """
    return LSTM(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
