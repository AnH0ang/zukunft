"""Stacked recurrent layers with exponentially spaced transitions."""

from __future__ import annotations

from typing import TYPE_CHECKING

from attrs import frozen

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from optuna.trial import BaseTrial

    from .network import Network


@frozen(kw_only=True)
class DilatedRNN(Neural):
    """Model short-term and long-term dependencies with dilated recurrent layers.

    The first gated recurrent layer reads consecutive observations. Each higher layer
    splits its input into interleaved sequences, increasing the gap between updates by
    a factor of `dilation`. The model restores time order after each layer and uses
    the final state to forecast all steps.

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

    References
    ----------
    [Shiyu Chang et al. (2017). "Dilated Recurrent Neural
    Networks"](https://arxiv.org/abs/1710.02224).
    """

    dilation: int = 2

    def build_network(self, shape: NetworkShape) -> Network:
        """Build a GRU stack with increasing gaps between observations."""
        from torch import Tensor, nn
        from torch.nn import functional as F

        from .network import Network

        h, d = shape.horizon, shape.outputs

        class DilatedRNNNetwork(Network):
            def __init__(self, m: DilatedRNN):
                super().__init__(shape)
                w = m.hidden_size
                self.out = nn.Linear(w, h * d)
                self.dilation = m.dilation
                self.cells = nn.ModuleList(
                    nn.GRU(1 if i == 0 else w, w, batch_first=True) for i in range(m.n_layers)
                )

            def forward(
                self, x: Tensor, mask: Tensor | None = None, cov: Tensor | None = None
            ) -> Tensor:
                b, s, c = x.shape
                seq = x.reshape(-1, c, 1)
                for j, rnn in enumerate(self.cells):
                    k = self.dilation**j
                    padded = F.pad(seq, (0, 0, 0, (-c) % k))
                    inputs = (
                        padded.reshape(b * s, -1, k, seq.size(-1))
                        .transpose(1, 2)
                        .reshape(b * s * k, -1, seq.size(-1))
                    )
                    state = rnn(inputs)[0]
                    seq = (
                        state.reshape(b * s, k, -1, state.size(-1))
                        .transpose(1, 2)
                        .reshape(b * s, -1, state.size(-1))[:, :c]
                    )
                last = seq[:, -1]
                return self.out(last).reshape(b, s, h, d)

        return DilatedRNNNetwork(self)


def dilatedrnn(trial: BaseTrial) -> DilatedRNN:
    """Search context, width, dropout and learning rate for DilatedRNN.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    DilatedRNN
        A neural model specification with the trial's sampled settings.
    """
    return DilatedRNN(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
