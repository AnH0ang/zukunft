"""Dilated causal convolutions with residual connections."""

from __future__ import annotations

from typing import TYPE_CHECKING

from attrs import frozen

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from optuna.trial import BaseTrial

    from .network import Network


@frozen(kw_only=True)
class TCN(Neural):
    """Forecast from a stack of dilated causal convolutions.

    Each convolution uses only the current and earlier time steps and adds its output
    to the input sequence. The spacing between filter taps doubles at each layer so
    deeper layers can use more distant observations. A linear layer converts the final
    time step’s features into a forecast.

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
    TCN
        Network specification for a Forecaster.

    References
    ----------
    [Shaojie Bai et al. (2018). "An Empirical Evaluation of Generic Convolutional and
    Recurrent Networks for Sequence Modeling"](https://arxiv.org/abs/1803.01271).
    """

    kernel_size: int = 3

    def build_network(self, shape: NetworkShape) -> Network:
        """Build a stack of causal convolutions with increasing dilation."""
        from torch import Tensor, nn
        from torch.nn import functional as F

        from .network import Network

        h, d = shape.horizon, shape.outputs

        class TCNNetwork(Network):
            def __init__(self, m: TCN):
                super().__init__(shape)
                w = m.hidden_size
                self.embed = nn.Conv1d(1, w, 1)
                self.out = nn.Linear(w, h * d)
                self.stack = nn.ModuleList(
                    nn.Conv1d(w, w, m.kernel_size, dilation=2**i) for i in range(m.n_layers)
                )

            def forward(
                self, x: Tensor, mask: Tensor | None = None, cov: Tensor | None = None
            ) -> Tensor:
                b, s, c = x.shape
                seq = self.embed(x.reshape(b * s, 1, c))
                for layer in self.stack:
                    assert isinstance(layer, nn.Conv1d)
                    pad = (layer.kernel_size[0] - 1) * layer.dilation[0]
                    seq = seq + F.gelu(layer(F.pad(seq, (pad, 0))))
                return self.out(seq[:, :, -1]).reshape(b, s, h, d)

        return TCNNetwork(self)


def tcn(trial: BaseTrial) -> TCN:
    """Search context, width, dropout and learning rate for TCN.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    TCN
        A neural model specification with the trial's sampled settings.
    """
    return TCN(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
