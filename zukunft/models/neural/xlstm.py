"""Stabilized exponential-gate recurrent memory."""

from __future__ import annotations

from typing import TYPE_CHECKING

from attrs import frozen

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from optuna.trial import BaseTrial

    from .network import Network


@frozen(kw_only=True)
class xLSTM(Neural):
    """Stabilized exponential-gate recurrent memory.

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
    xLSTM
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.xLSTM(context=24, max_updates=10)
    """

    def build_network(self, shape: NetworkShape) -> Network:
        """Build an LSTM with exponential gates and a running normalizer."""
        import torch
        from torch import Tensor, nn

        from .network import Network

        h, d = shape.horizon, shape.outputs

        class xLSTMNetwork(Network):
            def __init__(self, m: xLSTM):
                super().__init__(shape)
                w = m.hidden_size
                self.out = nn.Linear(w, h * d)
                self.gates = nn.Linear(w + 1, 4 * w)

            def forward(
                self, x: Tensor, mask: Tensor | None = None, cov: Tensor | None = None
            ) -> Tensor:
                b, s, c = x.shape
                seq = x.reshape(-1, c, 1)
                last = seq.new_zeros(b * s, self.out.in_features)
                cell = normalizer = scale = last
                for value in seq.unbind(1):
                    i, f, z, o = self.gates(torch.cat([value, last], -1)).chunk(4, -1)
                    new_scale = torch.maximum(f + scale, i)
                    forget = (f + scale - new_scale).exp()
                    write = (i - new_scale).exp()
                    cell = forget * cell + write * z.tanh()
                    normalizer = forget * normalizer + write
                    last = o.sigmoid() * cell / normalizer.clamp_min(1e-6)
                    scale = new_scale
                return self.out(last).reshape(b, s, h, d)

        return xLSTMNetwork(self)


def xlstm(trial: BaseTrial) -> xLSTM:
    """Search context, width, dropout and learning rate for xLSTM.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    xLSTM
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     params = {'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001}
    ...     model = xlstm(FixedTrial(params))
    ...     assert type(model).__name__ == "xLSTM"
    """
    return xLSTM(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
