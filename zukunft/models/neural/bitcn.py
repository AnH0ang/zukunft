"""Forward and backward temporal convolution stacks."""

from __future__ import annotations

from typing import TYPE_CHECKING

from attrs import frozen

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from optuna.trial import BaseTrial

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
        import torch
        from torch import Tensor, nn
        from torch.nn import functional as F

        from .network import Network

        h, d = shape.horizon, shape.outputs

        class BiTCNNetwork(Network):
            def __init__(self, m: BiTCN):
                super().__init__(shape)
                w = m.hidden_size
                self.embed = nn.Conv1d(1, w, 1)
                self.out = nn.Linear(2 * w, h * d)
                self.stack = nn.ModuleList(
                    nn.Conv1d(w, w, m.kernel_size, dilation=2**i) for i in range(m.n_layers)
                )
                self.backward_stack = nn.ModuleList(
                    nn.Conv1d(w, w, m.kernel_size, dilation=2**i) for i in range(m.n_layers)
                )

            def forward(
                self, x: Tensor, mask: Tensor | None = None, cov: Tensor | None = None
            ) -> Tensor:
                b, s, c = x.shape
                seq = self.embed(x.reshape(b * s, 1, c))
                states = []
                for values, stack in ((seq, self.stack), (seq.flip(-1), self.backward_stack)):
                    for layer in stack:
                        assert isinstance(layer, nn.Conv1d)
                        pad = (layer.kernel_size[0] - 1) * layer.dilation[0]
                        values = values + F.gelu(layer(F.pad(values, (pad, 0))))
                    states.append(values[:, :, -1])
                return self.out(torch.cat(states, -1)).reshape(b, s, h, d)

        return BiTCNNetwork(self)


def bitcn(trial: BaseTrial) -> BiTCN:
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
    ...     params = {'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001}
    ...     model = bitcn(FixedTrial(params))
    ...     assert type(model).__name__ == "BiTCN"
    """
    return BiTCN(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
