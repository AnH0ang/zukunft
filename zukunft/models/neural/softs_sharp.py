"""Core fusion with a sharpened stochastic pooling distribution."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from attrs import frozen

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from optuna.trial import BaseTrial

    from .network import Network


@frozen(kw_only=True)
class SOFTSSharp(Neural):
    """Core fusion with a sharpened stochastic pooling distribution.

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
    core_size
        Dimension of the representation shared across series.

    Returns
    -------
    SOFTSSharp
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.SOFTSSharp(context=24, max_updates=10)
    """

    multivariate: ClassVar[bool] = True
    core_size: int = 16

    def build_network(self, shape: NetworkShape) -> Network:
        """Build a shared core that doubles the logits before pooling across series."""
        import torch
        from torch import Tensor, nn

        from .network import Network

        c, h, d, _, _ = shape

        class SOFTSSharpNetwork(Network):
            def __init__(self, m: SOFTSSharp):
                super().__init__(shape)
                w = m.hidden_size
                self.head = nn.Linear(c, h * d)
                self.local = nn.Linear(c, w)
                self.to_core = nn.Sequential(
                    nn.Linear(w, w), nn.GELU(), nn.Dropout(m.dropout), nn.Linear(w, m.core_size)
                )
                size = w + m.core_size
                layers: list[nn.Module] = []
                for _ in range(m.n_layers):
                    layers.extend((nn.Linear(size, w), nn.GELU(), nn.Dropout(m.dropout)))
                    size = w
                self.fuse = nn.Sequential(*layers, nn.Linear(w, h * d))

            def forward(
                self, x: Tensor, mask: Tensor | None = None, cov: Tensor | None = None
            ) -> Tensor:
                state = self.local(x)
                core = self.to_core(state)
                p = (core * 2).softmax(1)
                if self.training:
                    ix = torch.multinomial(p.transpose(1, 2).reshape(-1, p.shape[1]), 1)
                    pooled = core.gather(1, ix.reshape(x.shape[0], 1, -1))
                else:
                    pooled = (core * p).sum(1, keepdim=True)
                return self.fuse(torch.cat([state, pooled.expand_as(core)], -1)).reshape(
                    *x.shape[:2], h, d
                )

        return SOFTSSharpNetwork(self)


def softssharp(trial: BaseTrial) -> SOFTSSharp:
    """Search context, width, dropout and learning rate for SOFTSSharp.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    SOFTSSharp
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     params = {'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001}
    ...     model = softssharp(FixedTrial(params))
    ...     assert type(model).__name__ == "SOFTSSharp"
    """
    return SOFTSSharp(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
