"""Nonparametric neural distribution on past observations."""

from __future__ import annotations

from typing import TYPE_CHECKING

from attrs import frozen

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from optuna.trial import BaseTrial

    from .network import Network


@frozen(kw_only=True)
class DeepNPTS(Neural):
    """Nonparametric neural distribution on past observations.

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
    DeepNPTS
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.DeepNPTS(context=24, max_updates=10)
    """

    def build_network(self, shape: NetworkShape) -> Network:
        """Build a network that learns a weighted average of past values for each step."""
        from torch import Tensor, nn

        from .network import Network

        c, h, d, _, _ = shape

        class DeepNPTSNetwork(Network):
            def __init__(self, m: DeepNPTS):
                super().__init__(shape)
                size = c
                layers: list[nn.Module] = []
                for _ in range(m.n_layers):
                    layers.extend(
                        (nn.Linear(size, m.hidden_size), nn.GELU(), nn.Dropout(m.dropout))
                    )
                    size = m.hidden_size
                self.readout = nn.Sequential(*layers, nn.Linear(size, c * h * d))

            def forward(
                self, x: Tensor, mask: Tensor | None = None, cov: Tensor | None = None
            ) -> Tensor:
                weights = self.readout(x).view(*x.shape[:2], h, d, c).softmax(-1)
                return (weights * x[:, :, None, None, :]).sum(-1)

        return DeepNPTSNetwork(self)


def deepnpts(trial: BaseTrial) -> DeepNPTS:
    """Search context, width, dropout and learning rate for DeepNPTS.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    DeepNPTS
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     params = {'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001}
    ...     model = deepnpts(FixedTrial(params))
    ...     assert type(model).__name__ == "DeepNPTS"
    """
    return DeepNPTS(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
