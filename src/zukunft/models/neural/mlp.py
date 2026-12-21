"""Feed-forward model over flattened windows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ._base import Neural, _Shape
from ._space import _settings

if TYPE_CHECKING:
    from torch import nn


@dataclass(frozen=True, kw_only=True)
class MLP(Neural):
    """Feed-forward model over flattened windows.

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
    series_batch_size
        Number of series per minibatch before sampling windows.
    num_lr_decays
        Number of evenly spaced learning rate halvings over max_updates.

    Returns
    -------
    MLP
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.MLP(context=24, max_updates=10)
    """

    _sample_windows = True

    def _build(self, shape: _Shape) -> nn.Module:
        from ._networks.sequence import Perceptron

        return Perceptron(self, shape.context, shape.horizon, shape.outputs, shape.roles)


def mlp(trial: Any) -> MLP:
    """Search context, width, dropout and learning rate for MLP.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    MLP
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = mlp(trial)
    ...     assert type(model).__name__ == "MLP"
    """
    return MLP(**_settings(trial))
