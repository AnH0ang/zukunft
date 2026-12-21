"""Autoregressive recurrent decoder with a probabilistic head."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ._base import Neural, _Shape
from ._space import _settings

if TYPE_CHECKING:
    from torch import nn


@dataclass(frozen=True, kw_only=True)
class DeepAR(Neural):
    """Autoregressive recurrent decoder with a probabilistic head.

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
    DeepAR
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.DeepAR(context=24, max_updates=10)
    """

    loss: str = "student_t"
    dropout: float = 0.1
    num_lr_decays: int = 3
    _sample_windows = True

    def _build(self, shape: _Shape) -> nn.Module:
        from ._networks.sequence import Autoregression

        return Autoregression(self, shape.horizon, shape.outputs, shape.roles)


def deepar(trial: Any) -> DeepAR:
    """Search context, width, dropout and learning rate for DeepAR.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    DeepAR
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = deepar(trial)
    ...     assert type(model).__name__ == "DeepAR"
    """
    return DeepAR(**_settings(trial))
