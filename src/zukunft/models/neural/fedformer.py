"""Fourier mode mixing with trend decomposition."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ._base import Neural, _Shape
from ._space import _settings

if TYPE_CHECKING:
    from torch import nn


@dataclass(frozen=True, kw_only=True)
class FEDformer(Neural):
    """Fourier mode mixing with trend decomposition.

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
    modes
        Number of low-frequency Fourier modes to retain.

    Returns
    -------
    FEDformer
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.FEDformer(context=24, max_updates=10)
    """

    modes: int = 8

    def _build(self, shape: _Shape) -> nn.Module:
        from ._networks.spectral import _Spectral

        return _Spectral(self, shape, modes=self.modes)


def fedformer(trial: Any) -> FEDformer:
    """Search context, width, dropout and learning rate for FEDformer.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    FEDformer
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = fedformer(trial)
    ...     assert type(model).__name__ == "FEDformer"
    """
    return FEDformer(**_settings(trial))
