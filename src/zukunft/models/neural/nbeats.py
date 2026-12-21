"""Residual stacks with learned backcast and forecast bases."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from ._base import Neural, _Shape
from ._space import _settings

if TYPE_CHECKING:
    from torch import nn


@dataclass(frozen=True, kw_only=True)
class NBEATS(Neural):
    """Residual stacks with learned backcast and forecast bases.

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
    n_blocks
        Residual blocks cycling through identity, quadratic and Fourier bases.
    series_batch_size
        Number of series per minibatch before sampling windows.
    num_lr_decays
        Number of evenly spaced learning rate halvings over max_updates.

    Returns
    -------
    NBEATS
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.NBEATS(context=24, max_updates=10)
    """

    covariates: ClassVar[bool] = False
    n_blocks: int = 3
    hidden_size: int = 512
    n_layers: int = 3
    scaler: str | None = None
    num_lr_decays: int = 3
    _sample_windows = True

    def _build(self, shape: _Shape) -> nn.Module:
        from ._networks.basis import _Basis

        return _Basis(self, shape, blocks=self.n_blocks)


def nbeats(trial: Any) -> NBEATS:
    """Search context, width, dropout and learning rate for NBEATS.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    NBEATS
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = nbeats(trial)
    ...     assert type(model).__name__ == "NBEATS"
    """
    return NBEATS(**_settings(trial))
