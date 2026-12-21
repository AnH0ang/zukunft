"""Stochastic pooling and redistribution of a shared core."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from ._base import Neural, _Shape
from ._space import _settings

if TYPE_CHECKING:
    from torch import nn


@dataclass(frozen=True, kw_only=True)
class SOFTS(Neural):
    """Stochastic pooling and redistribution of a shared core.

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
    SOFTS
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.SOFTS(context=24, max_updates=10)
    """

    multivariate: ClassVar[bool] = True
    core_size: int = 16

    def _build(self, shape: _Shape) -> nn.Module:
        from ._networks.mixer import _Mixer

        return _Mixer(self, shape, core_size=self.core_size)


def softs(trial: Any) -> SOFTS:
    """Search context, width, dropout and learning rate for SOFTS.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    SOFTS
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = softs(trial)
    ...     assert type(model).__name__ == "SOFTS"
    """
    return SOFTS(**_settings(trial))
