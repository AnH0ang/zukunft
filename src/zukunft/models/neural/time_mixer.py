"""Mix trend and seasonal signals at multiple temporal resolutions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from ._base import Neural, _Shape
from ._space import _settings

if TYPE_CHECKING:
    from torch import nn


@dataclass(frozen=True, kw_only=True)
class TimeMixer(Neural):
    """Mix trend and seasonal signals at multiple temporal resolutions.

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
    scales
        Number of temporal resolutions separated by powers of two.

    Returns
    -------
    TimeMixer
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.TimeMixer(context=24, max_updates=10)
    """

    multivariate: ClassVar[bool] = True
    scales: int = 3

    def _build(self, shape: _Shape) -> nn.Module:
        from ._networks.mixer import _Mixer

        return _Mixer(self, shape, scales=self.scales)


def timemixer(trial: Any) -> TimeMixer:
    """Search context, width, dropout and learning rate for TimeMixer.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    TimeMixer
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = timemixer(trial)
    ...     assert type(model).__name__ == "TimeMixer"
    """
    return TimeMixer(**_settings(trial))
