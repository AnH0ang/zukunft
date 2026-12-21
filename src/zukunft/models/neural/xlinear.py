"""Cross-series linear regression on smooth and residual components."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from ._base import Neural, _Shape
from ._space import _settings

if TYPE_CHECKING:
    from torch import nn


@dataclass(frozen=True, kw_only=True)
class XLinear(Neural):
    """Cross-series linear regression on smooth and residual components.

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
    XLinear
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.XLinear(context=24, max_updates=10)
    """

    multivariate: ClassVar[bool] = True

    def _build(self, shape: _Shape) -> nn.Module:
        from ._networks.dense import _Dense

        return _Dense(self, shape, mode="decomposed")


def xlinear(trial: Any) -> XLinear:
    """Search context, width, dropout and learning rate for XLinear.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    XLinear
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = xlinear(trial)
    ...     assert type(model).__name__ == "XLinear"
    """
    return XLinear(**_settings(trial))
