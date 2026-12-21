"""Attention between temporal patches and exogenous series tokens."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from ._base import Neural, _Shape
from ._space import _settings

if TYPE_CHECKING:
    from torch import nn


@dataclass(frozen=True, kw_only=True)
class TimeXer(Neural):
    """Attention between temporal patches and exogenous series tokens.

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
    n_heads
        Number of attention heads. Must divide hidden_size.
    patch_len
        Number of observations in a patch.

    Returns
    -------
    TimeXer
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.TimeXer(context=24, max_updates=10)
    """

    multivariate: ClassVar[bool] = True
    n_heads: int = 4
    patch_len: int = 8

    def _build(self, shape: _Shape) -> nn.Module:
        from ._networks.attention import _Attention

        return _Attention(self, shape, mode="cross")


def timexer(trial: Any) -> TimeXer:
    """Search context, width, dropout and learning rate for TimeXer.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    TimeXer
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = timexer(trial)
    ...     assert type(model).__name__ == "TimeXer"
    """
    return TimeXer(**_settings(trial))
