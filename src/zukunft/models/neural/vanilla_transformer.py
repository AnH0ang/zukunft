"""Self-attention over time with positional embeddings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ._base import Neural, _Shape
from ._space import _settings

if TYPE_CHECKING:
    from torch import nn


@dataclass(frozen=True, kw_only=True)
class VanillaTransformer(Neural):
    """Self-attention over time with positional embeddings.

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

    Returns
    -------
    VanillaTransformer
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.VanillaTransformer(context=24, max_updates=10)
    """

    n_heads: int = 4

    def _build(self, shape: _Shape) -> nn.Module:
        from ._networks.attention import _Attention

        return _Attention(self, shape, mode="standard")


def vanillatransformer(trial: Any) -> VanillaTransformer:
    """Search context, width, dropout and learning rate for VanillaTransformer.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    VanillaTransformer
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = vanillatransformer(trial)
    ...     assert type(model).__name__ == "VanillaTransformer"
    """
    return VanillaTransformer(**_settings(trial))
