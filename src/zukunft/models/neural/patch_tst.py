"""Channel-independent attention on temporal patches."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from ._base import Neural, _Shape
from ._space import _settings

if TYPE_CHECKING:
    from torch import nn


@dataclass(frozen=True, kw_only=True)
class PatchTST(Neural):
    """Channel-independent attention on temporal patches.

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
    stride
        Spacing of successive patches.
    series_batch_size
        Number of series per minibatch before sampling windows.
    num_lr_decays
        Number of evenly spaced learning rate halvings over max_updates.
    linear_hidden_size
        Width of the feed-forward sublayer in each attention block.

    Returns
    -------
    PatchTST
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.PatchTST(context=24, max_updates=10)
    """

    covariates: ClassVar[bool] = False
    n_heads: int | None = None
    patch_len: int = 16
    stride: int = 8
    hidden_size: int = 128
    linear_hidden_size: int = 256
    n_layers: int = 3
    learning_rate: float = 1e-4
    dropout: float = 0.2
    scaler: str | None = None
    _sample_windows = True

    def __post_init__(self) -> None:
        """Choose a compatible head count and validate patch dimensions."""
        if self.n_heads is None:
            object.__setattr__(
                self, "n_heads", next(i for i in (16, 8, 4, 2, 1) if self.hidden_size % i == 0)
            )
        super().__post_init__()
        if min(self.patch_len, self.stride, self.linear_hidden_size) <= 0:
            raise ValueError("patch_len, stride and linear_hidden_size must be positive")

    def _build(self, shape: _Shape) -> nn.Module:
        from ._networks.patch import PatchEncoder

        return PatchEncoder(self, shape.context, shape.horizon, shape.outputs)


def patchtst(trial: Any) -> PatchTST:
    """Search context, width, dropout and learning rate for PatchTST.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    PatchTST
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = patchtst(trial)
    ...     assert type(model).__name__ == "PatchTST"
    """
    return PatchTST(**_settings(trial))
