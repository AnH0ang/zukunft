"""Residual dense encoder with a temporal decoder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ._base import Neural, _Shape
from ._space import _settings

if TYPE_CHECKING:
    from torch import nn


@dataclass(frozen=True, kw_only=True)
class TiDE(Neural):
    """Residual dense encoder with a temporal decoder.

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
    decoder_size
        Width of the representation at each future step.
    decoder_layers
        Depth of the dense decoder.
    temporal_decoder_size
        Width of the per-step prediction head.
    temporal_width
        Width of the projected temporal covariates.
    layernorm
        Whether to normalize each residual block.
    series_batch_size
        Number of series per minibatch before sampling windows.
    num_lr_decays
        Number of evenly spaced learning rate halvings over max_updates.

    Returns
    -------
    TiDE
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.TiDE(context=24, max_updates=10)
    """

    decoder_size: int = 32
    decoder_layers: int = 1
    temporal_decoder_size: int = 128
    temporal_width: int = 4
    layernorm: bool = True
    n_layers: int = 1
    dropout: float = 0.3
    _sample_windows = True

    def __post_init__(self) -> None:
        """Check decoder dimensions and temporal projection widths."""
        super().__post_init__()
        if (
            min(
                self.decoder_size,
                self.decoder_layers,
                self.temporal_decoder_size,
                self.temporal_width,
            )
            < 1
        ):
            raise ValueError("TiDE decoder and temporal dimensions must be positive")

    def _build(self, shape: _Shape) -> nn.Module:
        from ._networks.sequence import DenseTemporal

        return DenseTemporal(self, shape.context, shape.horizon, shape.outputs, shape.roles)


def tide(trial: Any) -> TiDE:
    """Search context, width, dropout and learning rate for TiDE.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    TiDE
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = tide(trial)
    ...     assert type(model).__name__ == "TiDE"
    """
    return TiDE(**_settings(trial))
