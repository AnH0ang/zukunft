"""Linear mapping of last-value centered windows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from ._base import Neural, _Shape

if TYPE_CHECKING:
    from torch import nn


@dataclass(frozen=True, kw_only=True)
class NLinear(Neural):
    """Linear mapping of last-value centered windows.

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
    NLinear
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.NLinear(context=24, max_updates=10)
    """

    covariates: ClassVar[bool] = False

    def _build(self, shape: _Shape) -> nn.Module:
        from torch import Tensor, nn

        c, h, d, _, _ = shape

        class NLinearNetwork(nn.Module):
            def __init__(self, m: NLinear):
                super().__init__()
                self.readout = nn.Linear(c, h * d)

            def forward(self, x: Tensor) -> Tensor:
                base = x[..., -1:]
                return self.readout(x - base).reshape(*x.shape[:2], h, d) + base.unsqueeze(-1)

        return NLinearNetwork(self)


def nlinear(trial: Any) -> NLinear:
    """Search context, width, dropout and learning rate for NLinear.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    NLinear
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = nlinear(trial)
    ...     assert type(model).__name__ == "NLinear"
    """
    return NLinear(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
