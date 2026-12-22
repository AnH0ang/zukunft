"""Learned univariate spline maps on network edges."""

from __future__ import annotations

from typing import TYPE_CHECKING

from attrs import frozen

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from optuna.trial import BaseTrial

    from .network import Network


@frozen(kw_only=True)
class KAN(Neural):
    """Learned univariate spline maps on network edges.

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
    grid_size
        Number of nonlinear basis functions per input.

    Returns
    -------
    KAN
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.KAN(context=24, max_updates=10)
    """

    grid_size: int = 8

    def build_network(self, shape: NetworkShape) -> Network:
        """Build a spline projection with a nonlinear baseline."""
        import torch
        from torch import Tensor, nn
        from torch.nn import functional as F

        from .network import Network

        c, h, d, _, _ = shape

        class KANNetwork(Network):
            grid: Tensor

            def __init__(self, m: KAN):
                super().__init__(shape)
                self.register_buffer("grid", torch.linspace(-2, 2, m.grid_size))
                self.maps = nn.ModuleList([nn.Linear(c * m.grid_size, h * d)])
                self.route = nn.Linear(c, len(self.maps))
                self.base = nn.Linear(c, h * d)

            def forward(
                self, x: Tensor, mask: Tensor | None = None, cov: Tensor | None = None
            ) -> Tensor:
                z = x.unsqueeze(-1) - self.grid
                spline = (1 - z.abs() * (len(self.grid) - 1) / 4).clamp_min(0)
                output = self.base(F.silu(x))
                weights = self.route(x).softmax(-1)
                output = output + weights * self.maps[0](spline.flatten(-2))
                return output.reshape(*x.shape[:-1], h, d)

        return KANNetwork(self)


def kan(trial: BaseTrial) -> KAN:
    """Search context, width, dropout and learning rate for KAN.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    KAN
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     params = {'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001}
    ...     model = kan(FixedTrial(params))
    ...     assert type(model).__name__ == "KAN"
    """
    return KAN(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
