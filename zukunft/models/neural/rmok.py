"""Routing between nonlinear basis experts for each series."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from attrs import frozen

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from optuna.trial import BaseTrial

    from .network import Network


@frozen(kw_only=True)
class RMoK(Neural):
    """Blend three nonlinear forecasts with weights learned from each window.

    Three linear layers forecast each series using splines, Gaussian curves
    and sine waves, respectively. A softmax assigns weights to their forecasts
    based on the input window. This variant adds their weighted sum to a
    baseline computed from the same window using a SiLU activation.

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
    RMoK
        Network specification for a Forecaster.

    References
    ----------
    [Xiao Han et al. (2024). "Are KANs Effective for Multivariate Time Series
    Forecasting?"](https://arxiv.org/abs/2408.11306).
    """

    multivariate: ClassVar[bool] = True
    grid_size: int = 8

    def build_network(self, shape: NetworkShape) -> Network:
        """Build a mixture of spline, Gaussian and sinusoidal projections."""
        import torch
        from torch import Tensor, nn
        from torch.nn import functional as F

        from .network import Network

        c, h, d, _, _ = shape

        class RMoKNetwork(Network):
            grid: Tensor

            def __init__(self, m: RMoK):
                super().__init__(shape)
                self.register_buffer("grid", torch.linspace(-2, 2, m.grid_size))
                self.maps = nn.ModuleList(nn.Linear(c * m.grid_size, h * d) for _ in range(3))
                self.route = nn.Linear(c, len(self.maps))
                self.base = nn.Linear(c, h * d)

            def forward(
                self, x: Tensor, mask: Tensor | None = None, cov: Tensor | None = None
            ) -> Tensor:
                z = x.unsqueeze(-1) - self.grid
                spline = (1 - z.abs() * (len(self.grid) - 1) / 4).clamp_min(0)
                bases = [spline, (-z.square()).exp(), torch.sin(z)]
                output = self.base(F.silu(x))
                weights = self.route(x).softmax(-1)
                for i, layer in enumerate(self.maps):
                    output = output + weights[..., i : i + 1] * layer(bases[i].flatten(-2))
                return output.reshape(*x.shape[:-1], h, d)

        return RMoKNetwork(self)


def rmok(trial: BaseTrial) -> RMoK:
    """Search context, width, dropout and learning rate for RMoK.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    RMoK
        A neural model specification with the trial's sampled settings.
    """
    return RMoK(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
