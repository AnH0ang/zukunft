"""Residual stacks with learned backcast and forecast bases."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from attrs import frozen

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from optuna.trial import BaseTrial

    from .network import Network


@frozen(kw_only=True)
class NBEATS(Neural):
    """Build a forecast by fitting successive blocks to the unexplained history.

    Each block reconstructs part of the window (the backcast) and predicts a
    contribution to the forecast. The next block sees the history left after
    subtracting the backcast. Blocks cycle through identity, polynomial trend and
    Fourier bases, and their forecasts add to the last observed value.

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
    n_blocks
        Residual blocks cycling through identity, quadratic and Fourier bases.
    series_batch_size
        Number of series per minibatch before sampling windows.
    num_lr_decays
        Number of evenly spaced learning rate halvings over max_updates.

    Returns
    -------
    NBEATS
        Network specification for a Forecaster.

    References
    ----------
    [Boris N. Oreshkin et al. (2019). "N-BEATS: Neural basis expansion analysis for
    interpretable time series forecasting"](https://arxiv.org/abs/1905.10437).
    """

    covariates: ClassVar[bool] = False
    n_blocks: int = 3
    hidden_size: int = 512
    n_layers: int = 3
    scaler: str | None = None
    num_lr_decays: int = 3
    _sample_windows = True

    def build_network(self, shape: NetworkShape) -> Network:
        """Build residual blocks that cycle through identity, trend and seasonal bases."""
        import numpy as np
        import torch
        from torch import Tensor, nn

        from .network import Network

        c, h, d, _, _ = shape

        class Block(nn.Module):
            def __init__(self, m: NBEATS, kind: str):
                super().__init__()
                self.kind = kind
                if kind == "identity":
                    n_out = c + h * d
                else:
                    grids = []
                    for length, sign in ((c, -1), (h, 1)):
                        t = np.arange(length, dtype=np.float64)
                        if kind == "trend":
                            grid = (t[None] / length) ** np.arange(3)[:, None]
                        else:
                            frequencies = np.r_[0, np.arange(2, h) / 2]
                            phase = sign * 2 * np.pi * (t[None] / h) * frequencies[:, None]
                            grid = np.concatenate((np.cos(phase), np.sin(phase)))
                        grids.append(torch.as_tensor(grid, dtype=torch.float32))
                    self.backward_grid = nn.Parameter(grids[0], requires_grad=False)
                    self.forward_grid = nn.Parameter(grids[1], requires_grad=False)
                    n_out = len(self.backward_grid) * (1 + d)

                width = m.hidden_size
                layers: list[nn.Module] = [nn.Linear(c, width)]
                for _ in range(m.n_layers):
                    layers.extend((nn.Linear(width, width), nn.ReLU(), nn.Dropout(m.dropout)))
                self.layers = nn.Sequential(*layers, nn.Linear(width, n_out))

            def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
                theta = self.layers(x)
                if self.kind == "identity":
                    return theta[:, :c], theta[:, c:].reshape(-1, h, d)
                p = len(self.backward_grid)
                back = torch.einsum("bp,pt->bt", theta[:, :p], self.backward_grid)
                forecast = torch.einsum(
                    "bpd,pt->btd", theta[:, p:].reshape(-1, p, d), self.forward_grid
                )
                return back, forecast

        class NBEATSNetwork(Network):
            def __init__(self, m: NBEATS):
                super().__init__(shape)
                bases = ("identity", "trend", "seasonality")
                self.blocks = nn.ModuleList(Block(m, bases[i % 3]) for i in range(m.n_blocks))

            def forward(
                self, x: Tensor, mask: Tensor | None = None, cov: Tensor | None = None
            ) -> Tensor:
                b, s, _ = x.shape
                residual = x.flatten(0, 1).flip(-1)
                available = (
                    mask.flatten(0, 1).flip(-1) if mask is not None else torch.ones_like(residual)
                )
                total = residual[:, :1, None]
                for block in self.blocks:
                    back, forecast = block(residual)
                    residual = (residual - back) * available
                    total = total + forecast
                return total.unflatten(0, (b, s))

        return NBEATSNetwork(self)


def nbeats(trial: BaseTrial) -> NBEATS:
    """Search context, width, dropout and learning rate for NBEATS.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    NBEATS
        A neural model specification with the trial's sampled settings.
    """
    return NBEATS(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
