"""Hierarchical interpolation with multiresolution residual stacks."""

from __future__ import annotations

from typing import TYPE_CHECKING

from attrs import converters, field, frozen

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from optuna.trial import BaseTrial

    from .network import Network


@frozen(kw_only=True)
class NHITS(Neural):
    """Combine forecasts at several resolutions by linear interpolation.

    Each block uses max pooling to summarize the remaining history. It reconstructs
    that history and predicts values at selected points in the forecast horizon. The
    next block receives the reconstruction errors. The model interpolates each block’s
    predictions over the full horizon and adds them to the last input value.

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
    pool_sizes
        Pooling widths from coarse to fine. Use one for the original resolution.
    downsample
        Horizon reduction factors before interpolation. Defaults to successive
        powers of two ending at one.
    series_batch_size
        Number of series per minibatch before sampling windows.
    num_lr_decays
        Number of evenly spaced learning rate halvings over max_updates.

    Returns
    -------
    NHITS
        Network specification for a Forecaster.

    References
    ----------
    [Cristian Challu et al. (2022). "N-HiTS: Neural Hierarchical Interpolation for Time Series
    Forecasting"](https://arxiv.org/abs/2201.12886).
    """

    pool_sizes: tuple[int, ...] = field(default=(2, 2, 1), converter=tuple)
    downsample: tuple[int, ...] | None = field(default=None, converter=converters.optional(tuple))
    hidden_size: int = 512
    n_layers: int = 3
    scaler: str | None = None
    num_lr_decays: int = 3
    _sample_windows = True

    def __attrs_post_init__(self) -> None:
        """Validate the pooling widths and the corresponding horizon reductions."""
        super().__attrs_post_init__()
        if not self.pool_sizes or min(self.pool_sizes) < 1:
            raise ValueError("pool_sizes must be non-empty with positive widths")
        if self.downsample is not None and (
            len(self.pool_sizes) != len(self.downsample) or min(self.downsample) < 1
        ):
            raise ValueError("downsample must specify a positive factor per pooling width")

    def build_network(self, shape: NetworkShape) -> Network:
        """Build interpolation blocks at the configured pooling resolutions."""
        import math

        import torch
        from torch import Tensor, nn
        from torch.nn import functional as F

        from .network import Network

        c, h, d, _, _ = shape

        class Block(nn.Module):
            def __init__(self, m: NHITS, pool: int, factor: int):
                super().__init__()
                self.pool = pool
                n_out = c + max(h // factor, 1) * d
                width = m.hidden_size
                layers: list[nn.Module] = [nn.Linear(math.ceil(c / pool), width)]
                for _ in range(m.n_layers):
                    layers.extend((nn.Linear(width, width), nn.ReLU(), nn.Dropout(m.dropout)))
                self.layers = nn.Sequential(*layers, nn.Linear(width, n_out))

            def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
                pooled = F.max_pool1d(x[:, None], self.pool, ceil_mode=True).squeeze(1)
                theta = self.layers(pooled)
                knots = theta[:, c:].reshape(len(x), d, -1)
                forecast = F.interpolate(
                    knots, size=h, mode="linear", align_corners=False
                ).transpose(1, 2)
                return theta[:, :c], forecast

        class NHITSNetwork(Network):
            def __init__(self, m: NHITS):
                super().__init__(shape)
                factors = m.downsample or tuple(2**i for i in reversed(range(len(m.pool_sizes))))
                self.blocks = nn.ModuleList(
                    Block(m, pool, factor)
                    for pool, factor in zip(m.pool_sizes, factors, strict=True)
                )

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

        return NHITSNetwork(self)


def nhits(trial: BaseTrial) -> NHITS:
    """Search context, width, dropout and learning rate for NHITS.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    NHITS
        A neural model specification with the trial's sampled settings.
    """
    return NHITS(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
