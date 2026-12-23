"""Fourier mode mixing with trend decomposition."""

from __future__ import annotations

from typing import TYPE_CHECKING

from attrs import frozen

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from optuna.trial import BaseTrial

    from .network import Network


@frozen(kw_only=True)
class FEDformer(Neural):
    """Filter the residual of a moving average in the frequency domain.

    This variant subtracts a five-step moving average and learns complex weights for
    the lowest Fourier frequencies of the residual. An inverse transform returns the
    filtered signal to the time domain. The forecast adds linear projections of the
    trend and the filtered signal.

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
    modes
        Number of low-frequency Fourier modes to retain.

    Returns
    -------
    FEDformer
        Network specification for a Forecaster.

    References
    ----------
    [Tian Zhou et al. (2022). "FEDformer: Frequency Enhanced Decomposed Transformer for
    Long-term Series Forecasting"](https://arxiv.org/abs/2201.12740).
    """

    modes: int = 8

    def build_network(self, shape: NetworkShape) -> Network:
        """Build a Fourier filter for the requested number of frequency modes."""
        import torch
        from torch import Tensor, nn
        from torch.nn import functional as F

        from .network import Network

        c, h, d, _, _ = shape

        class FEDformerNetwork(Network):
            def __init__(self, m: FEDformer):
                super().__init__(shape)
                self.trend = nn.Linear(c, h * d)
                self.season = nn.Linear(c, h * d)
                self.modes = min(m.modes, c // 2 + 1)
                self.weight = nn.Parameter(torch.randn(self.modes, 2) * 0.1)

            def forward(
                self, x: Tensor, mask: Tensor | None = None, cov: Tensor | None = None
            ) -> Tensor:
                b, s, c = x.shape
                smooth = F.avg_pool1d(F.pad(x, (2, 2), mode="replicate"), 5, stride=1)
                residual = x - smooth
                spectrum = torch.fft.rfft(residual, dim=-1)
                filtered = spectrum[..., : self.modes] * torch.view_as_complex(self.weight)
                mixed = torch.fft.irfft(filtered, n=c, dim=-1)
                return (self.trend(smooth) + self.season(mixed)).reshape(b, s, h, d)

        return FEDformerNetwork(self)


def fedformer(trial: BaseTrial) -> FEDformer:
    """Search context, width, dropout and learning rate for FEDformer.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    FEDformer
        A neural model specification with the trial's sampled settings.
    """
    return FEDformer(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
