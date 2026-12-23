"""Seasonal decomposition with lag autocorrelation mixing."""

from __future__ import annotations

from typing import TYPE_CHECKING

from attrs import frozen

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from optuna.trial import BaseTrial

    from .network import Network


@frozen(kw_only=True)
class Autoformer(Neural):
    """Forecast a trend and recurring patterns found by autocorrelation.

    A moving average separates the trend from the residual. This variant uses a
    Fourier transform to identify lags with high autocorrelation, then blends copies
    of the residual shifted by those lags. The forecast adds linear projections of the
    trend and the blended residual.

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
    kernel_size
        Number of time steps in each filter.

    Returns
    -------
    Autoformer
        Network specification for a Forecaster.

    References
    ----------
    [Haixu Wu et al. (2021). "Autoformer: Decomposition Transformers with Auto-Correlation for
    Long-Term Series Forecasting"](https://arxiv.org/abs/2106.13008).
    """

    kernel_size: int = 5

    def build_network(self, shape: NetworkShape) -> Network:
        """Build an encoder that combines residuals at high-autocorrelation lags."""
        import math

        import torch
        from torch import Tensor, nn
        from torch.nn import functional as F

        from .network import Network

        c, h, d, _, _ = shape

        class AutoformerNetwork(Network):
            def __init__(self, m: Autoformer):
                super().__init__(shape)
                self.trend = nn.Linear(c, h * d)
                self.season = nn.Linear(c, h * d)
                self.k = m.kernel_size

            def forward(
                self, x: Tensor, mask: Tensor | None = None, cov: Tensor | None = None
            ) -> Tensor:
                b, s, c = x.shape
                k = self.k
                smooth = F.avg_pool1d(
                    F.pad(x, ((k - 1) // 2, k // 2), mode="replicate"), k, stride=1
                )
                residual = x - smooth
                spectrum = torch.fft.rfft(residual, dim=-1)
                corr = torch.fft.irfft(spectrum.conj() * spectrum, n=c, dim=-1)
                values, indices = corr.topk(max(1, math.ceil(math.log(c + 1))), dim=-1)
                delays = (torch.arange(c, device=x.device) - indices[..., None]) % c
                rolled = residual.unsqueeze(-2).expand_as(delays).gather(-1, delays)
                mixed = (rolled * values.softmax(-1)[..., None]).sum(-2)
                return (self.trend(smooth) + self.season(mixed)).reshape(b, s, h, d)

        return AutoformerNetwork(self)


def autoformer(trial: BaseTrial) -> Autoformer:
    """Search context, width, dropout and learning rate for Autoformer.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    Autoformer
        A neural model specification with the trial's sampled settings.
    """
    return Autoformer(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
