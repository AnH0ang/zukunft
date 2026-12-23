"""Graph spectral and temporal Fourier filtering."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from attrs import frozen

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from optuna.trial import BaseTrial

    from .network import Network


@frozen(kw_only=True)
class StemGNN(Neural):
    """Filter variation across series and over time using a learned graph.

    This variant removes a moving average from each series and learns links between
    series from their embeddings. It filters the residuals in the graph Laplacian’s
    eigenbasis and then in the temporal Fourier domain. The model transforms the
    results back and adds their forecast to a separate trend forecast.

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
    StemGNN
        Network specification for a Forecaster.

    References
    ----------
    [Defu Cao et al. (2021). "Spectral Temporal Graph Neural Network for Multivariate
    Time-series Forecasting"](https://arxiv.org/abs/2103.07719).
    """

    multivariate: ClassVar[bool] = True

    def build_network(self, shape: NetworkShape) -> Network:
        """Build a spectral filter over a learned graph of the series."""
        import math

        import torch
        from torch import Tensor, nn
        from torch.nn import functional as F

        from .network import Network

        c, h, d, s, _ = shape

        class StemGNNNetwork(Network):
            def __init__(self, m: StemGNN):
                super().__init__(shape)
                self.trend = nn.Linear(c, h * d)
                self.season = nn.Linear(c, h * d)
                self.nodes = nn.Parameter(torch.randn(s, m.hidden_size) / math.sqrt(m.hidden_size))
                self.graph_filter = nn.Linear(s, s)
                self.weight = nn.Parameter(torch.randn(c // 2 + 1, 2) * 0.1)

            def forward(
                self, x: Tensor, mask: Tensor | None = None, cov: Tensor | None = None
            ) -> Tensor:
                b, s, c = x.shape
                smooth = F.avg_pool1d(F.pad(x, (2, 2), mode="replicate"), 5, stride=1)
                residual = x - smooth
                adjacency = (self.nodes @ self.nodes.T).softmax(1)
                adjacency = (adjacency + adjacency.T) / 2
                laplacian = torch.diag(adjacency.sum(1)) - adjacency
                vectors = torch.linalg.eigh(laplacian).eigenvectors
                residual = self.graph_filter((vectors.T @ residual).transpose(1, 2)).transpose(1, 2)
                spectrum = torch.fft.rfft(residual, dim=-1)
                filtered = spectrum * torch.view_as_complex(self.weight)
                mixed = vectors @ torch.fft.irfft(filtered, n=c, dim=-1)
                return (self.trend(smooth) + self.season(mixed)).reshape(b, s, h, d)

        return StemGNNNetwork(self)


def stemgnn(trial: BaseTrial) -> StemGNN:
    """Search context, width, dropout and learning rate for StemGNN.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    StemGNN
        A neural model specification with the trial's sampled settings.
    """
    return StemGNN(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
