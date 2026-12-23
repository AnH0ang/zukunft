"""Sparse query attention with temporal distillation."""

from __future__ import annotations

from typing import TYPE_CHECKING

from attrs import field, frozen

from .base import NetworkShape, Neural, validate_heads

if TYPE_CHECKING:
    from optuna.trial import BaseTrial

    from .network import Network


@frozen(kw_only=True)
class Informer(Neural):
    """Select informative time steps before applying self-attention.

    This adaptation scores each time step by the gap between its highest and average
    similarity to a sample of time steps. A Transformer encodes the highest-scoring
    steps in time order. Max pooling followed by averaging summarizes them for a
    direct forecast.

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

    Returns
    -------
    Informer
        Network specification for a Forecaster.

    References
    ----------
    [Haoyi Zhou et al. (2020). "Informer: Beyond Efficient Transformer for Long Sequence
    Time-Series Forecasting"](https://arxiv.org/abs/2012.07436).
    """

    n_heads: int = field(default=4, validator=validate_heads)

    def build_network(self, shape: NetworkShape) -> Network:
        """Build a transformer that selects time steps by their attention scores."""
        import math

        import torch
        from torch import Tensor, nn
        from torch.nn import functional as F

        from .network import Network

        c, h, d, _, _ = shape

        class InformerNetwork(Network):
            def __init__(self, m: Informer):
                super().__init__(shape)
                w = m.hidden_size
                self.embed = nn.Linear(1, w)
                self.pos = nn.Parameter(torch.randn(1, c + 1, w) * 0.02)
                layer = nn.TransformerEncoderLayer(
                    w, m.n_heads, 4 * w, m.dropout, batch_first=True, activation="gelu"
                )
                self.encoder = nn.TransformerEncoder(layer, m.n_layers, enable_nested_tensor=False)
                self.out = nn.Linear(w, h * d)

            def forward(
                self, x: Tensor, mask: Tensor | None = None, cov: Tensor | None = None
            ) -> Tensor:
                b, s, c = x.shape
                tokens = self.embed(x.reshape(b * s, c, 1)) + self.pos[:, :c]
                count = min(c, max(2, math.ceil(math.log(c + 1)) * 2))
                sample = tokens[:, :: max(1, c // count)]
                scores = tokens @ sample.transpose(-1, -2)
                salient = (scores.amax(-1) - scores.mean(-1)).topk(count, 1).indices.sort(1).values
                sparse = tokens.gather(1, salient[..., None].expand(-1, -1, tokens.shape[-1]))
                state = self.encoder(sparse)
                out = F.max_pool1d(state.transpose(1, 2), 2, ceil_mode=True).mean(-1)
                return self.out(out).reshape(b, s, h, d)

        return InformerNetwork(self)


def informer(trial: BaseTrial) -> Informer:
    """Search context, width, dropout and learning rate for Informer.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    Informer
        A neural model specification with the trial's sampled settings.
    """
    return Informer(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
