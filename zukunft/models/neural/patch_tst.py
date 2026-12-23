"""Channel-independent attention on temporal patches."""

from __future__ import annotations

from math import gcd
from typing import TYPE_CHECKING, ClassVar

from attrs import Converter, field, frozen, validators

from .base import NetworkShape, Neural, validate_heads

if TYPE_CHECKING:
    from optuna.trial import BaseTrial

    from .network import Network


def _heads(value: int | None, model: Neural) -> int:
    """Default to the largest power of two up to 16 that divides the hidden width."""
    return gcd(16, model.hidden_size) if value is None else value


@frozen(kw_only=True)
class PatchTST(Neural):
    """Apply self-attention to patches of each series independently.

    The model centers each window on its last value, scales it by its standard
    deviation and splits it into fixed-length patches. A shared Transformer encodes
    the patches with learned position embeddings. A linear layer predicts the horizon
    from all patches, then the model restores the original scale.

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
    patch_len
        Number of observations in a patch.
    stride
        Spacing of successive patches.
    series_batch_size
        Number of series per minibatch before sampling windows.
    num_lr_decays
        Number of evenly spaced learning rate halvings over max_updates.
    linear_hidden_size
        Width of the feed-forward sublayer in each attention block.

    Returns
    -------
    PatchTST
        Network specification for a Forecaster.

    References
    ----------
    [Yuqi Nie et al. (2022). "A Time Series is Worth 64 Words: Long-term Forecasting with
    Transformers"](https://arxiv.org/abs/2211.14730).
    """

    covariates: ClassVar[bool] = False
    hidden_size: int = 128
    n_heads: int = field(
        default=None, converter=Converter(_heads, takes_self=True), validator=validate_heads
    )
    patch_len: int = field(default=16, validator=validators.gt(0))
    stride: int = field(default=8, validator=validators.gt(0))
    linear_hidden_size: int = field(default=256, validator=validators.gt(0))
    n_layers: int = 3
    learning_rate: float = 1e-4
    dropout: float = 0.2
    scaler: str | None = None
    _sample_windows = True

    def build_network(self, shape: NetworkShape) -> Network:
        """Build a transformer over overlapping patches of each series."""
        import torch
        from torch import Tensor, nn
        from torch.nn import functional as F

        from .network import Network

        c, h, d, _, _ = shape

        class PatchLayer(nn.Module):
            def __init__(self, m: PatchTST):
                super().__init__()
                w = m.hidden_size
                self.heads = m.n_heads
                self.maps = nn.ModuleList(nn.Linear(w, w) for _ in range(3))
                self.factor = nn.Parameter(
                    torch.tensor((w // self.heads) ** -0.5), requires_grad=False
                )
                self.project = nn.Sequential(nn.Linear(w, w), nn.Dropout(m.dropout))
                self.dropout = nn.Dropout(m.dropout)
                self.after_attention = nn.BatchNorm1d(w)
                self.feed_forward = nn.Sequential(
                    nn.Linear(w, m.linear_hidden_size),
                    nn.GELU(),
                    nn.Dropout(m.dropout),
                    nn.Linear(m.linear_hidden_size, w),
                )
                self.after_ff = nn.BatchNorm1d(w)

            def forward(self, x: Tensor, previous: Tensor | None) -> tuple[Tensor, Tensor]:
                q, k, v = (f(x).unflatten(-1, (self.heads, -1)).transpose(1, 2) for f in self.maps)
                logits = (q @ k.transpose(-1, -2)) * self.factor
                if previous is not None:
                    logits = logits + previous
                attended = (logits.softmax(-1) @ v).transpose(1, 2).reshape_as(x)
                x = x + self.dropout(self.project(attended))
                x = self.after_attention(x.transpose(1, 2)).transpose(1, 2)
                x = x + self.dropout(self.feed_forward(x))
                return self.after_ff(x.transpose(1, 2)).transpose(1, 2), logits

        class PatchEncoder(Network):
            """Normalize each series, encode overlapping patches and restore the original scale."""

            def __init__(self, m: PatchTST):
                super().__init__(shape)
                self.patch = min(c + m.stride, m.patch_len)
                self.step = m.stride
                count = (c - self.patch) // self.step + 2
                w = m.hidden_size
                self.project = nn.Linear(self.patch, w)
                self.position = nn.Parameter(torch.empty(count, w).uniform_(-0.02, 0.02))
                self.dropout = nn.Dropout(m.dropout)
                self.layers = nn.ModuleList(PatchLayer(m) for _ in range(m.n_layers))
                self.readout = nn.Linear(w * count, h * d)

            def forward(
                self, x: Tensor, mask: Tensor | None = None, cov: Tensor | None = None
            ) -> Tensor:
                level = x[..., -1:]
                scale = (x.var(dim=-1, correction=0, keepdim=True) + 1e-5).sqrt().detach()
                z = F.pad((x - level) / scale, (0, self.step), mode="replicate")
                patches = z.unfold(-1, self.patch, self.step)
                tokens = self.dropout(self.project(patches).flatten(0, 1) + self.position)
                scores = None
                for layer in self.layers:
                    tokens, scores = layer(tokens, scores)
                encoded = tokens.transpose(1, 2).flatten(1).unflatten(0, x.shape[:2])
                y = self.readout(encoded) * scale + level
                return y.unflatten(-1, (self.h, self.d))

        return PatchEncoder(self)


def patchtst(trial: BaseTrial) -> PatchTST:
    """Search context, width, dropout and learning rate for PatchTST.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    PatchTST
        A neural model specification with the trial's sampled settings.
    """
    return PatchTST(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
