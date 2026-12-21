"""Channel-independent attention on temporal patches."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from .network import Network


@dataclass(frozen=True, kw_only=True)
class PatchTST(Neural):
    """Channel-independent attention on temporal patches.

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

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.PatchTST(context=24, max_updates=10)
    """

    covariates: ClassVar[bool] = False
    n_heads: int | None = None
    patch_len: int = 16
    stride: int = 8
    hidden_size: int = 128
    linear_hidden_size: int = 256
    n_layers: int = 3
    learning_rate: float = 1e-4
    dropout: float = 0.2
    scaler: str | None = None
    _sample_windows = True

    def __post_init__(self) -> None:
        """Choose a compatible head count and validate patch dimensions."""
        if self.n_heads is None:
            object.__setattr__(
                self, "n_heads", next(i for i in (16, 8, 4, 2, 1) if self.hidden_size % i == 0)
            )
        super().__post_init__()
        if self.n_heads is None or self.n_heads < 1 or self.hidden_size % self.n_heads:
            raise ValueError("hidden_size must be a multiple of n_heads")
        if min(self.patch_len, self.stride, self.linear_hidden_size) <= 0:
            raise ValueError("patch_len, stride and linear_hidden_size must be positive")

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
                self.heads = m.n_heads or 1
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


def patchtst(trial: Any) -> PatchTST:
    """Search context, width, dropout and learning rate for PatchTST.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    PatchTST
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = patchtst(trial)
    ...     assert type(model).__name__ == "PatchTST"
    """
    return PatchTST(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
