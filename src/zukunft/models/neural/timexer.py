"""Attention between temporal patches and exogenous series tokens."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from .network import Network


@dataclass(frozen=True, kw_only=True)
class TimeXer(Neural):
    """Attention between temporal patches and exogenous series tokens.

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

    Returns
    -------
    TimeXer
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.TimeXer(context=24, max_updates=10)
    """

    multivariate: ClassVar[bool] = True
    n_heads: int = 4
    patch_len: int = 8

    def __post_init__(self) -> None:
        """Check that the hidden units split evenly across attention heads."""
        super().__post_init__()
        if self.n_heads < 1 or self.hidden_size % self.n_heads:
            raise ValueError("hidden_size must be a multiple of n_heads")

    def build_network(self, shape: NetworkShape) -> Network:
        """Build cross-attention between local time patches and series tokens."""
        import torch
        from torch import Tensor, nn
        from torch.nn import functional as F

        from .network import Network

        c, h, d, _, _ = shape

        class TimeXerNetwork(Network):
            def __init__(self, m: TimeXer):
                super().__init__(shape)
                w = m.hidden_size
                self.patch = min(c, m.patch_len)
                self.embed = nn.Linear(self.patch, w)
                self.pos = nn.Parameter(torch.randn(1, c + 1, w) * 0.02)
                layer = nn.TransformerEncoderLayer(
                    w, m.n_heads, 4 * w, m.dropout, batch_first=True, activation="gelu"
                )
                self.encoder = nn.TransformerEncoder(layer, m.n_layers, enable_nested_tensor=False)
                self.out = nn.Linear(w, h * d)
                self.global_token = nn.Parameter(torch.randn(1, 1, w) * 0.02)
                self.exogenous = nn.Linear(c, w)
                self.cross = nn.MultiheadAttention(w, m.n_heads, batch_first=True)

            def forward(
                self, x: Tensor, mask: Tensor | None = None, cov: Tensor | None = None
            ) -> Tensor:
                b, s, c = x.shape
                pad = -c % self.patch
                patches = F.pad(x, (0, pad), mode="replicate").unfold(-1, self.patch, self.patch)
                tokens = self.embed(patches.flatten(0, 1))
                tokens = tokens + self.pos[:, : tokens.size(1)]
                encoded = self.encoder(
                    torch.cat([tokens, self.global_token.expand(b * s, 1, -1)], 1)
                )
                query = encoded[:, -1].reshape(b, s, -1)
                other = self.exogenous(x)
                out = query + self.cross(query, other, other, need_weights=False)[0]
                return self.out(out).reshape(b, s, h, d)

        return TimeXerNetwork(self)


def timexer(trial: Any) -> TimeXer:
    """Search context, width, dropout and learning rate for TimeXer.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    TimeXer
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = timexer(trial)
    ...     assert type(model).__name__ == "TimeXer"
    """
    return TimeXer(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
