"""Self-attention over time with positional embeddings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from .network import Network


@dataclass(frozen=True, kw_only=True)
class VanillaTransformer(Neural):
    """Self-attention over time with positional embeddings.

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
    VanillaTransformer
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.VanillaTransformer(context=24, max_updates=10)
    """

    n_heads: int = 4

    def __post_init__(self) -> None:
        """Check that the hidden units split evenly across attention heads."""
        super().__post_init__()
        if self.n_heads < 1 or self.hidden_size % self.n_heads:
            raise ValueError("hidden_size must be a multiple of n_heads")

    def build_network(self, shape: NetworkShape) -> Network:
        """Build a transformer that averages encoded time steps."""
        import torch
        from torch import Tensor, nn

        from .network import Network

        c, h, d, _, _ = shape

        class VanillaTransformerNetwork(Network):
            def __init__(self, m: VanillaTransformer):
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
                out = self.encoder(tokens).mean(1)
                return self.out(out).reshape(b, s, h, d)

        return VanillaTransformerNetwork(self)


def vanillatransformer(trial: Any) -> VanillaTransformer:
    """Search context, width, dropout and learning rate for VanillaTransformer.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    VanillaTransformer
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = vanillatransformer(trial)
    ...     assert type(model).__name__ == "VanillaTransformer"
    """
    return VanillaTransformer(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
