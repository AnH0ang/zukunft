"""Common temporal embeddings and post-normalized transformer blocks."""

from __future__ import annotations

from flax import linen as nn
from jax import Array


class TimeEmbedding(nn.Module):
    """Project temporal tokens and add their learned positions."""

    width: int

    @nn.compact
    def __call__(self, x: Array) -> Array:
        """Embed all token locations in a window."""
        positions = self.param("position", nn.initializers.normal(0.02), (x.shape[1], self.width))
        return nn.Dense(self.width)(x) + positions


class Encoder(nn.Module):
    """Stack multihead self-attention and feed-forward layers with residual paths."""

    n_heads: int
    n_layers: int
    dropout: float

    @nn.compact
    def __call__(self, x: Array, *, training: bool) -> Array:
        """Preserve the token and feature dimensions throughout the stack."""
        width = x.shape[-1]
        drop = nn.Dropout(self.dropout, deterministic=not training)
        for _ in range(self.n_layers):
            attended = nn.MultiHeadDotProductAttention(
                num_heads=self.n_heads, dropout_rate=self.dropout, broadcast_dropout=False
            )(x, deterministic=not training)
            x = nn.LayerNorm(epsilon=1e-5)(x + drop(attended))
            state = drop(nn.gelu(nn.Dense(4 * width)(x), approximate=False))
            x = nn.LayerNorm(epsilon=1e-5)(x + drop(nn.Dense(width)(state)))
        return x
