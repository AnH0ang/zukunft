"""Shared temporal and cross-series operations for window encoders."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import linen as nn
from jax import Array

from .base import Neural


def moving_average(x: Array, kernel_size: int = 5) -> Array:
    """Smooth each series along time, replicating both endpoints."""
    padding = ((0, 0), ((kernel_size - 1) // 2, kernel_size // 2), (0, 0))
    padded = jnp.pad(x.swapaxes(1, 2), padding, mode="edge")
    return nn.avg_pool(padded, (kernel_size,), strides=(1,)).swapaxes(1, 2)


def dense_block(x: Array, spec: Neural, outputs: int, training: bool) -> Array:
    """Project the last axis through one hidden layer with dropout."""
    hidden = nn.gelu(nn.Dense(spec.hidden_size)(x), approximate=False)
    hidden = nn.Dropout(spec.dropout)(hidden, deterministic=not training)
    return nn.Dense(outputs)(hidden)


def mix_axes(x: Array, spec: Neural, training: bool) -> Array:
    """Alternate residual updates over the time and series axes."""
    _, series, context = x.shape
    for _ in range(spec.n_layers):
        x = x + dense_block(x, spec, context, training)
        channels = dense_block(x.swapaxes(1, 2), spec, series, training)
        x = x + channels.swapaxes(1, 2)
    return x


def shared_core(x: Array, spec: Neural, size: int, sharpness: float, key: Array | None) -> Array:
    """Sample core features across series during training and average at inference."""
    training = key is not None
    state = nn.Dense(spec.hidden_size)(x)
    core = dense_block(state, spec, size, training)
    logits = sharpness * core
    if key is not None:
        indices = jax.random.categorical(key, logits, axis=1)
        pooled = jnp.take_along_axis(core, indices[:, None, :], axis=1)
    else:
        pooled = (core * nn.softmax(logits, axis=1)).sum(axis=1, keepdims=True)
    fused = jnp.concatenate((state, jnp.broadcast_to(pooled, core.shape)), axis=-1)
    for _ in range(spec.n_layers):
        fused = nn.gelu(nn.Dense(spec.hidden_size)(fused), approximate=False)
        fused = nn.Dropout(spec.dropout)(fused, deterministic=not training)
    return fused
