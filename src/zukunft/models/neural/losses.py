"""Masked temporal normalization and neural forecasting objectives."""

from __future__ import annotations

import jax.numpy as jnp
import optax
from jax import Array

from .base import _QUANTILE
from .distributions import log_prob


def location_scale(x: Array, method: str | None, mask: Array | None = None) -> tuple[Array, Array]:
    """Compute one location and scale per series, ignoring unavailable observations."""
    if method is None:
        return jnp.zeros_like(x[..., :1]), jnp.ones_like(x[..., :1])
    valid = ~jnp.isnan(x)
    if mask is not None:
        valid &= mask >= 1
    count = valid.sum(-1, keepdims=True)
    if method in ("minmax", "minmax1"):
        low = jnp.where(valid, x, jnp.inf).min(-1, keepdims=True)
        high = jnp.where(valid, x, -jnp.inf).max(-1, keepdims=True)
        center = jnp.where(count, low, 0)
        scale = jnp.where(count, high - low, 1)
    else:
        n = jnp.maximum(count, 1)
        center = jnp.where(valid, x, 0).sum(-1, keepdims=True) / n
        variance = jnp.where(valid, (x - center) ** 2, 0).sum(-1, keepdims=True) / n
        scale = jnp.sqrt(variance)
        if method in ("robust", "invariant"):
            # Match the lower middle observation for even-length contexts.
            def median(values: Array) -> Array:
                ordered = jnp.sort(jnp.where(valid, values, jnp.inf))
                middle = jnp.take_along_axis(ordered, (n - 1) // 2, axis=-1)
                return jnp.where(count, middle, 0)

            center = median(x)
            mad = median(jnp.abs(x - center))
            scale = jnp.where(mad > 0, mad, scale * 0.6744897501960817)
    return center, jnp.where(scale == 0, 1.0, scale) + 1e-6


def normalize(x: Array, center: Array, scale: Array, method: str | None) -> Array:
    """Apply the fitted window scale and any nonlinear rescaling."""
    z = (x - center) / scale
    if method == "minmax1":
        return z * 2 - 1
    return jnp.arcsinh(z) if method == "invariant" else z


def safe_divide(x: Array, denom: Array) -> Array:
    """Divide elementwise, assigning zero where the denominator is zero."""
    return jnp.where(denom == 0, 0, x / jnp.where(denom == 0, 1, denom))


def training_loss(
    loss: str, forecast: Array, y: Array, past: Array, levels: Array, mask: Array | None = None
) -> Array:
    """Reduce over available targets, giving each quantile equal weight."""
    weights = jnp.ones_like(y) if mask is None else mask.astype(y.dtype)
    y = jnp.where(weights == 0, 0, y)
    delta = y - forecast[..., 0]
    # Use the zero subgradient at exact matches, including constant histories.
    absolute = jnp.maximum(delta, -delta)
    if loss in _QUANTILE:
        errors = y[..., None] - forecast
        values = jnp.maximum(errors, 0) * levels + jnp.maximum(-errors, 0) * (1 - levels)
        if loss.startswith("huber"):
            values = optax.huber_loss(values)
        values = values.mean(-1)
    elif loss == "rmse":
        errors = jnp.where(weights == 0, 0, delta) * jnp.sqrt(weights)
        return optax.safe_norm(errors, min_norm=0.0) / jnp.sqrt(jnp.maximum(weights.sum(), 1))
    elif loss == "mse":
        values = delta**2
    elif loss == "mae":
        values = absolute
    elif loss == "mape":
        values = safe_divide(absolute, jnp.abs(y))
    elif loss == "smape":
        values = safe_divide(2 * absolute, jnp.abs(forecast[..., 0]) + jnp.abs(y))
    elif loss == "mase":
        changes = jnp.abs(jnp.diff(past, axis=-1))
        values = safe_divide(absolute, changes.sum(-1, keepdims=True) / max(1, changes.shape[-1]))
    elif loss == "huber":
        values = optax.huber_loss(delta)
    elif loss == "tukey":
        sd = jnp.nanstd(past, axis=-1, keepdims=True)
        residual = absolute / jnp.where(sd > 0, sd, 1.0)
        u = jnp.minimum(residual / 4.685, 1) ** 2
        values = jnp.where(jnp.isinf(residual), residual, (4.685**2 / 6) * u * (3 - 3 * u + u**2))
    elif loss == "tweedie":
        root = jnp.sqrt(forecast[..., 0])
        values = 2 * y / root + 2 * root
    else:
        values = -log_prob(loss, forecast, y)
    total = (jnp.where(weights == 0, 0, values) * weights).sum()
    return total / jnp.maximum(weights.sum(), 1)
