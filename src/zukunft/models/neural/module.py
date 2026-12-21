"""Flax model for fitting and evaluating one window network."""

from __future__ import annotations

from collections.abc import Sequence

import jax.numpy as jnp
from flax import linen as nn
from jax import Array, random

from . import distributions
from .base import _DIST, _DISTRIBUTION_WIDTHS, _QUANTILE, NetworkShape, Neural
from .losses import location_scale, normalize, training_loss
from .network import Network


def build_module(
    spec: Neural,
    context: int,
    horizon: int,
    series: int,
    roles: tuple[int, int, int],
    levels: tuple[float, ...],
) -> ForecastModule:
    """Resolve the output width before constructing the architecture."""
    width = _DISTRIBUTION_WIDTHS.get(spec.loss, len(levels) if spec.loss in _QUANTILE else 1)
    if "implicit" in spec.loss:
        width = 1
    shape = NetworkShape(context, horizon, width, series, roles)
    return ForecastModule(spec, spec.build_network(shape), levels)


class ForecastModule(nn.Module):
    """Apply scaling, covariate projections and the chosen loss around a window encoder."""

    spec: Neural
    net: Network
    levels: tuple[float, ...]

    def __reduce__(self) -> tuple:
        """Rebuild the local encoder class from its settings when unpickling."""
        c, h, _, s, roles = self.net.shape
        return build_module, (self.spec, c, h, s, roles, self.levels)

    @nn.compact
    def __call__(
        self,
        past: Array,
        cov: Array,
        levels: Array | None = None,
        mask: Array | None = None,
        *,
        training: bool = False,
        scaled: bool = False,
    ) -> Array:
        """Encode a batch of windows and return values or distribution parameters."""
        c, _, d, s, roles = self.net.shape
        loss, scaler = self.spec.loss, self.spec.scaler
        center, scale = location_scale(past, scaler, mask)
        x = normalize(past, center, scale, scaler)
        affine = None
        if scaler == "revin":
            gain = self.param("gain", nn.initializers.ones, (1, s, 1))
            bias = self.param("bias", nn.initializers.zeros, (1, s, 1))
            affine = gain, bias
            x = x * gain + bias
        project = sum(roles) and not self.net.handles_covariates
        if project:
            x = x + nn.Dense(1, name="past")(cov[..., :c, :])[..., 0]
        if "implicit" in loss:
            q = jnp.asarray(self.levels) if levels is None else levels
            basis = jnp.arange(16) * jnp.pi
            latent = nn.relu(nn.Dense(c, name="embedding")(jnp.cos(q[:, None] * basis)))
            tiled = x[None] * (1 + latent[:, None, None, :])
            features = jnp.tile(cov, (len(q), 1, 1, 1)) if self.net.handles_covariates else None
            masks = jnp.tile(mask, (len(q), 1, 1)) if mask is not None else None
            predicted = self.net(tiled.reshape(-1, s, c), masks, features, training=training)
            out = jnp.moveaxis(predicted.reshape(len(q), *x.shape[:2], -1), 0, -1)
        else:
            out = self.net(x, mask, cov, training=training)
        if project:
            out = out + nn.Dense(d, name="future")(cov[..., c : c + out.shape[-2], :])
        if affine is not None:
            gain, bias = affine
            out = (out - bias[..., None]) / jnp.maximum(gain[..., None], 1e-5)
        if not scaled:
            if scaler == "invariant":
                out = jnp.sinh(jnp.clip(out, -12, 12))
            elif scaler == "minmax1":
                out = (out + 1) * 0.5
        if loss in _DIST:
            return distributions.parameters(loss, out, center, scale)
        if loss == "isqf":
            out = jnp.concatenate([out[..., :1], distributions.positive(out[..., 1:])], -1)
            out = jnp.cumsum(out, axis=-1)
        return out if scaled else out * scale[..., None] + center[..., None]

    def loss(self, batch: Sequence[Array], *, training: bool) -> Array:
        """Compare predictions and targets in the units required by the loss."""
        x, cov, y, *masks = batch
        hist, target = masks if masks else (None, None)
        levels = jnp.asarray(self.levels)
        if training and "implicit" in self.spec.loss:
            levels = random.uniform(self.make_rng("quantile"), levels.shape)
        scaled = self.spec.loss not in _DIST
        pred = self(x, cov, levels, hist, training=training, scaled=scaled)
        if scaled:
            shift, scale = location_scale(x, self.spec.scaler, hist)
            y = normalize(y, shift, scale, self.spec.scaler)
            x = normalize(x, shift, scale, self.spec.scaler)
        return training_loss(self.spec.loss, pred, y, x, levels, target)

    def decode(self, output: Array, qs: Sequence[float], seed: int | None = None) -> Array:
        """Return a draw or the point forecast and requested quantiles."""
        loss = self.spec.loss
        if loss in _QUANTILE:
            levels = [round(q, 4) for q in self.levels]
            if not set(qs) <= set(levels):
                raise ValueError("Neural quantile loss requires fitting the requested levels")
            point = min(range(len(levels)), key=lambda i: abs(levels[i] - 0.5))
            result = output[..., [point, *[levels.index(q) for q in qs]]]
        elif loss in _DIST:
            key = random.key(self.spec.seed if seed is None else seed)
            result = distributions.forecast(loss, output, qs, key, seed is not None)
        else:
            if qs:
                raise ValueError("Point losses cannot supply native quantiles")
            result = output
        if (projection := getattr(self.spec, "reconciliation", None)) is not None:
            result = jnp.einsum("ij,bjhq->bihq", jnp.asarray(projection), result)
        return result
