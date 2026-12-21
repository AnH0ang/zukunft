"""Flax window encoders with inputs [batch, series, context]."""

from __future__ import annotations

from typing import ClassVar

import jax.numpy as jnp
from flax import linen as nn
from jax import Array

from .base import NetworkShape


class Network(nn.Module):
    """Map windows to [batch, series, horizon, parameters].

    Implement ``__call__(x, mask=None, cov=None, *, training=False)``.
    By default the trainer projects covariates onto the past and future
    separately. Set ``handles_covariates`` to consume the columns directly.
    """

    shape: NetworkShape
    handles_covariates: ClassVar[bool] = False
    loads_checkpoint: ClassVar[bool] = False

    @property
    def h(self) -> int:
        """Return the fitted horizon."""
        return self.shape.horizon

    @property
    def d(self) -> int:
        """Return the number of outputs per forecast step."""
        return self.shape.outputs

    def horizon(self, training: bool) -> int:
        """Return the number of forecast steps produced in this mode."""
        return self.h

    def split_covariates(self, x: Array, cov: Array | None) -> tuple[Array, Array, Array]:
        """Flatten the series axis and select the available rows for each input role."""
        b, s, c = x.shape
        if cov is None:
            cov = jnp.empty((b, s, c + self.h, 0), dtype=x.dtype)
        data = cov.reshape(b * s, *cov.shape[-2:])
        static, known, _ = self.shape.roles
        return (
            data[:, c - 1, :static],
            data[:, :, static : static + known],
            data[:, :c, static + known :],
        )
