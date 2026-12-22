"""Neural building blocks.

Every network maps [batch, series, context] to [batch, series, horizon, parameters].
Independent models see a singleton series dimension.
"""

from __future__ import annotations

from torch import nn

from .base import NetworkShape


class Network(nn.Module):
    """A window encoder with optional mask and covariate inputs.

    Implement ``forward(x, mask=None, cov=None)``. By default the trainer
    projects covariates onto the past and future separately. Set
    ``handles_covariates`` to consume the original columns directly.
    """

    handles_covariates = False

    def __init__(self, shape: NetworkShape) -> None:
        super().__init__()
        self.h, self.d = shape.horizon, shape.outputs

    @property
    def horizon(self) -> int:
        """Return the number of steps produced in the current training mode."""
        return self.h
