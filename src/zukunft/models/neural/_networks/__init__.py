"""Neural building blocks.

Every network maps [batch, series, context] to [batch, series, horizon, parameters].
Independent models see a singleton series dimension. Known future covariates are
projected separately so that no target can accidentally enter the decoder.
"""

from __future__ import annotations

from torch import nn

from .._base import Neural, _Shape


def architecture(
    m: Neural, c: int, h: int, d: int, s: int, roles: tuple[int, int, int] = (0, 0, 0)
) -> nn.Module:
    return m._build(_Shape(c, h, d, s, roles))
