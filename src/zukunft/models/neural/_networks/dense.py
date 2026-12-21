"""Dense and linear readouts over target windows."""

from __future__ import annotations

from typing import Literal

from torch import Tensor, nn

from .._base import Neural, _Shape
from .layers import _mlp, _smooth


class _Dense(nn.Module):
    def __init__(
        self,
        m: Neural,
        shape: _Shape,
        *,
        mode: Literal["joint", "weighted", "centered", "decomposed"],
    ):
        super().__init__()
        c, h, d, s, _ = shape
        self.h, self.d = h, d
        self.mode = mode
        w = m.hidden_size
        self.readout: nn.Module
        if mode == "joint":
            self.readout = _mlp(s * c, w, s * h * d, m.n_layers, m.dropout)
        elif mode == "weighted":
            self.readout = _mlp(c, w, c * h * d, m.n_layers, m.dropout)
        elif mode == "centered":
            self.readout = nn.Linear(c, h * d)
        elif mode == "decomposed":
            self.readout = nn.Linear(c * s, h * s * d)
            self.trend = nn.Linear(c * s, h * s * d)

    def forward(self, x: Tensor) -> Tensor:
        b, s, c = x.shape
        shape = (b, s, self.h, self.d)
        if self.mode == "joint":
            return self.readout(x.flatten(1)).reshape(shape)
        if self.mode == "weighted":
            weights = self.readout(x).view(*shape, c).softmax(-1)
            return (weights * x[:, :, None, None, :]).sum(-1)
        if self.mode == "decomposed":
            smooth = _smooth(x, 5)
            return (self.readout((x - smooth).flatten(1)) + self.trend(smooth.flatten(1))).reshape(
                shape
            )
        base = x[..., -1:]
        return self.readout(x - base).reshape(shape) + base.unsqueeze(-1)
