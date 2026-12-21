"""Basis functions and routing for KAN and RMoK."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .._base import _Shape


class _KAN(nn.Module):
    grid: Tensor

    def __init__(self, m: Any, shape: _Shape, *, experts: int):
        super().__init__()
        c, h, d, _, _ = shape
        self.h, self.d = h, d
        self.register_buffer("grid", torch.linspace(-2, 2, m.grid_size))
        self.maps = nn.ModuleList(nn.Linear(c * m.grid_size, h * d) for _ in range(experts))
        self.route = nn.Linear(c, len(self.maps))
        self.base = nn.Linear(c, h * d)

    def forward(self, x: Tensor) -> Tensor:
        z = x.unsqueeze(-1) - self.grid
        spline = (1 - z.abs() * (len(self.grid) - 1) / 4).clamp_min(0)
        bases = [spline, (-z.square()).exp(), torch.sin(z)]
        output = self.base(F.silu(x))
        weights = self.route(x).softmax(-1)
        for i, layer in enumerate(self.maps):
            output = output + weights[..., i : i + 1] * layer(bases[i].flatten(-2))
        return output.reshape(*x.shape[:-1], self.h, self.d)
