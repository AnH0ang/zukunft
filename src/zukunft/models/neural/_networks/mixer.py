"""Temporal and cross-series mixing layers."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .._base import Neural, _Shape
from .layers import _mlp, _smooth


class _Mixer(nn.Module):
    def __init__(
        self,
        m: Neural,
        shape: _Shape,
        *,
        core_size: int | None = None,
        sharp: bool = False,
        scales: int | None = None,
    ):
        super().__init__()
        c, h, d, s, _ = shape
        self.h, self.d = h, d
        self.core_size = core_size
        self.sharp = sharp
        self.scales = scales
        w = m.hidden_size
        self.head = nn.Linear(c, h * d)
        if core_size is not None:
            self.local = nn.Linear(c, w)
            self.to_core = _mlp(w, w, core_size, 1, m.dropout)
            self.fuse = _mlp(w + core_size, w, h * d, m.n_layers, m.dropout)
        elif scales is not None:
            self.scale_heads = nn.ModuleList(
                nn.Linear(math.ceil(c / (2**j)), h * d) for j in range(scales)
            )
            self.seasonal = nn.ModuleList(
                _mlp(math.ceil(c / (2**j)), w, h * d, 1, m.dropout) for j in range(scales)
            )
        else:
            self.temporal = nn.ModuleList(_mlp(c, w, c, 1, m.dropout) for _ in range(m.n_layers))
            self.channels = nn.ModuleList(_mlp(s, w, s, 1, m.dropout) for _ in range(m.n_layers))

    def forward(self, x: Tensor) -> Tensor:
        shape = (*x.shape[:-1], self.h, self.d)
        if self.core_size is not None:
            state = self.local(x)
            core = self.to_core(state)
            p = (core * (2 if self.sharp else 1)).softmax(1)
            if self.training:
                ix = torch.multinomial(p.transpose(1, 2).reshape(-1, p.shape[1]), 1)
                pooled = core.gather(1, ix.reshape(x.shape[0], 1, -1))
            else:
                pooled = (core * p).sum(1, keepdim=True)
            return self.fuse(torch.cat([state, pooled.expand_as(core)], -1)).reshape(shape)
        if self.scales is not None:
            result = x.new_zeros(*x.shape[:-1], self.h * self.d)
            for j, (trend, residual) in enumerate(
                zip(self.scale_heads, self.seasonal, strict=True)
            ):
                values = F.avg_pool1d(x, 2**j, ceil_mode=True)
                smooth = _smooth(values, 3)
                result = result + trend(smooth) + residual(values - smooth)
            return result.reshape(shape)
        for time, chan in zip(self.temporal, self.channels, strict=True):
            x = x + time(x)
            x = x + chan(x.transpose(1, 2)).transpose(1, 2)
        return self.head(x).reshape(shape)
