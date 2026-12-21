"""Residual basis expansion for NBEATS, NBEATSx and NHITS."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .._base import Neural, _Shape


def _basis_grid(length: int, h: int, kind: str, backcast: bool) -> Tensor:
    t = np.arange(length, dtype=np.float64)
    if kind == "trend":
        grid = (t[None] / length) ** np.arange(3)[:, None]
    else:
        frequencies = np.r_[0, np.arange(2, h) / 2]
        phase = (-2 if backcast else 2) * np.pi * (t[None] / h) * frequencies[:, None]
        grid = np.concatenate((np.cos(phase), np.sin(phase)))
    return torch.as_tensor(grid, dtype=torch.float32)


class _Expansion(nn.Module):
    """Fit one residual block and its backcast and forecast coefficient heads."""

    def __init__(self, m: Any, c: int, h: int, d: int, kind: str, pool: int = 1, factor: int = 1):
        super().__init__()
        self.kind, self.c, self.h, self.d, self.pool = kind, c, h, d, pool
        if kind in {"trend", "seasonality"}:
            self.backward_grid = nn.Parameter(_basis_grid(c, h, kind, True), requires_grad=False)
            self.forward_grid = nn.Parameter(_basis_grid(h, h, kind, False), requires_grad=False)
            n_out = len(self.backward_grid) * (1 + d)
        else:
            n_out = c + max(h // factor, 1) * d
        width = m.hidden_size
        layers: list[nn.Module] = [nn.Linear(math.ceil(c / pool), width)]
        for _ in range(m.n_layers):
            layers.extend((nn.Linear(width, width), nn.ReLU(), nn.Dropout(m.dropout)))
        self.layers = nn.Sequential(*layers, nn.Linear(width, n_out))

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        pooled = F.max_pool1d(x[:, None], self.pool, ceil_mode=True).squeeze(1)
        theta = self.layers(pooled)
        if self.kind in {"trend", "seasonality"}:
            p = len(self.backward_grid)
            back = torch.einsum("bp,pt->bt", theta[:, :p], self.backward_grid)
            forecast = torch.einsum(
                "bpd,pt->btd", theta[:, p:].reshape(-1, p, self.d), self.forward_grid
            )
        else:
            back = theta[:, : self.c]
            weights = theta[:, self.c :]
            if self.kind == "interpolate":
                knots = weights.reshape(len(x), self.d, -1)
                forecast = F.interpolate(
                    knots, size=self.h, mode="linear", align_corners=False
                ).transpose(1, 2)
            else:
                forecast = weights.reshape(-1, self.h, self.d)
        return back, forecast


class _Basis(nn.Module):
    """Decompose residuals in reverse time, with a last-observation level."""

    def __init__(
        self,
        m: Neural,
        shape: _Shape,
        *,
        blocks: int = 0,
        pool_sizes: tuple[int, ...] = (),
        downsample: tuple[int, ...] | None = None,
    ):
        super().__init__()
        c, h, d, _, _ = shape
        self.blocks = nn.ModuleList()
        if pool_sizes:
            factors = downsample or tuple(2**i for i in reversed(range(len(pool_sizes))))
            for pool, factor in zip(pool_sizes, factors, strict=True):
                self.blocks.append(_Expansion(m, c, h, d, "interpolate", pool, factor))
        else:
            for i in range(blocks):
                self.blocks.append(
                    _Expansion(m, c, h, d, ("identity", "trend", "seasonality")[i % 3])
                )

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        b, s, _ = x.shape
        residual = x.flatten(0, 1).flip(-1)
        available = mask.flatten(0, 1).flip(-1) if mask is not None else torch.ones_like(residual)
        total = residual[:, :1, None]
        for block in self.blocks:
            back, forecast = block(residual)
            residual = (residual - back) * available
            total = total + forecast
        return total.unflatten(0, (b, s))
