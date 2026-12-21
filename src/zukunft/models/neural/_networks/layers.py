"""Shared dense layers and moving averages."""

from __future__ import annotations

from torch import Tensor, nn
from torch.nn import functional as F


def _mlp(size: int, width: int, out: int, depth: int, dropout: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    for _ in range(depth):
        layers.extend((nn.Linear(size, width), nn.GELU(), nn.Dropout(dropout)))
        size = width
    layers.append(nn.Linear(size, out))
    return nn.Sequential(*layers)


def _smooth(x: Tensor, k: int) -> Tensor:
    return F.avg_pool1d(F.pad(x, ((k - 1) // 2, k // 2), mode="replicate"), k, stride=1)
