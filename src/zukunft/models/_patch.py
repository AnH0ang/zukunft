"""PatchTST with channel-independent patch tokens and residual attention scores."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .neural import PatchTST


class _PatchLayer(nn.Module):
    def __init__(self, m: PatchTST):
        super().__init__()
        w = m.hidden_size
        self.heads = m.n_heads or 1
        self.maps = nn.ModuleList(nn.Linear(w, w) for _ in range(3))
        self.factor = nn.Parameter(torch.tensor((w // self.heads) ** -0.5), requires_grad=False)
        self.project = nn.Sequential(nn.Linear(w, w), nn.Dropout(m.dropout))
        self.dropout = nn.Dropout(m.dropout)
        self.after_attention = nn.BatchNorm1d(w)
        self.feed_forward = nn.Sequential(
            nn.Linear(w, m.linear_hidden_size),
            nn.GELU(),
            nn.Dropout(m.dropout),
            nn.Linear(m.linear_hidden_size, w),
        )
        self.after_ff = nn.BatchNorm1d(w)

    def forward(self, x: Tensor, previous: Tensor | None) -> tuple[Tensor, Tensor]:
        q, k, v = (f(x).unflatten(-1, (self.heads, -1)).transpose(1, 2) for f in self.maps)
        logits = (q @ k.transpose(-1, -2)) * self.factor
        if previous is not None:
            logits = logits + previous
        attended = (logits.softmax(-1) @ v).transpose(1, 2).reshape_as(x)
        x = x + self.dropout(self.project(attended))
        x = self.after_attention(x.transpose(1, 2)).transpose(1, 2)
        x = x + self.dropout(self.feed_forward(x))
        return self.after_ff(x.transpose(1, 2)).transpose(1, 2), logits


class PatchEncoder(nn.Module):
    """Normalize each series, encode overlapping patches and restore the original scale."""

    def __init__(self, m: PatchTST, c: int, h: int, d: int):
        super().__init__()
        self.h = h
        self.d = d
        self.patch = min(c + m.stride, m.patch_len)
        self.step = m.stride
        count = (c - self.patch) // self.step + 2
        w = m.hidden_size
        self.project = nn.Linear(self.patch, w)
        self.position = nn.Parameter(torch.empty(count, w).uniform_(-0.02, 0.02))
        self.dropout = nn.Dropout(m.dropout)
        self.layers = nn.ModuleList(_PatchLayer(m) for _ in range(m.n_layers))
        self.readout = nn.Linear(w * count, h * d)

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        level = x[..., -1:]
        scale = (x.var(dim=-1, correction=0, keepdim=True) + 1e-5).sqrt().detach()
        z = F.pad((x - level) / scale, (0, self.step), mode="replicate")
        patches = z.unfold(-1, self.patch, self.step)
        tokens = self.dropout(self.project(patches).flatten(0, 1) + self.position)
        scores = None
        for layer in self.layers:
            tokens, scores = layer(tokens, scores)
        encoded = tokens.transpose(1, 2).flatten(1).unflatten(0, x.shape[:2])
        y = self.readout(encoded) * scale + level
        return y.unflatten(-1, (self.h, self.d))
