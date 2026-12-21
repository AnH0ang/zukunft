"""Attention over time patches or series."""

from __future__ import annotations

import math
from typing import Any, Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .._base import _Shape


class _Attention(nn.Module):
    def __init__(
        self, m: Any, shape: _Shape, *, mode: Literal["standard", "cross", "inverted", "sparse"]
    ):
        super().__init__()
        c, h, d, _, _ = shape
        self.mode = mode
        self.h, self.d = h, d
        w = m.hidden_size
        self.patch = min(c, getattr(m, "patch_len", 1))
        self.stride = getattr(m, "stride", self.patch)
        self.embed = nn.Linear(c if mode == "inverted" else self.patch, w)
        self.pos = nn.Parameter(torch.randn(1, c + 1, w) * 0.02)
        layer = nn.TransformerEncoderLayer(
            w, m.n_heads, 4 * w, m.dropout, batch_first=True, activation="gelu"
        )
        self.encoder = nn.TransformerEncoder(layer, m.n_layers, enable_nested_tensor=False)
        self.out = nn.Linear(w, h * d)
        if mode == "cross":
            self.global_token = nn.Parameter(torch.randn(1, 1, w) * 0.02)
            self.exogenous = nn.Linear(c, w)
            self.cross = nn.MultiheadAttention(w, m.n_heads, batch_first=True)

    def forward(self, x: Tensor) -> Tensor:
        b, s, c = x.shape
        if self.mode == "inverted":
            return self.out(self.encoder(self.embed(x))).reshape(b, s, self.h, self.d)
        pad = (-(c - self.patch)) % self.stride
        patches = F.pad(x, (0, pad), mode="replicate").unfold(-1, self.patch, self.stride)
        tokens = self.embed(patches.flatten(0, 1))
        tokens = tokens + self.pos[:, : tokens.size(1)]
        if self.mode == "cross":
            encoded = self.encoder(torch.cat([tokens, self.global_token.expand(b * s, 1, -1)], 1))
            query = encoded[:, -1].reshape(b, s, -1)
            other = self.exogenous(x)
            out = query + self.cross(query, other, other, need_weights=False)[0]
        elif self.mode == "sparse":
            count = min(c, max(2, math.ceil(math.log(c + 1)) * 2))
            sample = tokens[:, :: max(1, c // count)]
            scores = tokens @ sample.transpose(-1, -2)
            salient = (scores.amax(-1) - scores.mean(-1)).topk(count, 1).indices.sort(1).values
            sparse = tokens.gather(1, salient[..., None].expand(-1, -1, tokens.shape[-1]))
            state = self.encoder(sparse)
            out = F.max_pool1d(state.transpose(1, 2), 2, ceil_mode=True).mean(-1)
        else:
            out = self.encoder(tokens).mean(1)
        return self.out(out).reshape(b, s, self.h, self.d)
