"""Temporal Fusion Transformer with static context and time-dependent variable selection."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .neural import TFT


def _gate(width: int, size: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(width, 2 * size), nn.GLU())


class _Residual(nn.Module):
    """Gated residual network with optional conditioning by the static embedding."""

    def __init__(self, m: TFT, *, variables: int = 0, conditioned: bool = False):
        super().__init__()
        w = m.hidden_size
        size = variables or w
        n = w * (variables or 1)
        self.encode = nn.Linear(n, w)
        self.context = nn.Linear(w, w, bias=False) if conditioned else None
        self.transform = nn.Sequential(
            nn.ELU(), nn.Linear(w, w), nn.Dropout(0 if variables else m.dropout), _gate(w, size)
        )
        self.skip = nn.Linear(n, size) if variables else nn.Identity()
        self.norm = nn.Identity() if variables == 1 else nn.LayerNorm(size, eps=1e-3)

    def forward(self, x: Tensor, context: Tensor | None = None) -> Tensor:
        state = self.encode(x)
        if self.context is not None and context is not None:
            state = state + self.context(context)[:, None]
        return self.norm(self.transform(state) + self.skip(x))


class _Select(nn.Module):
    def __init__(self, m: TFT, count: int):
        super().__init__()
        self.selector = _Residual(m, variables=count, conditioned=True)
        self.features = nn.ModuleList(_Residual(m) for _ in range(count))

    def forward(self, x: Tensor, context: Tensor | None = None) -> Tensor:
        scores = self.selector(x.flatten(-2), context).softmax(-1)
        representations = torch.stack(
            [net(x[..., i, :]) for i, net in enumerate(self.features)], -1
        )
        return (representations @ scores.unsqueeze(-1)).squeeze(-1)


class _TemporalAttention(nn.Module):
    """Causal attention. Heads share a value projection and average their outputs."""

    def __init__(self, m: TFT, length: int):
        super().__init__()
        self.width = m.hidden_size
        self.dim = m.hidden_size // m.n_heads
        self.maps = nn.Linear(self.width, 2 * self.width + self.dim, bias=False)
        self.decode = nn.Sequential(
            nn.Linear(self.dim, self.width, bias=False), nn.Dropout(m.dropout)
        )
        self.register_buffer("future", torch.full((length, length), float("-inf")).triu(1))

    def forward(self, x: Tensor) -> Tensor:
        query, key, value = self.maps(x).split((self.width, self.width, self.dim), -1)
        q, k = (v.unflatten(-1, (-1, self.dim)).transpose(1, 2) for v in (query, key))
        scores = (q @ k.transpose(-1, -2)) * (self.dim**-0.5)
        weights = (scores + self.future).softmax(-1)
        return self.decode((weights @ value[:, None]).mean(1))


class _Embed(nn.Module):
    def __init__(self, count: int, width: int):
        super().__init__()
        self.weights = nn.Parameter(nn.init.xavier_normal_(torch.empty(count, width)))
        self.bias = nn.Parameter(torch.zeros_like(self.weights))

    def forward(self, x: Tensor) -> Tensor:
        return x.unsqueeze(-1) * self.weights + self.bias


class _Skip(nn.Module):
    def __init__(self, w: int):
        super().__init__()
        self.gate = _gate(w, w)
        self.norm = nn.LayerNorm(w, eps=1e-3)

    def forward(self, x: Tensor, residual: Tensor) -> Tensor:
        return self.norm(self.gate(x) + residual)


class TemporalFusion(nn.Module):
    """Encode the observed segment and the known future with separate recurrent states."""

    def __init__(self, m: TFT, c: int, h: int, d: int, roles: tuple[int, int, int]):
        super().__init__()
        self.w, self.layers, self.h = m.hidden_size, m.n_layers, h
        self.roles = roles
        static, known, observed = roles
        w = self.w
        self.fixed = _Embed(static, w) if static else None
        self.plan = _Embed(max(1, known), w)
        self.history = _Embed(observed, w) if observed else None
        self.target = _Embed(1, w)
        if static:
            self.static_select = _Select(m, static)
            self.condition = nn.ModuleList(_Residual(m) for _ in range(2 + 2 * self.layers))
        self.select_past = _Select(m, 1 + max(1, known) + observed)
        self.encode = nn.LSTM(w, w, self.layers, batch_first=True)
        self.decode = nn.LSTM(w, w, self.layers, batch_first=True)
        self.select_future = _Select(m, max(1, known))
        self.combine = _Skip(w)
        self.enrich = _Residual(m, conditioned=True)
        self.attend = _TemporalAttention(m, c + h)
        self.join = _Skip(w)
        self.positionwise = _Residual(m)
        self.output = _Skip(w)
        self.readout = nn.Linear(w, d)

    def forward(self, x: Tensor, mask: Tensor | None = None, cov: Tensor | None = None) -> Tensor:
        b, s, c = x.shape
        y = x.reshape(b * s, c, 1)
        features = cov.flatten(0, 1) if cov is not None else x.new_empty((b * s, c + self.h, 0))
        stat, known, hist = features.split(self.roles, -1)
        if self.fixed is None:
            selection = enrich = y.new_zeros((b * s, self.w))
            hidden = cell = y.new_zeros((self.layers, b * s, self.w))
        else:
            fixed = self.static_select(self.fixed(stat[:, c - 1]))
            selection, enrich, *state = [project(fixed) for project in self.condition]
            hidden, cell = torch.stack(state).chunk(2)
        if not self.roles[1]:
            known = y[:, [-1]].repeat(1, c + self.h, 1)
        plan = self.plan(known)
        history = [plan[:, :c], self.target(y)]
        if self.history is not None:
            history.insert(0, self.history(hist[:, :c]))
        past = self.select_past(torch.cat(history, dim=-2), selection)
        encoded, memory = self.encode(past, (hidden, cell))
        future = self.select_future(plan[:, c:], selection)
        decoded, _ = self.decode(future, memory)
        local = self.combine(torch.cat((encoded, decoded), 1), torch.cat((past, future), 1))
        rich = self.enrich(local, enrich)
        attended = self.join(self.attend(rich)[:, c:], rich[:, c:])
        out = self.output(self.positionwise(attended), local[:, c:])
        return self.readout(out).unflatten(0, (b, s))
