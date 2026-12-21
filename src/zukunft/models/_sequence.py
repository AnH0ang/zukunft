"""Dense and recurrent neural heads using the three panel covariate roles."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .neural import MLP, DeepAR, TiDE

Sizes = tuple[int, int, int]


def _split(x: Tensor, cov: Tensor | None, h: int, sizes: Sizes) -> tuple[Tensor, Tensor, Tensor]:
    """Keep static values at the forecast origin and cut observed values there."""
    b, s, c = x.shape
    data = cov.flatten(0, 1) if cov is not None else x.new_empty((b * s, c + h, 0))
    stat, known, hist = data.split(sizes, -1)
    return stat[:, c - 1], known, hist[:, :c]


class Perceptron(nn.Module):
    """Use one nonlinear projection of the entire available window."""

    def __init__(self, m: MLP, c: int, h: int, d: int, roles: Sizes):
        super().__init__()
        self.h, self.d, self.roles = h, d, roles
        stat, known, hist = roles
        size = c * (1 + hist) + (c + h) * known + stat
        layers: list[nn.Module] = []
        for _ in range(m.n_layers):
            layers.extend((nn.Linear(size, m.hidden_size), nn.ReLU(), nn.Dropout(m.dropout)))
            size = m.hidden_size
        self.layers = nn.Sequential(*layers, nn.Linear(size, h * d))

    def forward(self, x: Tensor, mask: Tensor | None = None, cov: Tensor | None = None) -> Tensor:
        stat, known, hist = _split(x, cov, self.h, self.roles)
        values = torch.cat((x.flatten(0, 1), hist.flatten(1), known.flatten(1), stat), -1)
        return self.layers(values).reshape(*x.shape[:2], self.h, self.d)


class _DenseResidual(nn.Module):
    def __init__(self, n: int, w: int, d: int, m: TiDE):
        super().__init__()
        self.main = nn.Sequential(
            nn.Linear(n, w), nn.ReLU(), nn.Linear(w, d), nn.Dropout(m.dropout)
        )
        self.skip = nn.Linear(n, d)
        self.norm = nn.LayerNorm(d) if m.layernorm else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        return self.norm(self.main(x) + self.skip(x))


class DenseTemporal(nn.Module):
    """Compress whole windows, then decode one representation per horizon step."""

    def __init__(self, m: TiDE, c: int, h: int, d: int, roles: Sizes):
        super().__init__()
        self.h, self.d, self.roles = h, d, roles
        stat, known, hist = roles
        w = m.hidden_size
        past = m.temporal_width if hist else 0
        future = m.temporal_width if known else 0
        self.hist = _DenseResidual(hist, w, past, m) if hist else nn.Identity()
        self.plan = _DenseResidual(known, w, future, m) if known else nn.Identity()
        size = c * (1 + past) + (c + h) * future + stat
        encoder = [_DenseResidual(size if i == 0 else w, w, w, m) for i in range(m.n_layers)]
        decoder = [_DenseResidual(w, w, w, m) for _ in range(m.decoder_layers - 1)]
        self.layers = nn.Sequential(*encoder, *decoder, _DenseResidual(w, w, h * m.decoder_size, m))
        self.time_head = _DenseResidual(m.decoder_size + future, m.temporal_decoder_size, d, m)
        self.skip = nn.Linear(c, h * d)

    def forward(self, x: Tensor, mask: Tensor | None = None, cov: Tensor | None = None) -> Tensor:
        stat, known, hist = _split(x, cov, self.h, self.roles)
        values = x.flatten(0, 1)
        baseline = self.skip(values).unflatten(-1, (self.h, self.d))
        plan = self.plan(known)
        inputs = torch.cat((values, self.hist(hist).flatten(1), plan.flatten(1), stat), -1)
        latent = self.layers(inputs).unflatten(-1, (self.h, -1))
        residual = self.time_head(torch.cat((latent, plan[:, -self.h :]), -1))
        return (baseline + residual).unflatten(0, x.shape[:2])


class Autoregression(nn.Module):
    """Fit one-step conditionals and carry the LSTM state through the horizon."""

    def __init__(self, m: DeepAR, h: int, d: int, roles: Sizes):
        super().__init__()
        self.h, self.roles = h, roles
        self.mean_index = 1 if m.loss == "student_t" else 0
        self.encoder = nn.LSTM(
            1 + sum(roles),
            m.hidden_size,
            m.n_layers,
            dropout=m.dropout if m.n_layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Linear(m.hidden_size, d)

    def forward(self, x: Tensor, mask: Tensor | None = None, cov: Tensor | None = None) -> Tensor:
        b, s, c = x.shape
        stat, known, hist = _split(x, cov, self.h, self.roles)
        steps = 1 if self.training else self.h
        n = c + steps - 1
        future = known[:, 1 : n + 1]
        history = torch.cat((hist[:, 1:], hist.new_zeros((b * s, steps, hist.size(-1)))), 1)
        features = torch.cat((history, future, stat[:, None].expand(-1, n, -1)), -1)
        inputs = torch.cat((x.reshape(b * s, c, 1), features[:, :c]), -1)
        sequence, memory = self.encoder(inputs)
        forecasts = [self.head(sequence)[:, -1:]]
        for k in range(c, n):
            level = forecasts[-1][..., self.mean_index : self.mean_index + 1]
            inputs = torch.cat((level, features[:, k : k + 1]), -1)
            sequence, memory = self.encoder(inputs, memory)
            forecasts.append(self.head(sequence))
        return torch.cat(forecasts, 1).unflatten(0, (b, s))
