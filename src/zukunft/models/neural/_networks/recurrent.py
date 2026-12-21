"""Recurrent encoders with a direct forecast readout."""

from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .._base import Neural, _Shape


class _Recurrent(nn.Module):
    def __init__(
        self,
        m: Neural,
        shape: _Shape,
        *,
        cell: Literal["rnn", "lstm", "gru", "xlstm", "dilated"],
        dilation: int = 1,
    ):
        super().__init__()
        h, d = shape.horizon, shape.outputs
        self.h, self.d = h, d
        self.cell = cell
        w = m.hidden_size
        self.out = nn.Linear(w, h * d)
        if cell == "xlstm":
            self.gates = nn.Linear(w + 1, 4 * w)
        elif cell == "dilated":
            self.dilation = dilation
            self.cells = nn.ModuleList(
                nn.GRU(1 if i == 0 else w, w, batch_first=True) for i in range(m.n_layers)
            )
        else:
            rnn = {"rnn": nn.RNN, "gru": nn.GRU, "lstm": nn.LSTM}[cell]
            self.rnn = rnn(
                1, w, m.n_layers, batch_first=True, dropout=m.dropout if m.n_layers > 1 else 0.0
            )

    def forward(self, x: Tensor) -> Tensor:
        b, s, c = x.shape
        seq = x.reshape(-1, c, 1)
        if self.cell == "xlstm":
            last = seq.new_zeros(b * s, self.out.in_features)
            cell = normalizer = scale = last
            for value in seq.unbind(1):
                i, f, z, o = self.gates(torch.cat([value, last], -1)).chunk(4, -1)
                new_scale = torch.maximum(f + scale, i)
                forget = (f + scale - new_scale).exp()
                write = (i - new_scale).exp()
                cell = forget * cell + write * z.tanh()
                normalizer = forget * normalizer + write
                last = o.sigmoid() * cell / normalizer.clamp_min(1e-6)
                scale = new_scale
        elif self.cell == "dilated":
            for j, rnn in enumerate(self.cells):
                k = self.dilation**j
                padded = F.pad(seq, (0, 0, 0, (-c) % k))
                inputs = (
                    padded.reshape(b * s, -1, k, seq.size(-1))
                    .transpose(1, 2)
                    .reshape(b * s * k, -1, seq.size(-1))
                )
                state = rnn(inputs)[0]
                seq = (
                    state.reshape(b * s, k, -1, state.size(-1))
                    .transpose(1, 2)
                    .reshape(b * s, -1, state.size(-1))[:, :c]
                )
            last = seq[:, -1]
        else:
            last = self.rnn(seq)[0][:, -1]
        return self.out(last).reshape(b, s, self.h, self.d)
