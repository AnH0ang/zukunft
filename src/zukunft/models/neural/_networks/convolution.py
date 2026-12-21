"""Causal, bidirectional and periodic convolutions."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .._base import Neural, _Shape


class _Convolution(nn.Module):
    def __init__(
        self,
        m: Neural,
        shape: _Shape,
        *,
        kernel_size: int = 3,
        bidirectional: bool = False,
        top_k: int | None = None,
    ):
        super().__init__()
        h, d = shape.horizon, shape.outputs
        self.h, self.d = h, d
        w = m.hidden_size
        self.embed = nn.Conv1d(1, w, 1)
        self.bidirectional = bidirectional
        self.out = nn.Linear(w * (1 + int(self.bidirectional)), h * d)
        if top_k is not None:
            self.top_k = top_k
            self.periodic = nn.Sequential(
                nn.Conv2d(w, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, w, 3, padding=1)
            )
        else:

            def stack() -> nn.ModuleList:
                return nn.ModuleList(
                    nn.Conv1d(w, w, kernel_size, dilation=2**i) for i in range(m.n_layers)
                )

            self.stack = stack()
            if self.bidirectional:
                self.backward_stack = stack()

    @staticmethod
    def _causal(seq: Tensor, stack: nn.ModuleList) -> Tensor:
        for layer in stack:
            assert isinstance(layer, nn.Conv1d)
            seq = seq + F.gelu(
                layer(F.pad(seq, ((layer.kernel_size[0] - 1) * layer.dilation[0], 0)))
            )
        return seq[:, :, -1]

    def forward(self, x: Tensor) -> Tensor:
        b, s, c = x.shape
        seq = self.embed(x.reshape(b * s, 1, c))
        if hasattr(self, "periodic"):
            score = torch.fft.rfft(seq, dim=-1).abs().mean(1)
            k = min(self.top_k, max(1, c // 2))
            freq = (
                score.mean(0)[1:].topk(k).indices + 1
                if c > 1
                else torch.tensor([0], device=seq.device)
            )
            weights = score.index_select(1, freq).softmax(1)
            outputs = []
            for j in freq.tolist():
                p = max(1, c // max(1, j))
                grid = F.pad(seq, (0, -c % p)).reshape(b * s, seq.size(1), -1, p)
                outputs.append(self.periodic(grid).flatten(2)[:, :, c - 1])
            state = seq[:, :, -1] + (weights.unsqueeze(-1) * torch.stack(outputs, 1)).sum(1)
        else:
            state = self._causal(seq, self.stack)
            if self.bidirectional:
                state = torch.cat([state, self._causal(seq.flip(-1), self.backward_stack)], -1)
        return self.out(state).reshape(b, s, self.h, self.d)
