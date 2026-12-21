"""Spectral decomposition and graph filtering."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from .._base import Neural, _Shape
from .layers import _smooth


class _Spectral(nn.Module):
    def __init__(
        self,
        m: Neural,
        shape: _Shape,
        *,
        graph: bool = False,
        autocorrelation: bool = False,
        kernel_size: int = 5,
        modes: int | None = None,
    ):
        super().__init__()
        c, h, d, s, _ = shape
        self.h, self.d = h, d
        self.graph = graph
        self.autocorrelation = autocorrelation
        self.trend = nn.Linear(c, h * d)
        self.season = nn.Linear(c, h * d)
        self.k = kernel_size
        self.modes = min(modes if modes is not None else c, c // 2 + 1)
        if graph:
            self.nodes = nn.Parameter(torch.randn(s, m.hidden_size) / math.sqrt(m.hidden_size))
            self.graph_filter = nn.Linear(s, s)
        if not autocorrelation:
            self.weight = nn.Parameter(torch.randn(self.modes, 2) * 0.1)

    def forward(self, x: Tensor) -> Tensor:
        b, s, c = x.shape
        smooth = _smooth(x, self.k)
        residual = x - smooth
        vectors = None
        if self.graph:
            adjacency = (self.nodes @ self.nodes.T).softmax(1)
            adjacency = (adjacency + adjacency.T) / 2
            laplacian = torch.diag(adjacency.sum(1)) - adjacency
            vectors = torch.linalg.eigh(laplacian).eigenvectors
            residual = self.graph_filter((vectors.T @ residual).transpose(1, 2)).transpose(1, 2)
        spectrum = torch.fft.rfft(residual, dim=-1)
        if self.autocorrelation:
            corr = torch.fft.irfft(spectrum.conj() * spectrum, n=c, dim=-1)
            values, indices = corr.topk(max(1, math.ceil(math.log(c + 1))), dim=-1)
            delays = (torch.arange(c, device=x.device) - indices[..., None]) % c
            rolled = residual.unsqueeze(-2).expand_as(delays).gather(-1, delays)
            mixed = (rolled * values.softmax(-1)[..., None]).sum(-2)
        else:
            filtered = spectrum[..., : self.modes] * torch.view_as_complex(self.weight)
            mixed = torch.fft.irfft(filtered, n=c, dim=-1)
            if vectors is not None:
                mixed = vectors @ mixed
        return (self.trend(smooth) + self.season(mixed)).reshape(b, s, self.h, self.d)
