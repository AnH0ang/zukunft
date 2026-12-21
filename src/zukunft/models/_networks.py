"""Neural building blocks.

Every network maps [batch, series, context] to [batch, series, horizon, parameters].
Independent models see a singleton series dimension. Known future covariates are
projected separately so that no target can accidentally enter the decoder.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import neural as n
from ._fusion import TemporalFusion
from ._patch import PatchEncoder
from ._sequence import Autoregression, DenseTemporal, Perceptron


def _mlp(size: int, width: int, out: int, depth: int, dropout: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    for _ in range(depth):
        layers.extend((nn.Linear(size, width), nn.GELU(), nn.Dropout(dropout)))
        size = width
    layers.append(nn.Linear(size, out))
    return nn.Sequential(*layers)


def _smooth(x: Tensor, k: int) -> Tensor:
    return F.avg_pool1d(F.pad(x, ((k - 1) // 2, k // 2), mode="replicate"), k, stride=1)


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

    def __init__(self, m: Any, c: int, h: int, d: int):
        super().__init__()
        self.blocks = nn.ModuleList()
        if isinstance(m, n.NHITS):
            sizes = m.pool_sizes
            factors = m.downsample or tuple(2**i for i in reversed(range(len(sizes))))
            for pool, factor in zip(sizes, factors, strict=True):
                self.blocks.append(_Expansion(m, c, h, d, "interpolate", pool, factor))
        else:
            for i in range(m.n_blocks):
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


class _Dense(nn.Module):
    def __init__(self, m: Any, c: int, h: int, d: int, s: int):
        super().__init__()
        self.h, self.d = h, d
        self.kind = type(m).__name__
        w = m.hidden_size
        self.readout: nn.Module
        if isinstance(m, n.MLPMultivariate):
            self.readout = _mlp(s * c, w, s * h * d, m.n_layers, m.dropout)
        elif isinstance(m, n.DeepNPTS):
            self.readout = _mlp(c, w, c * h * d, m.n_layers, m.dropout)
        elif isinstance(m, n.NLinear):
            self.readout = nn.Linear(c, h * d)
        elif isinstance(m, n.XLinear):
            self.readout = nn.Linear(c * s, h * s * d)
            self.trend = nn.Linear(c * s, h * s * d)

    def forward(self, x: Tensor) -> Tensor:
        b, s, c = x.shape
        shape = (b, s, self.h, self.d)
        if self.kind == "MLPMultivariate":
            return self.readout(x.flatten(1)).reshape(shape)
        if self.kind == "DeepNPTS":
            weights = self.readout(x).view(*shape, c).softmax(-1)
            return (weights * x[:, :, None, None, :]).sum(-1)
        if self.kind == "XLinear":
            smooth = _smooth(x, 5)
            return (self.readout((x - smooth).flatten(1)) + self.trend(smooth.flatten(1))).reshape(
                shape
            )
        base = x[..., -1:]
        return self.readout(x - base).reshape(shape) + base.unsqueeze(-1)


class _Mixer(nn.Module):
    def __init__(self, m: Any, c: int, h: int, d: int, s: int):
        super().__init__()
        self.h, self.d = h, d
        self.kind = type(m).__name__
        w = m.hidden_size
        self.head = nn.Linear(c, h * d)
        if isinstance(m, (n.SOFTS, n.SOFTSSharp)):
            self.local = nn.Linear(c, w)
            self.to_core = _mlp(w, w, m.core_size, 1, m.dropout)
            self.fuse = _mlp(w + m.core_size, w, h * d, m.n_layers, m.dropout)
        elif isinstance(m, n.TimeMixer):
            self.scale_heads = nn.ModuleList(
                nn.Linear(math.ceil(c / (2**j)), h * d) for j in range(m.scales)
            )
            self.seasonal = nn.ModuleList(
                _mlp(math.ceil(c / (2**j)), w, h * d, 1, m.dropout) for j in range(m.scales)
            )
        else:
            self.temporal = nn.ModuleList(_mlp(c, w, c, 1, m.dropout) for _ in range(m.n_layers))
            self.channels = nn.ModuleList(_mlp(s, w, s, 1, m.dropout) for _ in range(m.n_layers))

    def forward(self, x: Tensor) -> Tensor:
        shape = (*x.shape[:-1], self.h, self.d)
        if self.kind.startswith("SOFTS"):
            state = self.local(x)
            core = self.to_core(state)
            p = (core * (2 if self.kind == "SOFTSSharp" else 1)).softmax(1)
            if self.training:
                ix = torch.multinomial(p.transpose(1, 2).reshape(-1, p.shape[1]), 1)
                pooled = core.gather(1, ix.reshape(x.shape[0], 1, -1))
            else:
                pooled = (core * p).sum(1, keepdim=True)
            return self.fuse(torch.cat([state, pooled.expand_as(core)], -1)).reshape(shape)
        if self.kind == "TimeMixer":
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


class _Recurrent(nn.Module):
    def __init__(self, m: Any, c: int, h: int, d: int):
        super().__init__()
        self.h, self.d = h, d
        self.kind = type(m).__name__
        w = m.hidden_size
        self.out = nn.Linear(w, h * d)
        if isinstance(m, n.xLSTM):
            self.gates = nn.Linear(w + 1, 4 * w)
        elif isinstance(m, n.DilatedRNN):
            self.dilation = m.dilation
            self.cells = nn.ModuleList(
                nn.GRU(1 if i == 0 else w, w, batch_first=True) for i in range(m.n_layers)
            )
        else:
            rnn = {"RNN": nn.RNN, "GRU": nn.GRU}.get(self.kind, nn.LSTM)
            self.rnn = rnn(
                1, w, m.n_layers, batch_first=True, dropout=m.dropout if m.n_layers > 1 else 0.0
            )

    def forward(self, x: Tensor) -> Tensor:
        b, s, c = x.shape
        seq = x.reshape(-1, c, 1)
        if self.kind == "xLSTM":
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
        elif self.kind == "DilatedRNN":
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


class _Convolution(nn.Module):
    def __init__(self, m: Any, c: int, h: int, d: int):
        super().__init__()
        self.h, self.d = h, d
        w = m.hidden_size
        self.embed = nn.Conv1d(1, w, 1)
        self.bidirectional = isinstance(m, n.BiTCN)
        self.out = nn.Linear(w * (1 + int(self.bidirectional)), h * d)
        if isinstance(m, n.TimesNet):
            self.top_k = m.top_k
            self.periodic = nn.Sequential(
                nn.Conv2d(w, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, w, 3, padding=1)
            )
        else:

            def stack() -> nn.ModuleList:
                return nn.ModuleList(
                    nn.Conv1d(w, w, m.kernel_size, dilation=2**i) for i in range(m.n_layers)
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


class _Attention(nn.Module):
    def __init__(self, m: Any, c: int, h: int, d: int):
        super().__init__()
        self.kind = type(m).__name__
        self.h, self.d = h, d
        w = m.hidden_size
        self.patch = min(c, getattr(m, "patch_len", 1))
        self.stride = getattr(m, "stride", self.patch)
        self.embed = nn.Linear(c if isinstance(m, n.iTransformer) else self.patch, w)
        self.pos = nn.Parameter(torch.randn(1, c + 1, w) * 0.02)
        layer = nn.TransformerEncoderLayer(
            w, m.n_heads, 4 * w, m.dropout, batch_first=True, activation="gelu"
        )
        self.encoder = nn.TransformerEncoder(layer, m.n_layers, enable_nested_tensor=False)
        self.out = nn.Linear(w, h * d)
        if isinstance(m, n.TimeXer):
            self.global_token = nn.Parameter(torch.randn(1, 1, w) * 0.02)
            self.exogenous = nn.Linear(c, w)
            self.cross = nn.MultiheadAttention(w, m.n_heads, batch_first=True)

    def forward(self, x: Tensor) -> Tensor:
        b, s, c = x.shape
        if self.kind == "iTransformer":
            return self.out(self.encoder(self.embed(x))).reshape(b, s, self.h, self.d)
        pad = (-(c - self.patch)) % self.stride
        patches = F.pad(x, (0, pad), mode="replicate").unfold(-1, self.patch, self.stride)
        tokens = self.embed(patches.flatten(0, 1))
        tokens = tokens + self.pos[:, : tokens.size(1)]
        if self.kind == "TimeXer":
            encoded = self.encoder(torch.cat([tokens, self.global_token.expand(b * s, 1, -1)], 1))
            query = encoded[:, -1].reshape(b, s, -1)
            other = self.exogenous(x)
            out = query + self.cross(query, other, other, need_weights=False)[0]
        elif self.kind == "Informer":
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


class _Spectral(nn.Module):
    def __init__(self, m: Any, c: int, h: int, d: int, s: int):
        super().__init__()
        self.h, self.d = h, d
        self.kind = type(m).__name__
        self.trend = nn.Linear(c, h * d)
        self.season = nn.Linear(c, h * d)
        self.k = getattr(m, "kernel_size", 5)
        self.modes = min(getattr(m, "modes", c), c // 2 + 1)
        if isinstance(m, n.StemGNN):
            self.nodes = nn.Parameter(torch.randn(s, m.hidden_size) / math.sqrt(m.hidden_size))
            self.graph_filter = nn.Linear(s, s)
        if not isinstance(m, n.Autoformer):
            self.weight = nn.Parameter(torch.randn(self.modes, 2) * 0.1)

    def forward(self, x: Tensor) -> Tensor:
        b, s, c = x.shape
        smooth = _smooth(x, self.k)
        residual = x - smooth
        vectors = None
        if self.kind == "StemGNN":
            adjacency = (self.nodes @ self.nodes.T).softmax(1)
            adjacency = (adjacency + adjacency.T) / 2
            laplacian = torch.diag(adjacency.sum(1)) - adjacency
            vectors = torch.linalg.eigh(laplacian).eigenvectors
            residual = self.graph_filter((vectors.T @ residual).transpose(1, 2)).transpose(1, 2)
        spectrum = torch.fft.rfft(residual, dim=-1)
        if self.kind == "Autoformer":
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


class _KAN(nn.Module):
    grid: Tensor

    def __init__(self, m: Any, c: int, h: int, d: int):
        super().__init__()
        self.h, self.d = h, d
        self.register_buffer("grid", torch.linspace(-2, 2, m.grid_size))
        self.maps = nn.ModuleList(
            nn.Linear(c * m.grid_size, h * d) for _ in range(3 if isinstance(m, n.RMoK) else 1)
        )
        self.route = nn.Linear(c, len(self.maps))
        self.base = nn.Linear(c, h * d)

    def forward(self, x: Tensor) -> Tensor:
        z = x.unsqueeze(-1) - self.grid
        spline = (1 - z.abs() * (len(self.grid) - 1) / 4).clamp_min(0)
        bases = [spline, (-z.square()).exp(), torch.sin(z)]
        output = self.base(F.silu(x))
        weights = self.route(x).softmax(-1)
        for i, layer in enumerate(self.maps):
            output = output + weights[..., i : i + 1] * layer(bases[i].flatten(-2))
        return output.reshape(*x.shape[:-1], self.h, self.d)


class _Language(nn.Module):
    def __init__(self, m: Any, c: int, h: int, d: int):
        super().__init__()
        from importlib import import_module

        try:
            AutoModel = import_module("transformers").AutoModel
        except ImportError as e:
            raise ImportError("Install transformers to use TimeLLM") from e

        self.h, self.d = h, d
        self.language = AutoModel.from_pretrained(m.checkpoint, revision=m.revision).requires_grad_(
            False
        )
        width = self.language.get_input_embeddings().weight.shape[-1]
        self.patch = min(c, m.patch_len)
        self.align = nn.Linear(self.patch, width)
        self.head = nn.Linear(width, h * d)

    def forward(self, x: Tensor) -> Tensor:
        tokens = self.align(x.flatten(0, 1).unfold(-1, self.patch, self.patch))
        dictionary = self.language.get_input_embeddings().weight[::128]
        weights = (tokens @ dictionary.T / math.sqrt(tokens.size(-1))).softmax(-1)
        encoded = self.language(inputs_embeds=weights @ dictionary).last_hidden_state
        return self.head(encoded[:, -1]).reshape(*x.shape[:-1], self.h, self.d)


def architecture(
    m: n.Neural, c: int, h: int, d: int, s: int, roles: tuple[int, int, int] = (0, 0, 0)
) -> nn.Module:
    if isinstance(m, n.HINT):
        m = m.model or n.MLP(context=c, hidden_size=m.hidden_size, n_layers=m.n_layers)
    if isinstance(m, n.MLP):
        return Perceptron(m, c, h, d, roles)
    if isinstance(m, n.TiDE):
        return DenseTemporal(m, c, h, d, roles)
    if isinstance(m, n.DeepAR):
        return Autoregression(m, h, d, roles)
    if isinstance(m, (n.NBEATS, n.NBEATSx, n.NHITS)):
        return _Basis(m, c, h, d)
    if isinstance(m, (n.SOFTS, n.SOFTSSharp, n.TSMixer, n.TSMixerx, n.TimeMixer)):
        return _Mixer(m, c, h, d, s)
    if isinstance(m, (n.RNN, n.GRU, n.LSTM, n.xLSTM, n.DilatedRNN)):
        return _Recurrent(m, c, h, d)
    if isinstance(m, (n.TCN, n.BiTCN, n.TimesNet)):
        return _Convolution(m, c, h, d)
    if isinstance(m, n.PatchTST):
        return PatchEncoder(m, c, h, d)
    if isinstance(m, n.TFT):
        return TemporalFusion(m, c, h, d, roles)
    if isinstance(m, (n.VanillaTransformer, n.Informer, n.iTransformer, n.TimeXer)):
        return _Attention(m, c, h, d)
    if isinstance(m, (n.FEDformer, n.Autoformer, n.StemGNN)):
        return _Spectral(m, c, h, d, s)
    if isinstance(m, (n.KAN, n.RMoK)):
        return _KAN(m, c, h, d)
    if isinstance(m, n.TimeLLM):
        return _Language(m, c, h, d)
    return _Dense(m, c, h, d, s)
