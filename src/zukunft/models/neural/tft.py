"""Gated temporal fusion with recurrent and attention layers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from .network import Network


@dataclass(frozen=True, kw_only=True)
class TFT(Neural):
    """Gated temporal fusion with recurrent and attention layers.

    Parameters
    ----------
    context
        Number of previous time steps per window.
    loss
        Point, quantile or distribution training objective.
    scaler
        Per-window normalization method. Use None to retain input units.
    max_updates
        Maximum number of optimizer updates.
    batch_size
        Number of sampled windows per update.
    learning_rate
        Initial step size for Adam.
    n_heads
        Number of attention heads. Must divide hidden_size.
    series_batch_size
        Number of series per minibatch before sampling windows.
    num_lr_decays
        Number of evenly spaced learning rate halvings over max_updates.

    Returns
    -------
    TFT
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.TFT(context=24, max_updates=10)
    """

    n_heads: int = 4
    hidden_size: int = 128
    n_layers: int = 1
    dropout: float = 0.1
    scaler: str | None = "robust"
    _sample_windows = True

    def __post_init__(self) -> None:
        """Check that the hidden units split evenly across attention heads."""
        super().__post_init__()
        if self.n_heads < 1 or self.hidden_size % self.n_heads:
            raise ValueError("hidden_size must be a multiple of n_heads")

    def build_network(self, shape: NetworkShape) -> Network:
        """Build a fusion transformer for static, known and observed inputs."""
        import torch
        from torch import Tensor, nn

        from .network import Network

        c, h, d, _, roles = shape

        class Residual(nn.Module):
            """Gated residual network with optional conditioning by the static embedding."""

            def __init__(self, m: TFT, *, variables: int = 0, conditioned: bool = False):
                super().__init__()
                w = m.hidden_size
                size = variables or w
                n = w * (variables or 1)
                self.encode = nn.Linear(n, w)
                self.context = nn.Linear(w, w, bias=False) if conditioned else None
                self.transform = nn.Sequential(
                    nn.ELU(),
                    nn.Linear(w, w),
                    nn.Dropout(0 if variables else m.dropout),
                    nn.Sequential(nn.Linear(w, 2 * size), nn.GLU()),
                )
                self.skip = nn.Linear(n, size) if variables else nn.Identity()
                self.norm = nn.Identity() if variables == 1 else nn.LayerNorm(size, eps=1e-3)

            def forward(self, x: Tensor, context: Tensor | None = None) -> Tensor:
                state = self.encode(x)
                if self.context is not None and context is not None:
                    state = state + self.context(context)[:, None]
                return self.norm(self.transform(state) + self.skip(x))

        class Select(nn.Module):
            def __init__(self, m: TFT, count: int):
                super().__init__()
                self.selector = Residual(m, variables=count, conditioned=True)
                self.features = nn.ModuleList(Residual(m) for _ in range(count))

            def forward(self, x: Tensor, context: Tensor | None = None) -> Tensor:
                scores = self.selector(x.flatten(-2), context).softmax(-1)
                representations = torch.stack(
                    [net(x[..., i, :]) for i, net in enumerate(self.features)], -1
                )
                return (representations @ scores.unsqueeze(-1)).squeeze(-1)

        class TemporalAttention(nn.Module):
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

        class Embed(nn.Module):
            def __init__(self, count: int, width: int):
                super().__init__()
                self.weights = nn.Parameter(nn.init.xavier_normal_(torch.empty(count, width)))
                self.bias = nn.Parameter(torch.zeros_like(self.weights))

            def forward(self, x: Tensor) -> Tensor:
                return x.unsqueeze(-1) * self.weights + self.bias

        class Skip(nn.Module):
            def __init__(self, w: int):
                super().__init__()
                self.gate = nn.Sequential(nn.Linear(w, 2 * w), nn.GLU())
                self.norm = nn.LayerNorm(w, eps=1e-3)

            def forward(self, x: Tensor, residual: Tensor) -> Tensor:
                return self.norm(self.gate(x) + residual)

        class TemporalFusion(Network):
            """Encode the observed segment and the known future with separate recurrent states."""

            handles_covariates = True

            def __init__(self, m: TFT):
                super().__init__(shape)
                self.w, self.layers = m.hidden_size, m.n_layers
                self.roles = roles
                static, known, observed = roles
                w = self.w
                self.fixed = Embed(static, w) if static else None
                self.plan = Embed(max(1, known), w)
                self.history = Embed(observed, w) if observed else None
                self.target = Embed(1, w)
                if static:
                    self.static_select = Select(m, static)
                    self.condition = nn.ModuleList(Residual(m) for _ in range(2 + 2 * self.layers))
                self.select_past = Select(m, 1 + max(1, known) + observed)
                self.encode = nn.LSTM(w, w, self.layers, batch_first=True)
                self.decode = nn.LSTM(w, w, self.layers, batch_first=True)
                self.select_future = Select(m, max(1, known))
                self.combine = Skip(w)
                self.enrich = Residual(m, conditioned=True)
                self.attend = TemporalAttention(m, c + h)
                self.join = Skip(w)
                self.positionwise = Residual(m)
                self.output = Skip(w)
                self.readout = nn.Linear(w, d)

            def forward(
                self, x: Tensor, mask: Tensor | None = None, cov: Tensor | None = None
            ) -> Tensor:
                b, s, c = x.shape
                y = x.reshape(b * s, c, 1)
                features = (
                    cov.flatten(0, 1) if cov is not None else x.new_empty((b * s, c + self.h, 0))
                )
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

        return TemporalFusion(self)


def tft(trial: Any) -> TFT:
    """Search context, width, dropout and learning rate for TFT.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    TFT
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = tft(trial)
    ...     assert type(model).__name__ == "TFT"
    """
    return TFT(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
