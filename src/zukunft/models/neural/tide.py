"""Residual dense encoder with a temporal decoder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from .network import Network


@dataclass(frozen=True, kw_only=True)
class TiDE(Neural):
    """Residual dense encoder with a temporal decoder.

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
    decoder_size
        Width of the representation at each future step.
    decoder_layers
        Depth of the dense decoder.
    temporal_decoder_size
        Width of the per-step prediction head.
    temporal_width
        Width of the projected temporal covariates.
    layernorm
        Whether to normalize each residual block.
    series_batch_size
        Number of series per minibatch before sampling windows.
    num_lr_decays
        Number of evenly spaced learning rate halvings over max_updates.

    Returns
    -------
    TiDE
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.TiDE(context=24, max_updates=10)
    """

    decoder_size: int = 32
    decoder_layers: int = 1
    temporal_decoder_size: int = 128
    temporal_width: int = 4
    layernorm: bool = True
    n_layers: int = 1
    dropout: float = 0.3
    _sample_windows = True

    def __post_init__(self) -> None:
        """Check decoder dimensions and temporal projection widths."""
        super().__post_init__()
        if (
            min(
                self.decoder_size,
                self.decoder_layers,
                self.temporal_decoder_size,
                self.temporal_width,
            )
            < 1
        ):
            raise ValueError("TiDE decoder and temporal dimensions must be positive")

    def build_network(self, shape: NetworkShape) -> Network:
        """Build a residual encoder with a temporal decoder shared across steps."""
        import torch
        from torch import Tensor, nn

        from .network import Network

        c, h, d, _, roles = shape

        class DenseResidual(nn.Module):
            def __init__(self, n: int, w: int, d: int, m: TiDE):
                super().__init__()
                self.main = nn.Sequential(
                    nn.Linear(n, w), nn.ReLU(), nn.Linear(w, d), nn.Dropout(m.dropout)
                )
                self.skip = nn.Linear(n, d)
                self.norm = nn.LayerNorm(d) if m.layernorm else nn.Identity()

            def forward(self, x: Tensor) -> Tensor:
                return self.norm(self.main(x) + self.skip(x))

        class DenseTemporal(Network):
            """Compress whole windows, then decode one representation per horizon step."""

            handles_covariates = True

            def __init__(self, m: TiDE):
                super().__init__(shape)
                self.roles = roles
                stat, known, hist = roles
                w = m.hidden_size
                past = m.temporal_width if hist else 0
                future = m.temporal_width if known else 0
                self.hist = DenseResidual(hist, w, past, m) if hist else nn.Identity()
                self.plan = DenseResidual(known, w, future, m) if known else nn.Identity()
                size = c * (1 + past) + (c + h) * future + stat
                encoder = [DenseResidual(size if i == 0 else w, w, w, m) for i in range(m.n_layers)]
                decoder = [DenseResidual(w, w, w, m) for _ in range(m.decoder_layers - 1)]
                self.layers = nn.Sequential(
                    *encoder, *decoder, DenseResidual(w, w, h * m.decoder_size, m)
                )
                self.time_head = DenseResidual(
                    m.decoder_size + future, m.temporal_decoder_size, d, m
                )
                self.skip = nn.Linear(c, h * d)

            def forward(
                self, x: Tensor, mask: Tensor | None = None, cov: Tensor | None = None
            ) -> Tensor:
                b, s, c = x.shape
                data = cov.flatten(0, 1) if cov is not None else x.new_empty((b * s, c + self.h, 0))
                stat, known, hist = data.split(self.roles, -1)
                stat, hist = stat[:, c - 1], hist[:, :c]
                values = x.flatten(0, 1)
                baseline = self.skip(values).unflatten(-1, (self.h, self.d))
                plan = self.plan(known)
                inputs = torch.cat((values, self.hist(hist).flatten(1), plan.flatten(1), stat), -1)
                latent = self.layers(inputs).unflatten(-1, (self.h, -1))
                residual = self.time_head(torch.cat((latent, plan[:, -self.h :]), -1))
                return (baseline + residual).unflatten(0, x.shape[:2])

        return DenseTemporal(self)


def tide(trial: Any) -> TiDE:
    """Search context, width, dropout and learning rate for TiDE.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    TiDE
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = tide(trial)
    ...     assert type(model).__name__ == "TiDE"
    """
    return TiDE(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
