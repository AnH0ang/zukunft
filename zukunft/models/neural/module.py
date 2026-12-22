"""The Lightning module for training and evaluating one window network."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Self

import lightning.pytorch as L
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import distributions
from .base import _DIST, _DISTRIBUTION_WIDTHS, _QUANTILE, NetworkShape, Neural
from .losses import location_scale, normalize, training_loss
from .windows import draw_windows

if TYPE_CHECKING:
    from lightning.pytorch.utilities.types import OptimizerLRSchedulerConfig


class ForecastModule(L.LightningModule):
    """Train a window network with the selected scaler, loss and optimizer."""

    levels: Tensor

    def __init__(
        self,
        m: Neural,
        c: int,
        h: int,
        s: int,
        inputs: int,
        levels: tuple[float, ...],
        roles: tuple[int, int, int] = (0, 0, 0),
    ):
        super().__init__()
        self.spec = m
        self.c, self.h, self.s = c, h, s
        self.limits: tuple[int, ...] = ()
        self.register_buffer("levels", torch.tensor(levels))
        self.implicit = "implicit" in m.loss
        d = _DISTRIBUTION_WIDTHS.get(m.loss, len(levels) if m.loss in _QUANTILE else 1)
        if self.implicit:
            self.embedding = nn.Linear(16, c)
            d = 1
        self.role_sizes = roles if inputs else (0, 0, 0)
        self.net = m.build_network(NetworkShape(c, h, d, s, self.role_sizes))
        if self.net.handles_covariates:
            inputs = 0
        self.proj = nn.Linear(inputs, 1) if inputs else None
        self.future = nn.Linear(inputs, d) if inputs else None
        if m.scaler == "revin":
            self.gain = nn.Parameter(torch.ones(1, s, 1))
            self.bias = nn.Parameter(torch.zeros(1, s, 1))
        if (projection := getattr(m, "reconciliation", None)) is not None:
            self.register_buffer("project", torch.as_tensor(projection, dtype=torch.float32))

    def __reduce__(self) -> tuple[Callable[..., Self], tuple[object, ...]]:
        """Save weights and settings so pickle can rebuild the model's local network class."""
        return self.from_weights, (
            self.spec,
            self.c,
            self.h,
            self.s,
            self.role_sizes,
            self.limits,
            self.state_dict(),
            self.training,
        )

    @classmethod
    def from_weights(
        cls,
        spec: Neural,
        context: int,
        horizon: int,
        series: int,
        roles: tuple[int, int, int],
        limits: tuple[int, ...],
        weights: Mapping[str, Tensor],
        training: bool = False,
    ) -> Self:
        """Restore the trained network without advancing the caller's random stream."""
        levels = tuple(weights["levels"].tolist())
        with torch.random.fork_rng(devices=[]):
            module = cls(spec, context, horizon, series, sum(roles), levels, roles)
        module.limits = limits
        module.load_state_dict(weights)
        return module.train(training)

    def configure_optimizers(self) -> torch.optim.Adam | OptimizerLRSchedulerConfig:
        """Configure Adam and the optional learning rate halvings."""
        optimizer = torch.optim.Adam(self.parameters(), lr=self.spec.learning_rate, fused=True)
        if not self.spec.num_lr_decays:
            return optimizer
        stride = max(1, self.spec.max_updates // self.spec.num_lr_decays)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=stride, gamma=0.5)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }

    def on_fit_start(self) -> None:
        """Reset the sampling seed after weight initialization."""
        torch.manual_seed(self.spec.seed)

    def window_scale(self, x: Tensor, mask: Tensor | None) -> tuple[Tensor, Tensor]:
        """Estimate location and scale from the available context only."""
        # Standardization uses a masked reduction over a full training window.
        # Pad the forecast region instead of reading targets, even during fitting.
        if self.spec.scaler == "standard":
            h = self.net.horizon
            valid = mask if mask is not None else torch.ones_like(x)
            x, mask = F.pad(x, (0, h)), F.pad(valid, (0, h))
        return location_scale(x, self.spec.scaler, mask)

    def forward(
        self,
        past: Tensor,
        cov: Tensor,
        levels: Tensor | None = None,
        mask: Tensor | None = None,
        scaled: bool = False,
    ) -> Tensor:
        """Encode a batch of windows and return values or distribution parameters."""
        c = past.size(-1)
        loss = self.spec.loss
        center, scale = self.window_scale(past, mask)
        x = normalize(past, center, scale, self.spec.scaler)
        if self.spec.scaler == "revin":
            x = x * self.gain + self.bias
        if self.proj is not None:
            x = x + self.proj(cov[..., :c, :]).squeeze(-1)
        if self.implicit:
            q = self.levels if levels is None else levels
            basis = torch.arange(16, device=x.device) * torch.pi
            latent = F.relu(self.embedding(torch.cos(q[:, None] * basis)))
            tiled = x.unsqueeze(0) * (1 + latent[:, None, None, :])
            values = tiled.flatten(0, 1)
            features = cov.repeat(len(q), 1, 1, 1) if self.net.handles_covariates else None
            predicted = self.net(values, None, features)
            out = predicted.reshape(len(q), *x.shape[:2], -1).movedim(0, -1)
        else:
            out = self.net(x, mask, cov)
        if self.future is not None:
            out = out + self.future(cov[..., c:, :])
        if self.spec.scaler == "revin":
            out = (out - self.bias.unsqueeze(-1)) / self.gain.unsqueeze(-1).clamp_min(1e-5)
        if not scaled:
            if self.spec.scaler == "invariant":
                out = out.clamp(-12, 12).sinh()
            elif self.spec.scaler == "minmax1":
                out = (out + 1) * 0.5
        if loss in _DIST:
            return distributions.parameters(loss, out, center, scale)
        if loss == "isqf":
            out = torch.cat([out[..., :1], distributions.positive(out[..., 1:])], dim=-1).cumsum(-1)
        return out if scaled else out * scale.unsqueeze(-1) + center.unsqueeze(-1)

    def loss(self, batch: Sequence[Tensor]) -> Tensor:
        """Compare predictions and targets in the units required by the loss."""
        x, cov, y, *masks = batch
        hist, target = masks if masks else (None, None)
        levels = torch.rand_like(self.levels) if self.implicit and self.training else self.levels
        scaled = self.spec.loss not in _DIST
        pred = self(x, cov, levels, hist, scaled)
        if scaled:
            shift, scale = self.window_scale(x, hist)
            y = normalize(y, shift, scale, self.spec.scaler)
            x = normalize(x, shift, scale, self.spec.scaler)
        return training_loss(self.spec.loss, pred, y, x, levels, target)

    def training_step(self, batch: Sequence[Tensor], batch_idx: int) -> Tensor:
        """Draw windows from a series batch or score a batch of prepared windows."""
        if len(batch) == 1:
            batch = draw_windows(
                batch[0], self.c, self.net.horizon, self.spec.batch_size, self.limits
            )
        return self.loss(batch)

    def decode(self, output: Tensor, qs: Sequence[float], draw: bool = False) -> Tensor:
        """Return a draw or the point forecast and requested quantiles."""
        loss = self.spec.loss
        if loss in _QUANTILE:
            levels = [round(float(q), 4) for q in self.levels]
            if not set(qs) <= set(levels):
                raise ValueError("Neural quantile loss requires fitting the requested levels")
            point = min(range(len(levels)), key=lambda i: abs(levels[i] - 0.5))
            result = output[..., [point, *[levels.index(q) for q in qs]]]
        elif loss in _DIST:
            result = distributions.forecast(loss, output, qs, draw)
        else:
            if qs:
                raise ValueError("Point losses cannot supply native quantiles")
            result = output
        if hasattr(self, "project"):
            result = torch.einsum("ij,bjhq->bihq", self.project, result)
        return result


class HoldoutModule(ForecastModule):
    """Enable Lightning's validation loop only for training with a holdout."""

    def validation_step(self, batch: tuple[Tensor, Tensor, Tensor], batch_idx: int) -> None:
        """Log the loss on held-out windows for checkpoint selection."""
        self.log("validation", self.loss(batch), batch_size=len(batch[0]))
