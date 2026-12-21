"""Masked temporal normalization and neural forecasting objectives."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from .base import _QUANTILE
from .distributions import distribution


def location_scale(
    x: Tensor, method: str | None, mask: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    """Compute one location and scale per series, ignoring unavailable observations."""
    if method is None:
        return torch.zeros_like(x[..., :1]), torch.ones_like(x[..., :1])
    valid = ~x.isnan()
    if mask is not None:
        valid = valid & (mask >= 1)
    if method in ("minmax", "minmax1"):
        empty = ~valid.any(-1, keepdim=True)
        center = x.masked_fill(~valid, torch.inf).amin(-1, True).masked_fill(empty, 0)
        high = x.masked_fill(~valid, -torch.inf).amax(-1, True).masked_fill(empty, 1)
        scale = high - center
    else:
        observed = x.masked_fill(~valid, torch.nan)
        center = observed.nanmean(-1, True).nan_to_num()
        scale = (observed - center).square().nanmean(-1, True).nan_to_num().sqrt()
        if method in ("robust", "invariant"):
            center = observed.nanmedian(-1, True).values.nan_to_num()
            mad = (observed - center).abs().nanmedian(-1, True).values.nan_to_num()
            scale = torch.where(mad > 0, mad, scale * 0.6744897501960817)
    return center, torch.where(scale == 0, 1.0, scale) + 1e-6


def normalize(x: Tensor, center: Tensor, scale: Tensor, method: str | None) -> Tensor:
    """Apply the fitted window scale and any nonlinear rescaling."""
    z = (x - center) / scale
    if method == "minmax1":
        return z * 2 - 1
    return z.asinh() if method == "invariant" else z


def safe_divide(x: Tensor, denom: Tensor) -> Tensor:
    """Divide elementwise, assigning zero where the denominator is zero."""
    zero = denom == 0
    return (x / denom.masked_fill(zero, 1)).masked_fill(zero, 0)


def training_loss(
    loss: str, forecast: Tensor, y: Tensor, past: Tensor, levels: Tensor, mask: Tensor | None = None
) -> Tensor:
    """Reduce over available targets, giving each quantile equal weight."""
    weights = torch.ones_like(y) if mask is None else mask.to(y)
    y = y.masked_fill(weights == 0, 0.0)
    delta = y - forecast[..., 0]
    if loss in _QUANTILE:
        errors = y.unsqueeze(-1) - forecast
        positive = errors.clamp_min(0) * levels
        negative = (-errors).clamp_min(0) * (1 - levels)
        values = positive + negative
        if loss.startswith("huber"):
            values = F.huber_loss(values, torch.zeros_like(values), reduction="none")
        values = values.mean(-1)
    elif loss in ("mse", "rmse"):
        values = delta.square()
    elif loss == "mae":
        values = delta.abs()
    elif loss == "mape":
        values = safe_divide(delta.abs(), y.abs())
    elif loss == "smape":
        values = safe_divide(2 * delta.abs(), forecast[..., 0].abs() + y.abs())
    elif loss == "mase":
        values = safe_divide(delta.abs(), past.diff(dim=-1).abs().mean(-1, True))
    elif loss == "huber":
        values = F.huber_loss(delta, torch.zeros_like(y), reduction="none")
    elif loss == "tukey":
        deviation = past - past.nanmean(-1, True)
        sd = deviation.square().nanmean(-1, True).sqrt()
        residual = delta.abs() / torch.where(sd > 0, sd, 1.0)
        u = (residual / 4.685).clamp_max(1).square()
        values = torch.where(
            residual.isinf(), residual, (4.685**2 / 6) * u * (3 - 3 * u + u.square())
        )
    elif loss == "tweedie":
        root = forecast[..., 0].sqrt()
        values = 2 * y / root + 2 * root
    else:
        values = -distribution(loss, forecast).log_prob(y)
    reduced = (values.masked_fill(weights == 0, 0) * weights).sum() / weights.sum().clamp_min(1)
    return reduced.sqrt() if loss == "rmse" else reduced
