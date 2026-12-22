"""Distribution parameters, likelihoods, quantiles and draws for neural forecasts."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch import Tensor
from torch.distributions import (
    Categorical,
    Distribution,
    MixtureSameFamily,
    NegativeBinomial,
    Normal,
    Poisson,
    StudentT,
)
from torch.nn import functional as F


def positive(x: Tensor) -> Tensor:
    """Map unconstrained outputs to strictly positive values with softplus."""
    return F.softplus(x) + 1e-5


def parameters(loss: str, out: Tensor, center: Tensor, scale: Tensor) -> Tensor:
    """Map unconstrained outputs into distribution parameters in the original units."""
    if loss == "normal":
        mean, std = out.unbind(-1)
        return torch.stack((mean * scale + center, (F.softplus(std) + 0.2) * scale), -1)
    if loss == "student_t":
        df, mean, std = out.unbind(-1)
        return torch.stack(
            (mean * scale + center, (F.softplus(std) + 0.1) * scale, 3 + F.softplus(df)), -1
        )
    shift = center.unsqueeze(-1)
    unit = scale.unsqueeze(-1)
    if loss in ("tweedie", "poisson", "negative_binomial"):
        return torch.cat([positive(out[..., :1] * unit + shift), positive(out[..., 1:])], dim=-1)

    means = out[..., 3:6] * unit + shift
    widths = positive(out[..., 6:])
    if loss == "gmm":
        return torch.cat([out[..., :3], means, widths * unit], dim=-1)
    return torch.cat([out[..., :3], positive(means), widths], dim=-1)


def distribution(loss: str, x: Tensor) -> Distribution:
    """Construct the PyTorch likelihood for one set of predicted parameters."""
    if loss == "normal":
        return Normal(x[..., 0], x[..., 1])
    if loss == "student_t":
        return StudentT(x[..., 2], x[..., 0], x[..., 1])
    if loss == "poisson":
        return Poisson(x[..., 0])
    if loss == "negative_binomial":
        return NegativeBinomial(x[..., 1], logits=x[..., 0].log() - x[..., 1].log())
    weights = Categorical(logits=x[..., :3])
    if loss == "gmm":
        components = Normal(x[..., 3:6], x[..., 6:])
    elif loss == "pmm":
        components = Poisson(x[..., 3:6])
    else:
        components = NegativeBinomial(x[..., 6:], logits=x[..., 3:6].log() - x[..., 6:].log())
    return MixtureSameFamily(weights, components)


def forecast(loss: str, output: Tensor, qs: Sequence[float], draw: bool) -> Tensor:
    """Return one sample or the distribution mean followed by requested quantiles."""
    if loss == "tweedie":
        # Compound Poisson with unit dispersion and variance power 1.5.
        mean = output[..., 0]
        if not draw and not qs:
            return mean.unsqueeze(-1)
        n = Poisson(2 * mean.sqrt()).sample((1 if draw else 1024,))
        draws = torch.where(
            n > 0, torch.distributions.Gamma(n.clamp_min(1), 2 / mean.sqrt()).sample(), 0
        )
        if draw:
            return draws[0].unsqueeze(-1)
        q = torch.quantile(draws, output.new_tensor(qs), dim=0)
        return torch.cat([mean.unsqueeze(-1), q.movedim(0, -1)], dim=-1)

    law = distribution(loss, output)
    if draw:
        return law.sample((1,))[0].unsqueeze(-1)
    point = law.mean.unsqueeze(-1)
    if not qs:
        return point
    if loss == "normal":
        q = law.icdf(output.new_tensor(qs)[:, None, None, None])
    elif loss in ("student_t", "poisson", "negative_binomial"):
        from scipy import stats

        pars = output.detach().cpu().numpy()
        p = np.asarray(qs)[:, None, None, None]
        if loss == "student_t":
            quant = stats.t.ppf(p, pars[..., 2], loc=pars[..., 0], scale=pars[..., 1])
        elif loss == "poisson":
            quant = stats.poisson.ppf(p, pars[..., 0])
        else:
            quant = stats.nbinom.ppf(p, pars[..., 1], pars[..., 1] / (pars[..., 0] + pars[..., 1]))
        q = torch.as_tensor(quant, device=output.device, dtype=output.dtype)
    else:
        q = torch.quantile(law.sample((1024,)), output.new_tensor(qs), dim=0)
    return torch.cat([point, q.movedim(0, -1)], dim=-1)
