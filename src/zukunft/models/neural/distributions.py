"""Distribution parameters, likelihoods, quantiles and draws for neural forecasts."""

from __future__ import annotations

from collections.abc import Sequence

import jax.numpy as jnp
import numpy as np
from jax import Array, nn, random
from jax.scipy import special, stats

_MIXTURES = {"gmm": "normal", "pmm": "poisson", "nbmm": "negative_binomial"}


def positive(x: Array) -> Array:
    """Map unconstrained outputs to strictly positive values with softplus."""
    return nn.softplus(x) + 1e-5


def parameters(loss: str, out: Array, center: Array, scale: Array) -> Array:
    """Map unconstrained outputs into distribution parameters in the original units."""
    if loss == "normal":
        mean, std = jnp.moveaxis(out, -1, 0)
        return jnp.stack((mean * scale + center, (nn.softplus(std) + 0.2) * scale), -1)
    if loss == "student_t":
        df, mean, std = jnp.moveaxis(out, -1, 0)
        return jnp.stack(
            (mean * scale + center, (nn.softplus(std) + 0.1) * scale, 3 + nn.softplus(df)), -1
        )
    shift = center[..., None]
    unit = scale[..., None]
    if loss in ("tweedie", "poisson", "negative_binomial"):
        return jnp.concatenate([positive(out[..., :1] * unit + shift), positive(out[..., 1:])], -1)

    means = out[..., 3:6] * unit + shift
    widths = positive(out[..., 6:])
    if loss == "gmm":
        return jnp.concatenate([out[..., :3], means, widths * unit], -1)
    return jnp.concatenate([out[..., :3], positive(means), widths], -1)


def log_prob(loss: str, x: Array, y: Array) -> Array:
    """Evaluate the log likelihood, marginalizing mixture membership in log space."""
    if loss in _MIXTURES:
        components = x[..., 3:].reshape(*x.shape[:-1], -1, 3).swapaxes(-1, -2)
        scores = log_prob(_MIXTURES[loss], components, y[..., None])
        return special.logsumexp(nn.log_softmax(x[..., :3]) + scores, axis=-1)
    mean = x[..., 0]
    if loss == "normal":
        return stats.norm.logpdf(y, mean, x[..., 1])
    if loss == "student_t":
        return stats.t.logpdf(y, x[..., 2], mean, x[..., 1])
    if loss == "poisson":
        return stats.poisson.logpmf(y, mean)
    # Negative binomial parameterized by mean and dispersion. Working with
    # logits keeps both tails finite when the success probability rounds to 1.
    dispersion = x[..., 1]
    logits = jnp.log(mean) - jnp.log(dispersion)
    return (
        special.gammaln(y + dispersion)
        - special.gammaln(dispersion)
        - special.gammaln(y + 1)
        + dispersion * nn.log_sigmoid(-logits)
        + y * nn.log_sigmoid(logits)
    )


def sample(loss: str, x: Array, key: Array, count: int) -> Array:
    """Sample independent draws along a leading axis."""
    shape = (count, *x.shape[:-1])
    if loss in _MIXTURES:
        key, choices = random.split(key)
        index = random.categorical(choices, x[..., :3], shape=shape)
        components = x[..., 3:].reshape(*x.shape[:-1], -1, 3)
        x = jnp.take_along_axis(components[None], index[..., None, None], axis=-1)[..., 0]
        loss = _MIXTURES[loss]
    mean = x[..., 0]
    if loss == "normal":
        return mean + x[..., 1] * random.normal(key, shape)
    if loss == "student_t":
        return mean + x[..., 1] * random.t(key, x[..., 2], shape)
    if loss == "tweedie":
        # Compound Poisson with unit dispersion and variance power 1.5.
        key, counts = random.split(key)
        root = jnp.sqrt(mean)
        n = random.poisson(counts, 2 * root, shape)
        return jnp.where(n > 0, random.gamma(key, jnp.maximum(n, 1)) * root / 2, 0)
    if loss == "negative_binomial":
        key, rates = random.split(key)
        mean = random.gamma(rates, x[..., 1], shape) * mean / x[..., 1]
    return random.poisson(key, mean, shape).astype(x.dtype)


def forecast(loss: str, output: Array, qs: Sequence[float], key: Array, draw: bool) -> Array:
    """Return one sample or the distribution mean followed by requested quantiles."""
    if draw:
        return sample(loss, output, key, 1)[0, ..., None]
    if loss in _MIXTURES:
        point = jnp.sum(nn.softmax(output[..., :3]) * output[..., 3:6], -1, keepdims=True)
    else:
        point = output[..., :1]
    if not qs:
        return point
    if loss == "normal":
        quantiles = point + output[..., 1:2] * special.ndtri(jnp.asarray(qs))
    elif loss in ("student_t", "poisson", "negative_binomial"):
        from scipy import stats as scipy_stats

        pars = np.asarray(output)
        p = np.asarray(qs)
        mean = pars[..., :1]
        if loss == "student_t":
            quant = scipy_stats.t.ppf(p, pars[..., 2:3], loc=mean, scale=pars[..., 1:2])
        elif loss == "poisson":
            quant = scipy_stats.poisson.ppf(p, mean)
        else:
            dispersion = pars[..., 1:2]
            quant = scipy_stats.nbinom.ppf(p, dispersion, dispersion / (mean + dispersion))
        quantiles = jnp.asarray(quant, dtype=output.dtype)
    else:
        draws = sample(loss, output, key, 1024)
        quantiles = jnp.moveaxis(jnp.quantile(draws, jnp.asarray(qs), axis=0), 0, -1)
    return jnp.concatenate([point, quantiles], axis=-1)
