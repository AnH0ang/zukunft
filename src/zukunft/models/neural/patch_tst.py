"""Channel-independent attention on temporal patches."""

from __future__ import annotations

from math import gcd
from typing import TYPE_CHECKING, Any, ClassVar

from attrs import Converter, field, frozen, validators

from .base import NetworkShape, Neural, validate_heads

if TYPE_CHECKING:
    from .network import Network


def _heads(value: int | None, model: Any) -> int:
    """Default to the largest power of two up to 16 that divides the hidden width."""
    return gcd(16, model.hidden_size) if value is None else value


@frozen(kw_only=True)
class PatchTST(Neural):
    """Channel-independent attention on temporal patches.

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
    patch_len
        Number of observations in a patch.
    stride
        Spacing of successive patches.
    series_batch_size
        Number of series per minibatch before sampling windows.
    num_lr_decays
        Number of evenly spaced learning rate halvings over max_updates.
    linear_hidden_size
        Width of the feed-forward sublayer in each attention block.

    Returns
    -------
    PatchTST
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.PatchTST(context=24, max_updates=10)
    """

    covariates: ClassVar[bool] = False
    hidden_size: int = 128
    n_heads: int = field(
        default=None, converter=Converter(_heads, takes_self=True), validator=validate_heads
    )
    patch_len: int = field(default=16, validator=validators.gt(0))
    stride: int = field(default=8, validator=validators.gt(0))
    linear_hidden_size: int = field(default=256, validator=validators.gt(0))
    n_layers: int = 3
    learning_rate: float = 1e-4
    dropout: float = 0.2
    scaler: str | None = None
    _sample_windows = True

    def build_network(self, shape: NetworkShape) -> Network:
        """Build a transformer over overlapping patches of each series."""
        from functools import partial

        import jax.numpy as jnp
        from flax import linen as nn
        from jax import Array, lax, random

        from .network import Network

        c, h, d, _, _ = shape
        stride = self.stride
        patch = min(c + stride, self.patch_len)
        count = (c - patch) // stride + 2
        width, heads, layers = self.hidden_size, self.n_heads, self.n_layers
        linear_width, rate = self.linear_hidden_size, self.dropout

        class PatchLayer(nn.Module):
            """Add the preceding layer's attention logits before normalizing the scores."""

            @nn.compact
            def __call__(
                self, x: Array, previous: Array | None, *, training: bool
            ) -> tuple[Array, Array]:
                dim = width // heads
                q, k, v = (
                    nn.DenseGeneral((heads, dim), name=name)(x).swapaxes(1, 2)
                    for name in ("query", "key", "value")
                )
                logits = (q @ k.swapaxes(-1, -2)) * (dim**-0.5)
                if previous is not None:
                    logits = logits + previous
                attended = (nn.softmax(logits) @ v).swapaxes(1, 2).reshape(x.shape)
                drop = nn.Dropout(rate, deterministic=not training)
                projected = drop(nn.Dense(width)(attended))
                x = nn.BatchNorm(use_running_average=not training, momentum=0.9)(
                    x + drop(projected)
                )
                hidden = drop(nn.gelu(nn.Dense(linear_width)(x), approximate=False))
                x = x + drop(nn.Dense(width)(hidden))
                return nn.BatchNorm(use_running_average=not training, momentum=0.9)(x), logits

        class PatchEncoder(Network):
            """Normalize each series, encode overlapping patches and restore the original scale."""

            @nn.compact
            def __call__(
                self,
                x: Array,
                mask: Array | None = None,
                cov: Array | None = None,
                *,
                training: bool = False,
            ) -> Array:
                b, s, _ = x.shape
                level = x[..., -1:]
                scale = lax.stop_gradient(jnp.sqrt(x.var(axis=-1, keepdims=True) + 1e-5))
                z = jnp.pad((x - level) / scale, ((0, 0), (0, 0), (0, stride)), mode="edge")
                indices = jnp.arange(count)[:, None] * stride + jnp.arange(patch)
                patches = z.reshape(b * s, -1)[:, indices]
                initialize = partial(random.uniform, minval=-0.02, maxval=0.02)
                position = self.param("position", initialize, (count, width))
                tokens = nn.Dropout(rate)(
                    nn.Dense(width)(patches) + position, deterministic=not training
                )
                scores = None
                for _ in range(layers):
                    tokens, scores = PatchLayer()(tokens, scores, training=training)
                encoded = tokens.swapaxes(1, 2).reshape(b, s, -1)
                y = nn.Dense(h * d)(encoded) * scale + level
                return y.reshape(b, s, h, d)

        return PatchEncoder(shape)


def patchtst(trial: Any) -> PatchTST:
    """Search context, width, dropout and learning rate for PatchTST.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    PatchTST
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = patchtst(trial)
    ...     assert type(model).__name__ == "PatchTST"
    """
    return PatchTST(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
