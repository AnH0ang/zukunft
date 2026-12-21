"""Sparse query attention with temporal distillation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from attrs import field, frozen

from .base import NetworkShape, Neural, validate_heads

if TYPE_CHECKING:
    from .network import Network


@frozen(kw_only=True)
class Informer(Neural):
    """Sparse query attention with temporal distillation.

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

    Returns
    -------
    Informer
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.Informer(context=24, max_updates=10)
    """

    n_heads: int = field(default=4, validator=validate_heads)

    def build_network(self, shape: NetworkShape) -> Network:
        """Build a transformer that selects time steps by their attention scores."""
        import math

        import jax.numpy as jnp
        from flax import linen as nn
        from jax import Array, lax

        from .attention import Encoder, TimeEmbedding
        from .network import Network

        h, d = shape.horizon, shape.outputs
        width, heads, layers, rate = self.hidden_size, self.n_heads, self.n_layers, self.dropout

        class InformerNetwork(Network):
            @nn.compact
            def __call__(
                self,
                x: Array,
                mask: Array | None = None,
                cov: Array | None = None,
                *,
                training: bool = False,
            ) -> Array:
                b, s, c = x.shape
                tokens = TimeEmbedding(width)(x.reshape(b * s, c, 1))
                count = min(c, max(2, math.ceil(math.log(c + 1)) * 2))
                sample = tokens[:, :: max(1, c // count)]
                scores = tokens @ sample.swapaxes(-1, -2)
                spread = scores.max(axis=-1) - scores.mean(axis=-1)
                salient = jnp.sort(lax.top_k(spread, count)[1], axis=1)
                sparse = jnp.take_along_axis(tokens, salient[..., None], axis=1)
                state = Encoder(heads, layers, rate)(sparse, training=training)
                out = nn.max_pool(state, (2,), strides=(2,), padding="SAME").mean(axis=1)
                return nn.Dense(h * d)(out).reshape(b, s, h, d)

        return InformerNetwork(shape)


def informer(trial: Any) -> Informer:
    """Search context, width, dropout and learning rate for Informer.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    Informer
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = informer(trial)
    ...     assert type(model).__name__ == "Informer"
    """
    return Informer(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
