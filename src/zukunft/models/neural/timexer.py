"""Attention between temporal patches and exogenous series tokens."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, cast

from attrs import field, frozen

from .base import NetworkShape, Neural, validate_heads

if TYPE_CHECKING:
    from .network import Network


@frozen(kw_only=True)
class TimeXer(Neural):
    """Attention between temporal patches and exogenous series tokens.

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

    Returns
    -------
    TimeXer
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.TimeXer(context=24, max_updates=10)
    """

    multivariate: ClassVar[bool] = True
    n_heads: int = field(default=4, validator=validate_heads)
    patch_len: int = 8

    def build_network(self, shape: NetworkShape) -> Network:
        """Build cross-attention between local time patches and series tokens."""
        import jax.numpy as jnp
        from flax import linen as nn
        from jax import Array

        from .attention import Encoder, TimeEmbedding
        from .network import Network

        h, d = shape.horizon, shape.outputs
        width, heads, layers, rate = self.hidden_size, self.n_heads, self.n_layers, self.dropout
        patch = min(shape.context, self.patch_len)

        class TimeXerNetwork(Network):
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
                padded = jnp.pad(x, ((0, 0), (0, 0), (0, -c % patch)), mode="edge")
                tokens = TimeEmbedding(width)(padded.reshape(b * s, -1, patch))
                global_token = self.param(
                    "global_token", nn.initializers.normal(0.02), (1, 1, width)
                )
                tokens = jnp.concatenate(
                    (tokens, jnp.broadcast_to(global_token, (b * s, 1, width))), axis=1
                )
                encoded = Encoder(heads, layers, rate)(tokens, training=training)
                query = encoded[:, -1].reshape(b, s, width)
                other = nn.Dense(width)(x)
                cross = nn.MultiHeadDotProductAttention(num_heads=heads)(query, other)
                out = query + cast(Array, cross)
                return nn.Dense(h * d)(out).reshape(b, s, h, d)

        return TimeXerNetwork(shape)


def timexer(trial: Any) -> TimeXer:
    """Search context, width, dropout and learning rate for TimeXer.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    TimeXer
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = timexer(trial)
    ...     assert type(model).__name__ == "TimeXer"
    """
    return TimeXer(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
