"""Gated temporal fusion with recurrent and attention layers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from attrs import field, frozen

from .base import NetworkShape, Neural, validate_heads

if TYPE_CHECKING:
    from .network import Network


@frozen(kw_only=True)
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

    n_heads: int = field(default=4, validator=validate_heads)
    hidden_size: int = 128
    n_layers: int = 1
    dropout: float = 0.1
    scaler: str | None = "robust"
    _sample_windows = True

    def build_network(self, shape: NetworkShape) -> Network:
        """Build a fusion transformer for static, known and observed inputs."""
        import jax.numpy as jnp
        from flax import linen as nn
        from jax import Array

        from .network import Network
        from .recurrent import StackedRNN

        c, h, d, _, (static, known_count, observed) = shape
        width, heads, layers, rate = self.hidden_size, self.n_heads, self.n_layers, self.dropout

        class Residual(nn.Module):
            """Gated residual network with optional conditioning by the static embedding."""

            variable_count: int = 0

            @nn.compact
            def __call__(self, x: Array, context: Array | None = None, *, training: bool) -> Array:
                size = self.variable_count or width
                state = nn.Dense(width)(x)
                if context is not None:
                    state = state + nn.Dense(width, use_bias=False)(context)[:, None]
                state = nn.Dense(width)(nn.elu(state))
                if not self.variable_count:
                    state = nn.Dropout(rate)(state, deterministic=not training)
                skip = nn.Dense(size)(x) if self.variable_count else x
                out = nn.glu(nn.Dense(2 * size)(state)) + skip
                return out if self.variable_count == 1 else nn.LayerNorm(epsilon=1e-3)(out)

        class Select(nn.Module):
            """Learn a weighted combination of variable-specific representations."""

            @nn.compact
            def __call__(self, x: Array, context: Array | None = None, *, training: bool) -> Array:
                count = x.shape[-2]
                flat = x.reshape(*x.shape[:-2], -1)
                scores = nn.softmax(Residual(count)(flat, context, training=training))
                values = jnp.stack(
                    [Residual()(x[..., i, :], training=training) for i in range(count)], axis=-2
                )
                return (values * scores[..., None]).sum(axis=-2)

        class TemporalAttention(nn.Module):
            """Apply causal attention with a shared value projection across heads."""

            @nn.compact
            def __call__(self, x: Array, *, training: bool) -> Array:
                dim = width // heads
                maps = nn.Dense(2 * width + dim, use_bias=False)(x)
                query, key, value = jnp.split(maps, (width, 2 * width), axis=-1)
                q, k = (v.reshape(*v.shape[:-1], heads, dim) for v in (query, key))
                mask = nn.make_causal_mask(x[..., 0])
                weights = nn.dot_product_attention_weights(q, k, mask=mask)
                decoded = nn.Dense(width, use_bias=False)(weights.mean(axis=1) @ value)
                return nn.Dropout(rate)(decoded, deterministic=not training)

        class Embed(nn.Module):
            """Give each variable its own affine embedding."""

            @nn.compact
            def __call__(self, x: Array) -> Array:
                size = (x.shape[-1], width)
                weights = self.param("weights", nn.initializers.xavier_normal(), size)
                bias = self.param("bias", nn.initializers.zeros, size)
                return x[..., None] * weights + bias

        class Skip(nn.Module):
            """Combine the gated sublayer result with its residual."""

            @nn.compact
            def __call__(self, x: Array, residual: Array) -> Array:
                return nn.LayerNorm(epsilon=1e-3)(nn.glu(nn.Dense(2 * width)(x)) + residual)

        class TemporalFusion(Network):
            """Encode the observed segment and the known future with separate recurrent states."""

            handles_covariates = True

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
                y = x.reshape(b * s, c, 1)
                stat, known, hist = self.split_covariates(x, cov)
                carry = None
                selection = enrich = jnp.zeros((b * s, width), dtype=x.dtype)
                if static:
                    fixed = Select()(Embed()(stat), training=training)
                    selection, enrich, *state = [
                        Residual()(fixed, training=training) for _ in range(2 + 2 * layers)
                    ]
                    hidden, cell = state[:layers], state[layers:]
                    carry = tuple(zip(cell, hidden))
                if not known_count:
                    known = jnp.broadcast_to(y[:, -1:], (b * s, c + h, 1))
                plan = Embed()(known)
                history = [plan[:, :c], Embed()(y)]
                if observed:
                    history.insert(0, Embed()(hist))
                past = Select()(jnp.concatenate(history, axis=-2), selection, training=training)
                future = Select()(plan[:, c:], selection, training=training)
                encoded, memory = StackedRNN(nn.OptimizedLSTMCell, width, layers)(
                    past, carry, training=training
                )
                decoded, _ = StackedRNN(nn.OptimizedLSTMCell, width, layers)(
                    future, memory, training=training
                )
                local = Skip()(
                    jnp.concatenate((encoded, decoded), axis=1),
                    jnp.concatenate((past, future), axis=1),
                )
                rich = Residual()(local, enrich, training=training)
                attended = Skip()(TemporalAttention()(rich, training=training)[:, c:], rich[:, c:])
                out = Skip()(Residual()(attended, training=training), local[:, c:])
                return nn.Dense(d)(out).reshape(b, s, h, d)

        return TemporalFusion(shape)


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
