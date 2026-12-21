"""Self-attention over time with positional embeddings."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from attrs import field, frozen

from .base import NetworkShape, Neural, validate_heads

if TYPE_CHECKING:
    from .network import Network


@frozen(kw_only=True)
class VanillaTransformer(Neural):
    """Self-attention over time with positional embeddings.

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
    VanillaTransformer
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.VanillaTransformer(context=24, max_updates=10)
    """

    n_heads: int = field(default=4, validator=validate_heads)

    def build_network(self, shape: NetworkShape) -> Network:
        """Build a transformer that averages encoded time steps."""
        from flax import linen as nn
        from jax import Array

        from .attention import Encoder, TimeEmbedding
        from .network import Network

        h, d = shape.horizon, shape.outputs
        width, heads, layers, rate = self.hidden_size, self.n_heads, self.n_layers, self.dropout

        class VanillaTransformerNetwork(Network):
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
                out = Encoder(heads, layers, rate)(tokens, training=training).mean(axis=1)
                return nn.Dense(h * d)(out).reshape(b, s, h, d)

        return VanillaTransformerNetwork(shape)


def vanillatransformer(trial: Any) -> VanillaTransformer:
    """Search context, width, dropout and learning rate for VanillaTransformer.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    VanillaTransformer
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = vanillatransformer(trial)
    ...     assert type(model).__name__ == "VanillaTransformer"
    """
    return VanillaTransformer(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
