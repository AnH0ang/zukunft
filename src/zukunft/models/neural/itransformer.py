"""Cross-channel attention with one token for each series."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from attrs import field, frozen

from .base import NetworkShape, Neural, validate_heads

if TYPE_CHECKING:
    from .network import Network


@frozen(kw_only=True)
class iTransformer(Neural):
    """Cross-channel attention with one token for each series.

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
    iTransformer
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.iTransformer(context=24, max_updates=10)
    """

    multivariate: ClassVar[bool] = True
    n_heads: int = field(default=4, validator=validate_heads)

    def build_network(self, shape: NetworkShape) -> Network:
        """Build a transformer with one token per series."""
        from flax import linen as nn
        from jax import Array

        from .attention import Encoder
        from .network import Network

        h, d = shape.horizon, shape.outputs
        width, heads, layers, rate = self.hidden_size, self.n_heads, self.n_layers, self.dropout

        class iTransformerNetwork(Network):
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
                tokens = nn.Dense(width)(x)
                out = Encoder(heads, layers, rate)(tokens, training=training)
                return nn.Dense(h * d)(out).reshape(b, s, h, d)

        return iTransformerNetwork(shape)


def itransformer(trial: Any) -> iTransformer:
    """Search context, width, dropout and learning rate for iTransformer.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    iTransformer
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = itransformer(trial)
    ...     assert type(model).__name__ == "iTransformer"
    """
    return iTransformer(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
