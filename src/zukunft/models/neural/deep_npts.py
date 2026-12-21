"""Nonparametric neural distribution on past observations."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from attrs import frozen

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from .network import Network


@frozen(kw_only=True)
class DeepNPTS(Neural):
    """Nonparametric neural distribution on past observations.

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

    Returns
    -------
    DeepNPTS
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.DeepNPTS(context=24, max_updates=10)
    """

    def build_network(self, shape: NetworkShape) -> Network:
        """Build a network that learns a weighted average of past values for each step."""
        from flax import linen as nn
        from jax import Array

        from .network import Network

        m = self

        class DeepNPTSNetwork(Network):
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
                values = x
                for _ in range(m.n_layers):
                    values = nn.gelu(nn.Dense(m.hidden_size)(values), approximate=False)
                    values = nn.Dropout(m.dropout)(values, deterministic=not training)
                logits = nn.Dense(c * self.h * self.d)(values)
                weights = nn.softmax(logits.reshape(b, s, self.h, self.d, c), axis=-1)
                return (weights * x[:, :, None, None, :]).sum(axis=-1)

        return DeepNPTSNetwork(shape)


def deepnpts(trial: Any) -> DeepNPTS:
    """Search context, width, dropout and learning rate for DeepNPTS.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    DeepNPTS
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = deepnpts(trial)
    ...     assert type(model).__name__ == "DeepNPTS"
    """
    return DeepNPTS(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
