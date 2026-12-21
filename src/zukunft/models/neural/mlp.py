"""Feed-forward model over flattened windows."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from attrs import frozen

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from .network import Network


@frozen(kw_only=True)
class MLP(Neural):
    """Feed-forward model over flattened windows.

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
    series_batch_size
        Number of series per minibatch before sampling windows.
    num_lr_decays
        Number of evenly spaced learning rate halvings over max_updates.

    Returns
    -------
    MLP
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.MLP(context=24, max_updates=10)
    """

    _sample_windows = True

    def build_network(self, shape: NetworkShape) -> Network:
        """Build a dense network over the target history and available covariates."""
        import jax.numpy as jnp
        from flax import linen as nn
        from jax import Array

        from .network import Network

        spec = self

        class Perceptron(Network):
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
                batch, series, context = x.shape
                n = batch * series
                stat, known, hist = self.split_covariates(x, cov)
                values = jnp.concatenate(
                    (x.reshape(n, context), hist.reshape(n, -1), known.reshape(n, -1), stat),
                    axis=-1,
                )
                for _ in range(spec.n_layers):
                    values = nn.relu(nn.Dense(spec.hidden_size)(values))
                    values = nn.Dropout(spec.dropout)(values, deterministic=not training)
                return nn.Dense(self.h * self.d)(values).reshape(batch, series, self.h, self.d)

        return Perceptron(shape)


def mlp(trial: Any) -> MLP:
    """Search context, width, dropout and learning rate for MLP.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    MLP
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = mlp(trial)
    ...     assert type(model).__name__ == "MLP"
    """
    return MLP(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
