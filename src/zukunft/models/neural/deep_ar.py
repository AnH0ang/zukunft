"""Autoregressive recurrent decoder with a probabilistic head."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from attrs import frozen

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from .network import Network


@frozen(kw_only=True)
class DeepAR(Neural):
    """Autoregressive recurrent decoder with a probabilistic head.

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
    DeepAR
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.DeepAR(context=24, max_updates=10)
    """

    loss: str = "student_t"
    dropout: float = 0.1
    num_lr_decays: int = 3
    _sample_windows = True

    def build_network(self, shape: NetworkShape) -> Network:
        """Build the LSTM that predicts one conditional distribution at a time."""
        import jax.numpy as jnp
        from flax import linen as nn
        from jax import Array

        from .network import Network

        m = self
        mean_index = 1 if m.loss == "student_t" else 0

        class Step(nn.Module):
            """Consume an observed value or the previous conditional mean."""

            training: bool

            @nn.compact
            def __call__(self, carry: tuple, inputs: tuple[Array, ...]) -> tuple[tuple, Array]:
                memory, previous = carry
                observed, value, features = inputs
                level = jnp.where(observed, value, previous)
                hidden = jnp.concatenate((level, features), axis=-1)
                states = []
                for i, state in enumerate(memory):
                    if i:
                        hidden = nn.Dropout(m.dropout)(hidden, deterministic=not self.training)
                    state, hidden = nn.OptimizedLSTMCell(m.hidden_size)(state, hidden)
                    states.append(state)
                params = nn.Dense(shape.outputs)(hidden)
                return (tuple(states), params[:, mean_index : mean_index + 1]), params

        class Autoregression(Network):
            """Fit one-step conditionals and carry the LSTM state through the horizon."""

            handles_covariates = True

            def horizon(self, training: bool) -> int:
                """Fit one step at a time and decode the full horizon at inference."""
                return 1 if training else self.h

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
                stat, known, hist = self.split_covariates(x, cov)
                steps = self.horizon(training)
                length = c + steps - 1
                history = jnp.pad(hist[:, 1:], ((0, 0), (0, steps), (0, 0)))
                future = known[:, 1 : length + 1]
                static = jnp.broadcast_to(stat[:, None], (b * s, length, stat.shape[-1]))
                features = jnp.concatenate((history, future, static), axis=-1)
                observed = jnp.arange(length)[None, :, None] < c
                values = jnp.pad(x.reshape(b * s, c, 1), ((0, 0), (0, steps - 1), (0, 0)))
                zeros = jnp.zeros((b * s, m.hidden_size), x.dtype)
                carry = (((zeros, zeros),) * m.n_layers, jnp.zeros_like(values[:, 0]))
                scan = nn.scan(
                    Step,
                    variable_broadcast="params",
                    split_rngs={"params": False, "dropout": True},
                    in_axes=1,
                    out_axes=1,
                )
                _, params = scan(training)(carry, (observed, values, features))
                return params[:, c - 1 :].reshape(b, s, steps, self.d)

        return Autoregression(shape)


def deepar(trial: Any) -> DeepAR:
    """Search context, width, dropout and learning rate for DeepAR.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    DeepAR
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = deepar(trial)
    ...     assert type(model).__name__ == "DeepAR"
    """
    return DeepAR(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
