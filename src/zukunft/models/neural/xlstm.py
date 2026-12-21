"""Stabilized exponential-gate recurrent memory."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from attrs import frozen

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from .network import Network


@frozen(kw_only=True)
class xLSTM(Neural):
    """Stabilized exponential-gate recurrent memory.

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
    xLSTM
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.xLSTM(context=24, max_updates=10)
    """

    def build_network(self, shape: NetworkShape) -> Network:
        """Build an LSTM with exponential gates and a running normalizer."""
        import jax.numpy as jnp
        from flax import linen as nn
        from jax import Array

        from .network import Network

        width = self.hidden_size

        class Cell(nn.Module):
            @nn.compact
            def __call__(
                self, carry: tuple[Array, ...], value: Array
            ) -> tuple[tuple[Array, ...], None]:
                last, cell, normalizer, scale = carry
                gates = nn.Dense(4 * width)(jnp.concatenate((value, last), axis=-1))
                i, f, z, o = jnp.split(gates, 4, axis=-1)
                new_scale = jnp.maximum(f + scale, i)
                forget = jnp.exp(f + scale - new_scale)
                write = jnp.exp(i - new_scale)
                cell = forget * cell + write * jnp.tanh(z)
                normalizer = forget * normalizer + write
                last = nn.sigmoid(o) * cell / jnp.maximum(normalizer, 1e-6)
                return (last, cell, normalizer, new_scale), None

        class xLSTMNetwork(Network):
            @nn.compact
            def __call__(
                self,
                x: Array,
                mask: Array | None = None,
                cov: Array | None = None,
                *,
                training: bool = False,
            ) -> Array:
                scan = nn.scan(
                    Cell, variable_broadcast="params", split_rngs={"params": False}, in_axes=2
                )
                zeros = jnp.zeros((*x.shape[:2], width), x.dtype)
                (last, *_), _ = scan()((zeros,) * 4, x[..., None])
                out = nn.Dense(self.h * self.d)(last)
                return out.reshape(*x.shape[:2], self.h, self.d)

        return xLSTMNetwork(shape)


def xlstm(trial: Any) -> xLSTM:
    """Search context, width, dropout and learning rate for xLSTM.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    xLSTM
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = xlstm(trial)
    ...     assert type(model).__name__ == "xLSTM"
    """
    return xLSTM(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
