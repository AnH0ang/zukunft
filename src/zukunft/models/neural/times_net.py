"""Two-dimensional convolutions over dominant temporal periods."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from attrs import frozen

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from .network import Network


@frozen(kw_only=True)
class TimesNet(Neural):
    """Two-dimensional convolutions over dominant temporal periods.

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
    top_k
        Number of dominant periods to process in parallel.

    Returns
    -------
    TimesNet
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.TimesNet(context=24, max_updates=10)
    """

    top_k: int = 3

    def build_network(self, shape: NetworkShape) -> Network:
        """Build a convolutional network that folds the history into period grids."""
        import jax
        import jax.numpy as jnp
        from flax import linen as nn
        from jax import Array

        from .network import Network

        spec = self

        class TimesNetNetwork(Network):
            @staticmethod
            def _last_patch(seq: Array, period: Array) -> tuple[Array, Array]:
                # Only the last cell is read out. The two 3x3 convolutions need its
                # 5x5 neighborhood, whose shape stays fixed even for data-dependent periods.
                last = seq.shape[1] - 1
                width = period[:, None, None]
                offsets = jnp.arange(-2, 3)
                row = last // width + offsets[:, None]
                col = last % width + offsets
                index = row * width + col
                inside = (row >= 0) & (row <= last // width) & (col >= 0) & (col < width)
                data = jnp.take(seq, index, axis=1, mode="clip")
                return jnp.where((inside & (index <= last))[..., None], data, 0), inside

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
                width = spec.hidden_size
                seq = nn.Conv(width, (1,))(x.reshape(batch * series, context, 1))
                score = jnp.abs(jnp.fft.rfft(seq, axis=1)).mean(axis=-1)
                if context == 1:
                    freq = jnp.zeros(1, dtype=jnp.int32)
                else:
                    k = min(spec.top_k, context // 2)
                    _, indices = jax.lax.top_k(score.mean(axis=0)[1:], k)
                    freq = indices + 1
                weights = nn.softmax(score[:, freq], axis=1)
                period = context // jnp.maximum(freq, 1)
                grid, inside = self._last_patch(seq, period)
                hidden = nn.Conv(width, (3, 3), padding="VALID")(grid)
                hidden = nn.gelu(hidden, approximate=False)
                hidden = jnp.where(inside[:, 1:-1, 1:-1, None], hidden, 0)
                last = nn.Conv(width, (3, 3), padding="VALID")(hidden)[:, :, 0, 0]
                state = seq[:, -1] + (weights[..., None] * last).sum(axis=1)
                return nn.Dense(self.h * self.d)(state).reshape(batch, series, self.h, self.d)

        return TimesNetNetwork(shape)


def timesnet(trial: Any) -> TimesNet:
    """Search context, width, dropout and learning rate for TimesNet.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    TimesNet
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = timesnet(trial)
    ...     assert type(model).__name__ == "TimesNet"
    """
    return TimesNet(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
