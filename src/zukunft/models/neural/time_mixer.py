"""Mix trend and seasonal signals at multiple temporal resolutions."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from attrs import frozen

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from .network import Network


@frozen(kw_only=True)
class TimeMixer(Neural):
    """Mix trend and seasonal signals at multiple temporal resolutions.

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
    scales
        Number of temporal resolutions separated by powers of two.

    Returns
    -------
    TimeMixer
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.TimeMixer(context=24, max_updates=10)
    """

    multivariate: ClassVar[bool] = True
    scales: int = 3

    def build_network(self, shape: NetworkShape) -> Network:
        """Build trend and residual projections at several time scales."""
        import jax.numpy as jnp
        from flax import linen as nn
        from jax import Array

        from .mixing import dense_block, moving_average
        from .network import Network

        spec = self

        class TimeMixerNetwork(Network):
            @nn.compact
            def __call__(
                self,
                x: Array,
                mask: Array | None = None,
                cov: Array | None = None,
                *,
                training: bool = False,
            ) -> Array:
                outputs = self.h * self.d
                result = jnp.zeros((*x.shape[:2], outputs), dtype=x.dtype)
                for j in range(spec.scales):
                    width = 2**j
                    values = nn.avg_pool(
                        x.swapaxes(1, 2),
                        (width,),
                        strides=(width,),
                        padding=((0, -x.shape[-1] % width),),
                        count_include_pad=False,
                    ).swapaxes(1, 2)
                    smooth = moving_average(values, 3)
                    trend = nn.Dense(outputs)(smooth)
                    residual = dense_block(values - smooth, spec, outputs, training)
                    result = result + trend + residual
                return result.reshape(*x.shape[:2], self.h, self.d)

        return TimeMixerNetwork(shape)


def timemixer(trial: Any) -> TimeMixer:
    """Search context, width, dropout and learning rate for TimeMixer.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    TimeMixer
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = timemixer(trial)
    ...     assert type(model).__name__ == "TimeMixer"
    """
    return TimeMixer(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
