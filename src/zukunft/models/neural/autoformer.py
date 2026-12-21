"""Seasonal decomposition with lag autocorrelation mixing."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from attrs import frozen

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from .network import Network


@frozen(kw_only=True)
class Autoformer(Neural):
    """Seasonal decomposition with lag autocorrelation mixing.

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
    kernel_size
        Number of time steps in each filter.

    Returns
    -------
    Autoformer
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.Autoformer(context=24, max_updates=10)
    """

    kernel_size: int = 5

    def build_network(self, shape: NetworkShape) -> Network:
        """Build an encoder that combines residuals at high-autocorrelation lags."""
        import math

        import jax.numpy as jnp
        from flax import linen as nn
        from jax import Array, lax

        from .mixing import moving_average
        from .network import Network

        h, d = shape.horizon, shape.outputs
        kernel = self.kernel_size

        class AutoformerNetwork(Network):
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
                smooth = moving_average(x, kernel)
                residual = x - smooth
                spectrum = jnp.fft.rfft(residual)
                corr = jnp.fft.irfft(spectrum.conj() * spectrum, n=c)
                values, indices = lax.top_k(corr, math.ceil(math.log(c + 1)))
                delays = (jnp.arange(c) - indices[..., None]) % c
                rolled = jnp.take_along_axis(residual[..., None, :], delays, axis=-1)
                mixed = (rolled * nn.softmax(values)[..., None]).sum(axis=-2)
                trend = nn.Dense(h * d, name="trend")(smooth)
                season = nn.Dense(h * d, name="season")(mixed)
                return (trend + season).reshape(b, s, h, d)

        return AutoformerNetwork(shape)


def autoformer(trial: Any) -> Autoformer:
    """Search context, width, dropout and learning rate for Autoformer.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    Autoformer
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = autoformer(trial)
    ...     assert type(model).__name__ == "Autoformer"
    """
    return Autoformer(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
