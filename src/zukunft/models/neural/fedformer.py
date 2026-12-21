"""Fourier mode mixing with trend decomposition."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from attrs import frozen

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from .network import Network


@frozen(kw_only=True)
class FEDformer(Neural):
    """Fourier mode mixing with trend decomposition.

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
    modes
        Number of low-frequency Fourier modes to retain.

    Returns
    -------
    FEDformer
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.FEDformer(context=24, max_updates=10)
    """

    modes: int = 8

    def build_network(self, shape: NetworkShape) -> Network:
        """Build a Fourier filter for the requested number of frequency modes."""
        import jax.numpy as jnp
        from flax import linen as nn
        from jax import Array, lax

        from .mixing import moving_average
        from .network import Network

        h, d = shape.horizon, shape.outputs
        modes = min(self.modes, shape.context // 2 + 1)

        class FEDformerNetwork(Network):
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
                smooth = moving_average(x)
                spectrum = jnp.fft.rfft(x - smooth)
                weight = self.param("weight", nn.initializers.normal(0.1), (modes, 2))
                filtered = spectrum[..., :modes] * lax.complex(weight[:, 0], weight[:, 1])
                mixed = jnp.fft.irfft(filtered, n=c)
                trend = nn.Dense(h * d, name="trend")(smooth)
                season = nn.Dense(h * d, name="season")(mixed)
                return (trend + season).reshape(b, s, h, d)

        return FEDformerNetwork(shape)


def fedformer(trial: Any) -> FEDformer:
    """Search context, width, dropout and learning rate for FEDformer.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    FEDformer
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = fedformer(trial)
    ...     assert type(model).__name__ == "FEDformer"
    """
    return FEDformer(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
