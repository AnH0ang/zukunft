"""Graph spectral and temporal Fourier filtering."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from attrs import frozen

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from .network import Network


@frozen(kw_only=True)
class StemGNN(Neural):
    """Graph spectral and temporal Fourier filtering.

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
    StemGNN
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.StemGNN(context=24, max_updates=10)
    """

    multivariate: ClassVar[bool] = True

    def build_network(self, shape: NetworkShape) -> Network:
        """Build a spectral filter over a learned graph of the series."""
        import jax.numpy as jnp
        from flax import linen as nn
        from jax import Array

        from .mixing import moving_average
        from .network import Network

        spec = self

        class StemGNNNetwork(Network):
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
                smooth = moving_average(x)
                nodes = self.param(
                    "nodes",
                    nn.initializers.normal(spec.hidden_size**-0.5),
                    (series, spec.hidden_size),
                )
                adjacency = nn.softmax(nodes @ nodes.T, axis=1)
                adjacency = (adjacency + adjacency.T) / 2
                laplacian = jnp.diag(adjacency.sum(axis=1)) - adjacency
                _, vectors = jnp.linalg.eigh(laplacian)
                graph = (vectors.T @ (x - smooth)).swapaxes(1, 2)
                residual = nn.Dense(series)(graph).swapaxes(1, 2)
                spectrum = jnp.fft.rfft(residual)
                weight = self.param("weight", nn.initializers.normal(0.1), (context // 2 + 1, 2))
                filtered = spectrum * (weight[:, 0] + 1j * weight[:, 1])
                mixed = vectors @ jnp.fft.irfft(filtered, n=context)
                trend = nn.Dense(self.h * self.d, name="trend")(smooth)
                season = nn.Dense(self.h * self.d, name="season")(mixed)
                return (trend + season).reshape(batch, series, self.h, self.d)

        return StemGNNNetwork(shape)


def stemgnn(trial: Any) -> StemGNN:
    """Search context, width, dropout and learning rate for StemGNN.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    StemGNN
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = stemgnn(trial)
    ...     assert type(model).__name__ == "StemGNN"
    """
    return StemGNN(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
