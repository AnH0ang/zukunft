"""Hierarchical interpolation with multiresolution residual stacks."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from attrs import converters, field, frozen

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from .network import Network


@frozen(kw_only=True)
class NHITS(Neural):
    """Hierarchical interpolation with multiresolution residual stacks.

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
    pool_sizes
        Pooling widths from coarse to fine. Use one for the original resolution.
    downsample
        Horizon reduction factors before interpolation. Defaults to successive
        powers of two ending at one.
    series_batch_size
        Number of series per minibatch before sampling windows.
    num_lr_decays
        Number of evenly spaced learning rate halvings over max_updates.

    Returns
    -------
    NHITS
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.NHITS(context=24, max_updates=10)
    """

    pool_sizes: tuple[int, ...] = field(default=(2, 2, 1), converter=tuple)
    downsample: tuple[int, ...] | None = field(default=None, converter=converters.optional(tuple))
    hidden_size: int = 512
    n_layers: int = 3
    scaler: str | None = None
    num_lr_decays: int = 3
    _sample_windows = True

    def __attrs_post_init__(self) -> None:
        """Validate the pooling widths and the corresponding horizon reductions."""
        super().__attrs_post_init__()
        if not self.pool_sizes or min(self.pool_sizes) < 1:
            raise ValueError("pool_sizes must be non-empty with positive widths")
        if self.downsample is not None and (
            len(self.pool_sizes) != len(self.downsample) or min(self.downsample) < 1
        ):
            raise ValueError("downsample must specify a positive factor per pooling width")

    def build_network(self, shape: NetworkShape) -> Network:
        """Build interpolation blocks at the configured pooling resolutions."""
        import jax.numpy as jnp
        from flax import linen as nn
        from jax import Array, image

        from .nbeats import _coefficients
        from .network import Network

        m = self
        factors = m.downsample or tuple(2**i for i in reversed(range(len(m.pool_sizes))))

        class NHITSNetwork(Network):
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
                residual = x[..., ::-1]
                total = residual[..., :1, None]
                for pool, factor in zip(m.pool_sizes, factors, strict=True):
                    # Right padding includes a final partial pooling window.
                    padded = jnp.pad(
                        residual, ((0, 0), (0, 0), (0, -c % pool)), constant_values=-jnp.inf
                    )
                    pooled = padded.reshape(b, s, -1, pool).max(axis=-1)
                    count = max(self.h // factor, 1)
                    theta = _coefficients(m, pooled, c + count * self.d, training)
                    knots = theta[..., c:].reshape(b, s, self.d, count)
                    forecast = image.resize(knots, (b, s, self.d, self.h), method="linear")
                    residual = residual - theta[..., :c]
                    if mask is not None:
                        residual = residual * mask[..., ::-1]
                    total = total + forecast.swapaxes(-1, -2)
                return total

        return NHITSNetwork(shape)


def nhits(trial: Any) -> NHITS:
    """Search context, width, dropout and learning rate for NHITS.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    NHITS
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = nhits(trial)
    ...     assert type(model).__name__ == "NHITS"
    """
    return NHITS(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
