"""Residual stacks with learned backcast and forecast bases."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from attrs import frozen

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from jax import Array

    from .nbeatsx import NBEATSx
    from .network import Network


@frozen(kw_only=True)
class NBEATS(Neural):
    """Residual stacks with learned backcast and forecast bases.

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
    n_blocks
        Residual blocks cycling through identity, quadratic and Fourier bases.
    series_batch_size
        Number of series per minibatch before sampling windows.
    num_lr_decays
        Number of evenly spaced learning rate halvings over max_updates.

    Returns
    -------
    NBEATS
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.NBEATS(context=24, max_updates=10)
    """

    covariates: ClassVar[bool] = False
    n_blocks: int = 3
    hidden_size: int = 512
    n_layers: int = 3
    scaler: str | None = None
    num_lr_decays: int = 3
    _sample_windows = True

    def build_network(self, shape: NetworkShape) -> Network:
        """Build residual blocks that cycle through identity, trend and seasonal bases."""
        from flax import linen as nn

        from .network import Network

        m = self

        class NBEATSNetwork(Network):
            @nn.compact
            def __call__(
                self,
                x: Array,
                mask: Array | None = None,
                cov: Array | None = None,
                *,
                training: bool = False,
            ) -> Array:
                return _basis_expansion(m, self.shape, x, mask, training)

        return NBEATSNetwork(shape)


def _coefficients(m: Neural, inputs: Array, outputs: int, training: bool) -> Array:
    """Predict backcast and forecast coefficients from one residual block."""
    from flax import linen as nn

    values = nn.Dense(m.hidden_size)(inputs)
    for _ in range(m.n_layers):
        values = nn.relu(nn.Dense(m.hidden_size)(values))
        values = nn.Dropout(m.dropout)(values, deterministic=not training)
    return nn.Dense(outputs)(values)


def _basis_expansion(
    m: NBEATS | NBEATSx, shape: NetworkShape, x: Array, mask: Array | None, training: bool
) -> Array:
    """Accumulate the NBEATS or NBEATSx forecasts and subtract each backcast."""
    import jax.numpy as jnp
    import numpy as np

    c, h, d, _, _ = shape

    def basis(kind: str, length: int, sign: int) -> Array:
        t = np.arange(length, dtype=np.float64)
        if kind == "trend":
            grid = (t[None] / length) ** np.arange(3)[:, None]
        else:
            frequencies = np.r_[0, np.arange(2, h) / 2]
            phase = sign * 2 * np.pi * (t[None] / h) * frequencies[:, None]
            grid = np.concatenate((np.cos(phase), np.sin(phase)))
        return jnp.asarray(grid, dtype=x.dtype)

    residual = x[..., ::-1]
    total = residual[..., :1, None]
    for i in range(m.n_blocks):
        kind = ("identity", "trend", "seasonality")[i % 3]
        if kind == "identity":
            theta = _coefficients(m, residual, c + h * d, training)
            back = theta[..., :c]
            forecast = theta[..., c:].reshape(*x.shape[:2], h, d)
        else:
            backward, forward = basis(kind, c, -1), basis(kind, h, 1)
            p = backward.shape[0]
            theta = _coefficients(m, residual, p * (1 + d), training)
            back = theta[..., :p] @ backward
            coefficients = theta[..., p:].reshape(*x.shape[:2], p, d)
            forecast = jnp.einsum("...pd,pt->...td", coefficients, forward)
        residual = residual - back
        if mask is not None:
            residual = residual * mask[..., ::-1]
        total = total + forecast
    return total


def nbeats(trial: Any) -> NBEATS:
    """Search context, width, dropout and learning rate for NBEATS.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    NBEATS
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = nbeats(trial)
    ...     assert type(model).__name__ == "NBEATS"
    """
    return NBEATS(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
