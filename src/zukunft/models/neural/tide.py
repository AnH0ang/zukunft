"""Residual dense encoder with a temporal decoder."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from attrs import field, frozen, validators

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from .network import Network


@frozen(kw_only=True)
class TiDE(Neural):
    """Residual dense encoder with a temporal decoder.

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
    decoder_size
        Width of the representation at each future step.
    decoder_layers
        Depth of the dense decoder.
    temporal_decoder_size
        Width of the per-step prediction head.
    temporal_width
        Width of the projected temporal covariates.
    layernorm
        Whether to normalize each residual block.
    series_batch_size
        Number of series per minibatch before sampling windows.
    num_lr_decays
        Number of evenly spaced learning rate halvings over max_updates.

    Returns
    -------
    TiDE
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.TiDE(context=24, max_updates=10)
    """

    decoder_size: int = field(default=32, validator=validators.ge(1))
    decoder_layers: int = field(default=1, validator=validators.ge(1))
    temporal_decoder_size: int = field(default=128, validator=validators.ge(1))
    temporal_width: int = field(default=4, validator=validators.ge(1))
    layernorm: bool = True
    n_layers: int = 1
    dropout: float = 0.3
    _sample_windows = True

    def build_network(self, shape: NetworkShape) -> Network:
        """Build a residual encoder with a temporal decoder shared across steps."""
        import jax.numpy as jnp
        from flax import linen as nn
        from jax import Array

        from .network import Network

        m = self
        w = m.hidden_size

        class DenseResidual(nn.Module):
            width: int
            outputs: int

            @nn.compact
            def __call__(self, x: Array, training: bool) -> Array:
                hidden = nn.relu(nn.Dense(self.width)(x))
                main = nn.Dropout(m.dropout)(
                    nn.Dense(self.outputs)(hidden), deterministic=not training
                )
                out = main + nn.Dense(self.outputs)(x)
                if m.layernorm:
                    out = nn.LayerNorm(epsilon=1e-5, use_fast_variance=False)(out)
                return out

        class DenseTemporal(Network):
            """Compress whole windows, then decode one representation per horizon step."""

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
                b, s, c = x.shape
                stat, plan, hist = self.split_covariates(x, cov)
                values = x.reshape(b * s, c)
                baseline = nn.Dense(self.h * self.d)(values).reshape(b * s, self.h, self.d)
                if hist.shape[-1]:
                    hist = DenseResidual(w, m.temporal_width)(hist, training)
                if plan.shape[-1]:
                    plan = DenseResidual(w, m.temporal_width)(plan, training)
                latent = jnp.concatenate(
                    (values, hist.reshape(b * s, -1), plan.reshape(b * s, -1), stat), axis=-1
                )
                for _ in range(m.n_layers + m.decoder_layers - 1):
                    latent = DenseResidual(w, w)(latent, training)
                latent = DenseResidual(w, self.h * m.decoder_size)(latent, training)
                steps = latent.reshape(b * s, self.h, m.decoder_size)
                inputs = jnp.concatenate((steps, plan[:, -self.h :]), axis=-1)
                residual = DenseResidual(m.temporal_decoder_size, self.d)(inputs, training)
                return (baseline + residual).reshape(b, s, self.h, self.d)

        return DenseTemporal(shape)


def tide(trial: Any) -> TiDE:
    """Search context, width, dropout and learning rate for TiDE.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    TiDE
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     trial = FixedTrial({'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001})
    ...     model = tide(trial)
    ...     assert type(model).__name__ == "TiDE"
    """
    return TiDE(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
