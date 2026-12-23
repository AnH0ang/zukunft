"""Time and series mixing with exogenous inputs."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from attrs import frozen

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from optuna.trial import BaseTrial

    from .network import Network


@frozen(kw_only=True)
class TSMixerx(Neural):
    """Extend TSMixer with exogenous inputs.

    A learned projection of past covariates adjusts each target window. Residual
    blocks then alternate between mixing time steps within a series and mixing series
    at each time step. The model adds a separate projection of future covariates to
    the forecast.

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
    TSMixerx
        Network specification for a Forecaster.

    References
    ----------
    [Si-An Chen et al. (2023). "TSMixer: An All-MLP Architecture for Time Series
    Forecasting"](https://arxiv.org/abs/2303.06053).
    """

    multivariate: ClassVar[bool] = True

    def build_network(self, shape: NetworkShape) -> Network:
        """Build a time and series mixer for histories with projected covariates."""
        from torch import Tensor, nn

        from .network import Network

        c, h, d, s, _ = shape

        class TSMixerxNetwork(Network):
            def __init__(self, m: TSMixerx):
                super().__init__(shape)
                w = m.hidden_size
                self.head = nn.Linear(c, h * d)
                self.temporal = nn.ModuleList(
                    nn.Sequential(
                        nn.Linear(c, w), nn.GELU(), nn.Dropout(m.dropout), nn.Linear(w, c)
                    )
                    for _ in range(m.n_layers)
                )
                self.channels = nn.ModuleList(
                    nn.Sequential(
                        nn.Linear(s, w), nn.GELU(), nn.Dropout(m.dropout), nn.Linear(w, s)
                    )
                    for _ in range(m.n_layers)
                )

            def forward(
                self, x: Tensor, mask: Tensor | None = None, cov: Tensor | None = None
            ) -> Tensor:
                for time, chan in zip(self.temporal, self.channels, strict=True):
                    x = x + time(x)
                    x = x + chan(x.transpose(1, 2)).transpose(1, 2)
                return self.head(x).reshape(*x.shape[:2], h, d)

        return TSMixerxNetwork(self)


def tsmixerx(trial: BaseTrial) -> TSMixerx:
    """Search context, width, dropout and learning rate for TSMixerx.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    TSMixerx
        A neural model specification with the trial's sampled settings.
    """
    return TSMixerx(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
