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
    """Time and series mixing with exogenous inputs.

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

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.TSMixerx(context=24, max_updates=10)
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

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     params = {'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001}
    ...     model = tsmixerx(FixedTrial(params))
    ...     assert type(model).__name__ == "TSMixerx"
    """
    return TSMixerx(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
