"""Dense forecasts of all series in one output layer."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from attrs import frozen

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from optuna.trial import BaseTrial

    from .network import Network


@frozen(kw_only=True)
class MLPMultivariate(Neural):
    """Dense forecasts of all series in one output layer.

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
    MLPMultivariate
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.MLPMultivariate(context=24, max_updates=10)
    """

    multivariate: ClassVar[bool] = True

    def build_network(self, shape: NetworkShape) -> Network:
        """Build one dense network over the joint history of all series."""
        from torch import Tensor, nn

        from .network import Network

        c, h, d, s, _ = shape

        class MLPMultivariateNetwork(Network):
            def __init__(self, m: MLPMultivariate):
                super().__init__(shape)
                size = s * c
                layers: list[nn.Module] = []
                for _ in range(m.n_layers):
                    layers.extend(
                        (nn.Linear(size, m.hidden_size), nn.GELU(), nn.Dropout(m.dropout))
                    )
                    size = m.hidden_size
                self.readout = nn.Sequential(*layers, nn.Linear(size, s * h * d))

            def forward(
                self, x: Tensor, mask: Tensor | None = None, cov: Tensor | None = None
            ) -> Tensor:
                return self.readout(x.flatten(1)).reshape(*x.shape[:2], h, d)

        return MLPMultivariateNetwork(self)


def mlpmultivariate(trial: BaseTrial) -> MLPMultivariate:
    """Search context, width, dropout and learning rate for MLPMultivariate.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    MLPMultivariate
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     params = {'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001}
    ...     model = mlpmultivariate(FixedTrial(params))
    ...     assert type(model).__name__ == "MLPMultivariate"
    """
    return MLPMultivariate(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
