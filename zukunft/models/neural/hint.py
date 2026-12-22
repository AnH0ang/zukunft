"""Mixture forecasting with optional linear hierarchical reconciliation."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from attrs import frozen

from .base import NetworkShape, Neural
from .mlp import MLP

if TYPE_CHECKING:
    from numpy.typing import ArrayLike
    from optuna.trial import BaseTrial

    from .network import Network


@frozen(kw_only=True)
class HINT(Neural):
    """Mixture forecasting with optional linear hierarchical reconciliation.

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
    model
        Network that emits the parameters of the mixture.
    reconciliation
        Optional square projection matrix in sorted series order.

    Returns
    -------
    HINT
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.HINT(context=24, max_updates=10)
    """

    multivariate: ClassVar[bool] = True
    model: Neural | None = None
    reconciliation: ArrayLike | None = None
    loss: str = "gmm"

    def build_network(self, shape: NetworkShape) -> Network:
        """Build the nested network, defaulting to a multilayer perceptron."""
        model = self.model or MLP(
            context=shape.context, hidden_size=self.hidden_size, n_layers=self.n_layers
        )
        return model.build_network(shape)


def hint(trial: BaseTrial) -> HINT:
    """Search context, width, dropout and learning rate for HINT.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    HINT
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     params = {'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001}
    ...     model = hint(FixedTrial(params))
    ...     assert type(model).__name__ == "HINT"
    """
    return HINT(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
