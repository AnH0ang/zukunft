"""Linear mapping of last-value centered windows."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from attrs import frozen

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from optuna.trial import BaseTrial

    from .network import Network


@frozen(kw_only=True)
class NLinear(Neural):
    """Forecast changes relative to the most recent observation.

    The model subtracts the last value from every observation in the window. A shared
    linear layer predicts the deviations for all future steps, then the model adds the
    last value back to each prediction.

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
    NLinear
        Network specification for a Forecaster.

    References
    ----------
    [Ailing Zeng et al. (2022). "Are Transformers Effective for Time Series
    Forecasting?"](https://arxiv.org/abs/2205.13504).
    """

    covariates: ClassVar[bool] = False

    def build_network(self, shape: NetworkShape) -> Network:
        """Build a linear forecast of deviations from the last observation."""
        from torch import Tensor, nn

        from .network import Network

        c, h, d, _, _ = shape

        class NLinearNetwork(Network):
            def __init__(self, m: NLinear):
                super().__init__(shape)
                self.readout = nn.Linear(c, h * d)

            def forward(
                self, x: Tensor, mask: Tensor | None = None, cov: Tensor | None = None
            ) -> Tensor:
                base = x[..., -1:]
                return self.readout(x - base).reshape(*x.shape[:2], h, d) + base.unsqueeze(-1)

        return NLinearNetwork(self)


def nlinear(trial: BaseTrial) -> NLinear:
    """Search context, width, dropout and learning rate for NLinear.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    NLinear
        A neural model specification with the trial's sampled settings.
    """
    return NLinear(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
