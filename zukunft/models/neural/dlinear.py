"""Linear projections of a moving average and its residual."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from attrs import field, frozen

from .base import NetworkShape, Neural, validate_odd_width

if TYPE_CHECKING:
    from optuna.trial import BaseTrial

    from .network import Network


@frozen(kw_only=True)
class DLinear(Neural):
    """Forecast the trend and residual of each window with separate linear maps.

    A centered moving average estimates the trend, repeating the endpoints where the
    window extends beyond the available context. Subtracting the trend leaves the
    residual. Each map predicts the full horizon, and the model adds the two
    forecasts.

    Parameters
    ----------
    context
        Number of previous time steps per window.
    moving_avg_window
        Positive odd width of the moving average, in time steps.
    loss
        Point, quantile or distribution training objective.
    scaler
        Per-window normalization before decomposition. Use None for input units.
    max_updates
        Maximum number of optimizer updates.
    batch_size
        Number of sampled windows per update.
    series_batch_size
        Number of series per minibatch before sampling windows.
    learning_rate
        Initial step size for Adam.

    Returns
    -------
    DLinear
        Network specification for a Forecaster.

    References
    ----------
    [Ailing Zeng et al. (2022). "Are Transformers Effective for Time Series
    Forecasting?"](https://arxiv.org/abs/2205.13504).
    """

    moving_avg_window: int = field(default=25, validator=validate_odd_width)
    covariates: ClassVar[bool] = False
    _sample_windows = True

    def build_network(self, shape: NetworkShape) -> Network:
        """Build a pair of projections shared across series."""
        from torch import Tensor, nn
        from torch.nn import functional as F

        from .network import Network

        c, h, d, _, _ = shape
        width = self.moving_avg_window
        pad = width // 2

        class Decomposition(Network):
            def __init__(self) -> None:
                super().__init__(shape)
                self.trend = nn.Linear(c, h * d)
                self.residual = nn.Linear(c, h * d)

            def forward(
                self, x: Tensor, mask: Tensor | None = None, cov: Tensor | None = None
            ) -> Tensor:
                trend = F.avg_pool1d(F.pad(x, (pad, pad), mode="replicate"), width, stride=1)
                prediction = self.trend(trend) + self.residual(x - trend)
                return prediction.unflatten(-1, (h, d))

        return Decomposition()


def dlinear(trial: BaseTrial) -> DLinear:
    """Sample the context, moving average width and learning rate for DLinear."""
    return DLinear(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        moving_avg_window=trial.suggest_categorical("moving_avg_window", [3, 7, 13, 25]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
    )
