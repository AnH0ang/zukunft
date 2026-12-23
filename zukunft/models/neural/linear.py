"""Direct linear forecasting from target windows."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from attrs import frozen

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from optuna.trial import BaseTrial

    from .network import Network


@frozen(kw_only=True)
class Linear(Neural):
    """Project a window onto all forecast steps with one shared linear layer.

    The layer learns a separate weight for each lag and a bias for each
    forecast step. All series use the same weights, and the layer computes
    the whole horizon in one pass.

    Parameters
    ----------
    context
        Number of previous time steps per window.
    loss
        Point, quantile or distribution training objective.
    scaler
        Per-window normalization. Use None for the original LTSF-Linear map.
    max_updates
        Maximum number of optimizer updates.
    batch_size
        Number of windows per update.
    learning_rate
        Initial step size for Adam.

    Returns
    -------
    Linear
        Network specification for a Forecaster.

    References
    ----------
    [Ailing Zeng et al. (2022). "Are Transformers Effective for Time Series
    Forecasting?"](https://arxiv.org/abs/2205.13504).
    """

    covariates: ClassVar[bool] = False

    def build_network(self, shape: NetworkShape) -> Network:
        """Build a direct projection shared across series."""
        from torch import Tensor, nn

        from .network import Network

        c, h, d, _, _ = shape

        class Projection(Network):
            def __init__(self) -> None:
                super().__init__(shape)
                self.readout = nn.Linear(c, h * d)

            def forward(
                self, x: Tensor, mask: Tensor | None = None, cov: Tensor | None = None
            ) -> Tensor:
                return self.readout(x).unflatten(-1, (h, d))

        return Projection()


def linear(trial: BaseTrial) -> Linear:
    """Sample the context and learning rate for Linear."""
    return Linear(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
    )
