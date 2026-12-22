"""Cross-series linear regression on smooth and residual components."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from attrs import frozen

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from optuna.trial import BaseTrial

    from .network import Network


@frozen(kw_only=True)
class XLinear(Neural):
    """Cross-series linear regression on smooth and residual components.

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
    XLinear
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.XLinear(context=24, max_updates=10)
    """

    multivariate: ClassVar[bool] = True

    def build_network(self, shape: NetworkShape) -> Network:
        """Build joint linear projections of the trend and residual across series."""
        from torch import Tensor, nn
        from torch.nn import functional as F

        from .network import Network

        c, h, d, s, _ = shape

        class XLinearNetwork(Network):
            def __init__(self, m: XLinear):
                super().__init__(shape)
                self.readout = nn.Linear(c * s, h * s * d)
                self.trend = nn.Linear(c * s, h * s * d)

            def forward(
                self, x: Tensor, mask: Tensor | None = None, cov: Tensor | None = None
            ) -> Tensor:
                smooth = F.avg_pool1d(F.pad(x, (2, 2), mode="replicate"), 5, stride=1)
                residual = self.readout((x - smooth).flatten(1))
                return (residual + self.trend(smooth.flatten(1))).reshape(*x.shape[:2], h, d)

        return XLinearNetwork(self)


def xlinear(trial: BaseTrial) -> XLinear:
    """Search context, width, dropout and learning rate for XLinear.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    XLinear
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     params = {'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001}
    ...     model = xlinear(FixedTrial(params))
    ...     assert type(model).__name__ == "XLinear"
    """
    return XLinear(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
