"""Mix trend and seasonal signals at multiple temporal resolutions."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from attrs import frozen

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from optuna.trial import BaseTrial

    from .network import Network


@frozen(kw_only=True)
class TimeMixer(Neural):
    """Mix trend and seasonal signals at multiple temporal resolutions.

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
    scales
        Number of temporal resolutions separated by powers of two.

    Returns
    -------
    TimeMixer
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.TimeMixer(context=24, max_updates=10)
    """

    multivariate: ClassVar[bool] = True
    scales: int = 3

    def build_network(self, shape: NetworkShape) -> Network:
        """Build trend and residual projections at several time scales."""
        import math

        from torch import Tensor, nn
        from torch.nn import functional as F

        from .network import Network

        c, h, d, _, _ = shape

        class TimeMixerNetwork(Network):
            def __init__(self, m: TimeMixer):
                super().__init__(shape)
                w = m.hidden_size
                self.head = nn.Linear(c, h * d)
                sizes = [math.ceil(c / 2**j) for j in range(m.scales)]
                self.scale_heads = nn.ModuleList(nn.Linear(size, h * d) for size in sizes)
                self.seasonal = nn.ModuleList(
                    nn.Sequential(
                        nn.Linear(size, w), nn.GELU(), nn.Dropout(m.dropout), nn.Linear(w, h * d)
                    )
                    for size in sizes
                )

            def forward(
                self, x: Tensor, mask: Tensor | None = None, cov: Tensor | None = None
            ) -> Tensor:
                result = x.new_zeros(*x.shape[:-1], h * d)
                for j, (trend, residual) in enumerate(
                    zip(self.scale_heads, self.seasonal, strict=True)
                ):
                    values = F.avg_pool1d(x, 2**j, ceil_mode=True)
                    smooth = F.avg_pool1d(F.pad(values, (1, 1), mode="replicate"), 3, stride=1)
                    result = result + trend(smooth) + residual(values - smooth)
                return result.reshape(*x.shape[:2], h, d)

        return TimeMixerNetwork(self)


def timemixer(trial: BaseTrial) -> TimeMixer:
    """Search context, width, dropout and learning rate for TimeMixer.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    TimeMixer
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     params = {'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001}
    ...     model = timemixer(FixedTrial(params))
    ...     assert type(model).__name__ == "TimeMixer"
    """
    return TimeMixer(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
