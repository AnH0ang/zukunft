"""Two-dimensional convolutions over dominant temporal periods."""

from __future__ import annotations

from typing import TYPE_CHECKING

from attrs import frozen

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from optuna.trial import BaseTrial

    from .network import Network


@frozen(kw_only=True)
class TimesNet(Neural):
    """Two-dimensional convolutions over dominant temporal periods.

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
    top_k
        Number of dominant periods to process in parallel.

    Returns
    -------
    TimesNet
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.TimesNet(context=24, max_updates=10)
    """

    top_k: int = 3

    def build_network(self, shape: NetworkShape) -> Network:
        """Build a convolutional network that folds the history into period grids."""
        import torch
        from torch import Tensor, nn
        from torch.nn import functional as F

        from .network import Network

        h, d = shape.horizon, shape.outputs

        class TimesNetNetwork(Network):
            def __init__(self, m: TimesNet):
                super().__init__(shape)
                w = m.hidden_size
                self.embed = nn.Conv1d(1, w, 1)
                self.out = nn.Linear(w, h * d)
                self.top_k = m.top_k
                self.periodic = nn.Sequential(
                    nn.Conv2d(w, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, w, 3, padding=1)
                )

            def forward(
                self, x: Tensor, mask: Tensor | None = None, cov: Tensor | None = None
            ) -> Tensor:
                b, s, c = x.shape
                seq = self.embed(x.reshape(b * s, 1, c))
                score = torch.fft.rfft(seq, dim=-1).abs().mean(1)
                k = min(self.top_k, max(1, c // 2))
                freq = (
                    score.mean(0)[1:].topk(k).indices + 1
                    if c > 1
                    else torch.tensor([0], device=seq.device)
                )
                weights = score.index_select(1, freq).softmax(1)
                outputs = []
                for j in freq.tolist():
                    p = max(1, c // max(1, j))
                    grid = F.pad(seq, (0, -c % p)).reshape(b * s, seq.size(1), -1, p)
                    outputs.append(self.periodic(grid).flatten(2)[:, :, c - 1])
                state = seq[:, :, -1] + (weights.unsqueeze(-1) * torch.stack(outputs, 1)).sum(1)
                return self.out(state).reshape(b, s, h, d)

        return TimesNetNetwork(self)


def timesnet(trial: BaseTrial) -> TimesNet:
    """Search context, width, dropout and learning rate for TimesNet.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    TimesNet
        A neural model specification with the trial's sampled settings.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("optuna"):
    ...     from optuna.trial import FixedTrial
    ...     params = {'context': 24, 'hidden_size': 64, 'dropout': 0.1, 'learning_rate': 0.001}
    ...     model = timesnet(FixedTrial(params))
    ...     assert type(model).__name__ == "TimesNet"
    """
    return TimesNet(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
