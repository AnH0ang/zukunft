"""Feed-forward model over flattened windows."""

from __future__ import annotations

from typing import TYPE_CHECKING

from attrs import frozen

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from optuna.trial import BaseTrial

    from .network import Network


@frozen(kw_only=True)
class MLP(Neural):
    """Forecast each series with a multilayer perceptron.

    The network flattens the target history and past covariates into one vector, along
    with static features and any known values through the forecast horizon. Dense
    layers with ReLU activations process this vector and a linear layer predicts all
    steps at once.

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
    series_batch_size
        Number of series per minibatch before sampling windows.
    num_lr_decays
        Number of evenly spaced learning rate halvings over max_updates.

    Returns
    -------
    MLP
        Network specification for a Forecaster.

    References
    ----------
    [David E. Rumelhart et al. (1986). "Learning representations by back-propagating
    errors"](https://www.nature.com/articles/323533a0).
    """

    _sample_windows = True

    def build_network(self, shape: NetworkShape) -> Network:
        """Build a dense network over the target history and available covariates."""
        import torch
        from torch import Tensor, nn

        from .network import Network

        c, h, d, _, roles = shape

        class Perceptron(Network):
            """Use one nonlinear projection of the entire available window."""

            handles_covariates = True

            def __init__(self, m: MLP):
                super().__init__(shape)
                self.roles = roles
                stat, known, hist = roles
                size = c * (1 + hist) + (c + h) * known + stat
                layers: list[nn.Module] = []
                for _ in range(m.n_layers):
                    layers.extend(
                        (nn.Linear(size, m.hidden_size), nn.ReLU(), nn.Dropout(m.dropout))
                    )
                    size = m.hidden_size
                self.layers = nn.Sequential(*layers, nn.Linear(size, h * d))

            def forward(
                self, x: Tensor, mask: Tensor | None = None, cov: Tensor | None = None
            ) -> Tensor:
                b, s, c = x.shape
                data = cov.flatten(0, 1) if cov is not None else x.new_empty((b * s, c + self.h, 0))
                stat, known, hist = data.split(self.roles, -1)
                stat, hist = stat[:, c - 1], hist[:, :c]
                values = torch.cat((x.flatten(0, 1), hist.flatten(1), known.flatten(1), stat), -1)
                return self.layers(values).reshape(*x.shape[:2], self.h, self.d)

        return Perceptron(self)


def mlp(trial: BaseTrial) -> MLP:
    """Search context, width, dropout and learning rate for MLP.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    MLP
        A neural model specification with the trial's sampled settings.
    """
    return MLP(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
