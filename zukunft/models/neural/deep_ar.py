"""Autoregressive recurrent decoder with a probabilistic head."""

from __future__ import annotations

from typing import TYPE_CHECKING

from attrs import frozen

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from optuna.trial import BaseTrial

    from .network import Network


@frozen(kw_only=True)
class DeepAR(Neural):
    """Predict one conditional distribution at a time with an LSTM.

    The LSTM learns to predict the next value from past targets and available
    covariates. By default it estimates the location, scale and degrees of freedom of
    a Student’s t distribution. For longer horizons it carries the recurrent state
    forward and feeds back the predicted location at each step.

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
    DeepAR
        Network specification for a Forecaster.

    References
    ----------
    [David Salinas et al. (2017). "DeepAR: Probabilistic Forecasting with Autoregressive
    Recurrent Networks"](https://arxiv.org/abs/1704.04110).
    """

    loss: str = "student_t"
    dropout: float = 0.1
    num_lr_decays: int = 3
    _sample_windows = True

    def build_network(self, shape: NetworkShape) -> Network:
        """Build the LSTM that predicts one conditional distribution at a time."""
        import torch
        from torch import Tensor, nn

        from .network import Network

        d, roles = shape.outputs, shape.roles

        class Autoregression(Network):
            """Fit one-step conditionals and carry the LSTM state through the horizon."""

            handles_covariates = True

            def __init__(self, m: DeepAR):
                super().__init__(shape)
                self.roles = roles
                self.mean_index = 1 if m.loss == "student_t" else 0
                self.encoder = nn.LSTM(
                    1 + sum(roles),
                    m.hidden_size,
                    m.n_layers,
                    dropout=m.dropout if m.n_layers > 1 else 0.0,
                    batch_first=True,
                )
                self.head = nn.Linear(m.hidden_size, d)

            @property
            def horizon(self) -> int:
                """Fit one step at a time and decode the full horizon at inference."""
                return 1 if self.training else self.h

            def forward(
                self, x: Tensor, mask: Tensor | None = None, cov: Tensor | None = None
            ) -> Tensor:
                b, s, c = x.shape
                data = cov.flatten(0, 1) if cov is not None else x.new_empty((b * s, c + self.h, 0))
                stat, known, hist = data.split(self.roles, -1)
                stat, hist = stat[:, c - 1], hist[:, :c]
                steps = self.horizon
                n = c + steps - 1
                future = known[:, 1 : n + 1]
                history = torch.cat((hist[:, 1:], hist.new_zeros((b * s, steps, hist.size(-1)))), 1)
                features = torch.cat((history, future, stat[:, None].expand(-1, n, -1)), -1)
                inputs = torch.cat((x.reshape(b * s, c, 1), features[:, :c]), -1)
                sequence, memory = self.encoder(inputs)
                forecasts = [self.head(sequence)[:, -1:]]
                for k in range(c, n):
                    level = forecasts[-1][..., self.mean_index : self.mean_index + 1]
                    inputs = torch.cat((level, features[:, k : k + 1]), -1)
                    sequence, memory = self.encoder(inputs, memory)
                    forecasts.append(self.head(sequence))
                return torch.cat(forecasts, 1).unflatten(0, (b, s))

        return Autoregression(self)


def deepar(trial: BaseTrial) -> DeepAR:
    """Search context, width, dropout and learning rate for DeepAR.

    Parameters
    ----------
    trial
        Optuna trial that proposes the model settings.

    Returns
    -------
    DeepAR
        A neural model specification with the trial's sampled settings.
    """
    return DeepAR(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
