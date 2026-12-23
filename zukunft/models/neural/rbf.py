"""Radial basis functions of target windows."""

from __future__ import annotations

from math import isfinite
from typing import TYPE_CHECKING, ClassVar, Literal

from attrs import field, frozen, validators

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from optuna.trial import BaseTrial

    from .network import Network


@frozen(kw_only=True)
class RBF(Neural):
    """Compare each window with learned centers and forecast the horizon directly.

    Each radial basis function transforms the squared distance between the window and
    one learned reference pattern. A feed-forward network combines these features to
    predict all future steps. With the default Gaussian basis, closer patterns produce
    larger activations.

    Parameters
    ----------
    context
        Number of previous time steps per window.
    hidden_size
        Number of learned centers and units per hidden layer.
    rbf_type
        Gaussian, multiquadric or inverse multiquadric radial basis function.
    gamma
        Scale applied to squared distances. Defaults to the reciprocal
        of the number of time steps in a window.
    n_layers
        Number of hidden layers after the radial basis transformation.
    dropout
        Fraction of hidden activations dropped during training.
    loss
        Point, quantile or distribution training objective.
    scaler
        Per-window normalization. Use None to retain input units.
    max_updates
        Maximum number of optimizer updates.
    batch_size
        Number of windows per update.
    learning_rate
        Initial step size for Adam.

    Returns
    -------
    RBF
        Network specification for a Forecaster.

    References
    ----------
    [D. S. Broomhead and David Lowe (1988). "Multivariable Functional Interpolation and Adaptive
    Networks"](https://www.complex-systems.com/abstracts/v02_i03_a05/).
    """

    covariates: ClassVar[bool] = False
    gamma: float | None = None
    rbf_type: Literal["gaussian", "multiquadric", "inverse_multiquadric"] = field(
        default="gaussian",
        validator=validators.in_(("gaussian", "multiquadric", "inverse_multiquadric")),
    )

    def __attrs_post_init__(self) -> None:
        """Check the radial scale."""
        super().__attrs_post_init__()
        if self.gamma is not None and (not isfinite(self.gamma) or self.gamma <= 0):
            raise ValueError("gamma must be positive and finite")

    def build_network(self, shape: NetworkShape) -> Network:
        """Build a trainable radial basis layer and a direct decoder."""
        import torch
        from torch import Tensor, nn

        from .network import Network

        c, h, d, _, _ = shape
        gamma = 1 / c if self.gamma is None else self.gamma
        kernel = self.rbf_type

        class RadialBasis(Network):
            def __init__(self, m: RBF) -> None:
                super().__init__(shape)
                w = m.hidden_size
                self.centers = nn.Parameter(torch.empty(w, c).uniform_(-1, 1))
                layers: list[nn.Module] = []
                for _ in range(m.n_layers):
                    layers.extend((nn.Linear(w, w), nn.ReLU(), nn.Dropout(m.dropout)))
                self.decoder = nn.Sequential(*layers, nn.Linear(w, h * d))

            def forward(
                self, x: Tensor, mask: Tensor | None = None, cov: Tensor | None = None
            ) -> Tensor:
                distance = gamma * (x.unsqueeze(-2) - self.centers).square().sum(-1)
                if kernel == "gaussian":
                    features = (-distance).exp()
                elif kernel == "multiquadric":
                    features = (1 + distance).sqrt()
                else:
                    features = (1 + distance).rsqrt()
                return self.decoder(features).unflatten(-1, (h, d))

        return RadialBasis(self)


def rbf(trial: BaseTrial) -> RBF:
    """Sample the context, center count, dropout and learning rate for RBF."""
    return RBF(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
