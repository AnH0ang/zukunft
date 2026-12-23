"""Sample convolution and interaction for aligned series."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from attrs import field, frozen

from .base import NetworkShape, Neural, validate_odd_width

if TYPE_CHECKING:
    from optuna.trial import BaseTrial

    from .network import Network


@frozen(kw_only=True)
class SCINet(Neural):
    """Exchange information between even and odd time steps at multiple scales.

    Each level splits the sequence into even and odd positions and uses convolutions
    across aligned series to scale and shift each half using the other. The network
    interleaves the results to restore time order, adds the original target window and
    projects the sum onto the forecast horizon.

    Parameters
    ----------
    context
        Number of previous time steps. Must be divisible by ``2 ** n_layers``.
    n_layers
        Depth of the binary tree in a single SCINet stack.
    hidden_size
        Number of hidden channels in each convolutional filter.
    kernel_size
        Positive odd width of the first convolution in each filter.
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
    SCINet
        Network specification for a Forecaster.

    References
    ----------
    [Minhao Liu et al. (2021). "SCINet: Time Series Modeling and Forecasting with Sample
    Convolution and Interaction"](https://arxiv.org/abs/2106.09305).
    """

    multivariate: ClassVar[bool] = True
    covariates: ClassVar[bool] = False
    n_layers: int = 1
    kernel_size: int = field(default=5, validator=validate_odd_width)

    def __attrs_post_init__(self) -> None:
        """Validate convolution and tree dimensions."""
        super().__attrs_post_init__()
        if type(self.n_layers) is not int:
            raise ValueError("n_layers must be an integer")
        if isinstance(self.context, int):
            self._check_context(self.context)

    def _check_context(self, context: int) -> None:
        if self.n_layers >= context.bit_length() or context % (2**self.n_layers):
            raise ValueError("SCINet context must be divisible by 2 ** n_layers")

    def build_network(self, shape: NetworkShape) -> Network:
        """Build a tree of convolutional interactions and a residual decoder."""
        import torch
        from torch import Tensor, nn

        from .network import Network

        c, h, d, s, _ = shape
        self._check_context(c)
        k, width, dropout = self.kernel_size, self.hidden_size, self.dropout

        def interaction() -> nn.Sequential:
            return nn.Sequential(
                nn.ReplicationPad1d(k // 2 + 1),
                nn.Conv1d(s, width, k),
                nn.LeakyReLU(0.01),
                nn.Dropout(dropout),
                nn.Conv1d(width, s, 3),
                nn.Tanh(),
            )

        class Block(nn.Module):
            def __init__(self, depth: int) -> None:
                super().__init__()
                self.scale_even = interaction()
                self.scale_odd = interaction()
                self.shift_even = interaction()
                self.shift_odd = interaction()
                self.even = Block(depth - 1) if depth > 1 else nn.Identity()
                self.odd = Block(depth - 1) if depth > 1 else nn.Identity()

            def forward(self, x: Tensor) -> Tensor:
                even, odd = x[..., ::2], x[..., 1::2]
                scaled_even = even * self.scale_even(odd).exp()
                scaled_odd = odd * self.scale_odd(even).exp()
                left = self.even(scaled_even + self.shift_even(scaled_odd))
                right = self.odd(scaled_odd - self.shift_odd(scaled_even))
                return torch.stack((left, right), dim=-1).flatten(-2)

        class Tree(Network):
            def __init__(self, depth: int) -> None:
                super().__init__(shape)
                self.encoder = Block(depth)
                self.decoder = nn.Linear(c, h * d)

            def forward(
                self, x: Tensor, mask: Tensor | None = None, cov: Tensor | None = None
            ) -> Tensor:
                return self.decoder(x + self.encoder(x)).unflatten(-1, (h, d))

        return Tree(self.n_layers)


def scinet(trial: BaseTrial) -> SCINet:
    """Sample the context, filter width, dropout and learning rate for SCINet."""
    return SCINet(
        context=trial.suggest_categorical("context", [12, 24, 48, 96]),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 0.01, log=True),
        hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0, 0.3),
    )
