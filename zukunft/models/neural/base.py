"""Training settings and capability checks shared by neural specifications."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import TYPE_CHECKING, ClassVar, NamedTuple, Self

from attrs import Attribute, evolve, field, frozen

from zukunft.models.capabilities import Capabilities, role_inputs
from zukunft.panel import Panel, steps

if TYPE_CHECKING:
    from zukunft.splits import Split
    from zukunft.transforms import TransformStage

    from .network import Network
    from .training import FittedNetwork

_POINT = {"mae", "mse", "rmse", "mape", "smape", "mase", "huber", "tukey"}
_QUANTILE = {"quantile", "huber_quantile", "implicit_quantile", "huber_implicit_quantile", "isqf"}
_DISTRIBUTION_WIDTHS = {
    "normal": 2,
    "student_t": 3,
    "poisson": 1,
    "negative_binomial": 2,
    "tweedie": 1,
    "gmm": 9,
    "pmm": 6,
    "nbmm": 9,
}
_DIST = set(_DISTRIBUTION_WIDTHS)
_SCALE = {"standard", "robust", "minmax", "minmax1", "invariant", "revin", None}


class NetworkShape(NamedTuple):
    """Dimensions resolved from the panel, horizon and loss before building a network."""

    context: int
    horizon: int
    outputs: int
    series: int
    roles: tuple[int, int, int]


@frozen(kw_only=True)
class Neural(ABC):
    """Options shared by all neural architectures."""

    context: int | str = 24
    loss: str = "mae"
    scaler: str | None = "standard"
    max_updates: int = 100
    batch_size: int = 32
    series_batch_size: int = 32
    num_lr_decays: int = 0
    learning_rate: float = 1e-3
    early_stopping: Split | None = None
    refit_full: bool = True
    seed: int = 0
    device: str = "auto"
    transforms: tuple[TransformStage, ...] = field(default=(), converter=tuple)
    hidden_size: int = 64
    n_layers: int = 2
    dropout: float = 0.0
    multivariate: ClassVar[bool] = False
    covariates: ClassVar[bool] = True
    _sample_windows: ClassVar[bool] = False

    def replace(self, **changes: object) -> Self:
        """Return a network specification with updated architecture or training settings."""
        return evolve(self, **changes)

    @abstractmethod
    def build_network(self, shape: NetworkShape) -> Network:
        """Construct a fresh PyTorch network for a single fit.

        Import the required layers inside this method so users can configure
        models before installing PyTorch.

        Parameters
        ----------
        shape
            Resolved context and horizon, outputs per step, series count
            and counts of static, known and observed features.

        Returns
        -------
        Network
            An untrained encoder that accepts windows of the given shape.
        """
        ...

    def __attrs_post_init__(self) -> None:
        """Validate training options."""
        if self.loss not in _POINT | _QUANTILE | _DIST:
            raise ValueError(
                f"Unknown loss {self.loss!r}, choose a point, quantile or distribution loss"
            )
        if self.scaler not in _SCALE:
            raise ValueError(f"Unknown window scaler {self.scaler!r}")
        if isinstance(self.context, int) and self.context < 1:
            raise ValueError("context must be positive")
        if (
            min(
                self.max_updates,
                self.batch_size,
                self.series_batch_size,
                self.hidden_size,
                self.n_layers,
                self.learning_rate,
            )
            <= 0
        ):
            raise ValueError(
                "max_updates, batch_size, hidden_size, n_layers and learning_rate must be positive"
            )
        if self.num_lr_decays < 0:
            raise ValueError("num_lr_decays must be non-negative")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")

    @property
    def capabilities(self) -> Capabilities:
        """Return supported roles and native uncertainty options."""
        return Capabilities(
            static=self.covariates,
            known=self.covariates,
            observed=self.covariates,
            quantiles=self.loss not in _POINT,
            sampling=self.loss in _DIST,
            requires_quantiles=self.loss in _QUANTILE,
        )

    def inputs(self, panel: Panel) -> tuple[str, ...]:
        """Resolve the time series and auxiliary columns used by this architecture."""
        # Integer sizes are validated at construction. Check duration alignment
        # as soon as the panel frequency is known.
        steps(self.context, panel.freq)
        return role_inputs(self.capabilities, panel)

    def fit(self, panel: Panel, h: int, quantiles: Sequence[float] | None = None) -> FittedNetwork:
        """Train on chronological windows with optional validation and refitting."""
        if quantiles and self.loss in _POINT:
            raise ValueError(
                "Native quantiles require a quantile or distribution loss, or use conformal()"
            )
        try:
            from .training import fit_network
        except ImportError as e:
            raise ImportError("Install zukunft[torch] to train neural forecasts") from e
        return fit_network(self, panel, h, tuple(quantiles or ()))


def validate_heads(model: Neural, _: Attribute[int], value: int) -> None:
    """Check that the hidden units split evenly across attention heads."""
    if value < 1 or model.hidden_size % value:
        raise ValueError("hidden_size must be a multiple of n_heads")


def validate_odd_width(_: Neural, attribute: Attribute[int], value: int) -> None:
    """Require a positive integer width with a unique center."""
    if type(value) is not int or value < 1 or value % 2 == 0:
        raise ValueError(f"{attribute.name} must be a positive odd integer")
