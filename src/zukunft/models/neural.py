"""Neural forecast specifications. PyTorch is imported only during fitting."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple

from .._utils import Spec
from ..base import Capabilities
from ..panel import Panel, steps

if TYPE_CHECKING:
    from torch import nn

    from ._training import FittedNetwork

_POINT = {"mae", "mse", "rmse", "mape", "smape", "mase", "huber", "tukey"}
_QUANTILE = {"quantile", "huber_quantile", "implicit_quantile", "huber_implicit_quantile", "isqf"}
_DIST = {"normal", "student_t", "poisson", "negative_binomial", "tweedie", "gmm", "pmm", "nbmm"}
_SCALE = {"standard", "robust", "minmax", "minmax1", "invariant", "revin", None}


class _Shape(NamedTuple):
    """Dimensions resolved from the panel, horizon and loss before building a network."""

    context: int
    horizon: int
    outputs: int
    series: int
    roles: tuple[int, int, int]


@dataclass(frozen=True, kw_only=True)
class Neural(Spec, ABC):
    """Options shared by all neural architectures."""

    context: int | str = 24
    loss: str = "mae"
    scaler: str | None = "standard"
    max_updates: int = 100
    batch_size: int = 32
    series_batch_size: int = 32
    num_lr_decays: int = 0
    learning_rate: float = 1e-3
    early_stopping: Any = None
    refit_full: bool = True
    seed: int = 0
    device: str = "auto"
    transforms: Sequence[Any] = ()
    hidden_size: int = 64
    n_layers: int = 2
    dropout: float = 0.0
    multivariate: ClassVar[bool] = False
    covariates: ClassVar[bool] = True
    _sample_windows: ClassVar[bool] = False

    @abstractmethod
    def _build(self, shape: _Shape) -> nn.Module:
        """Construct a fresh, untrained network for one fit."""
        ...

    def __post_init__(self) -> None:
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
        heads = getattr(self, "n_heads", 1)
        if heads < 1 or self.hidden_size % heads:
            raise ValueError("hidden_size must be a multiple of n_heads")
        object.__setattr__(self, "transforms", tuple(self.transforms))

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
        return (
            (panel.target, *panel.static, *panel.known, *panel.observed)
            if self.covariates
            else (panel.target,)
        )

    def fit(self, panel: Panel, h: int, quantiles: Sequence[float] | None = None) -> FittedNetwork:
        """Train on chronological windows with optional validation and refitting."""
        if quantiles and self.loss in _POINT:
            raise ValueError(
                "Native quantiles require a quantile or distribution loss, or use conformal()"
            )
        try:
            from ._training import fit_network
        except ImportError as e:
            raise ImportError("Install zukunft[torch] to train neural forecasts") from e
        return fit_network(self, panel, h, tuple(quantiles or ()))


__all__ = [
    "MLP",
    "NBEATS",
    "NBEATSx",
    "NHITS",
    "NLinear",
    "TiDE",
    "DeepNPTS",
    "MLPMultivariate",
    "SOFTS",
    "SOFTSSharp",
    "TimeMixer",
    "TSMixer",
    "TSMixerx",
    "XLinear",
    "RNN",
    "LSTM",
    "GRU",
    "DilatedRNN",
    "DeepAR",
    "xLSTM",
    "TCN",
    "BiTCN",
    "TimesNet",
    "TFT",
    "VanillaTransformer",
    "Informer",
    "Autoformer",
    "FEDformer",
    "PatchTST",
    "iTransformer",
    "TimeXer",
    "KAN",
    "RMoK",
    "StemGNN",
    "TimeLLM",
    "HINT",
]


@dataclass(frozen=True, kw_only=True)
class MLP(Neural):
    """Feed-forward model over flattened windows.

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

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.MLP(context=24, max_updates=10)
    """

    _sample_windows = True

    def _build(self, shape: _Shape) -> nn.Module:
        from ._sequence import Perceptron

        return Perceptron(self, shape.context, shape.horizon, shape.outputs, shape.roles)


@dataclass(frozen=True, kw_only=True)
class NBEATS(Neural):
    """Residual stacks with learned backcast and forecast bases.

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
    n_blocks
        Residual blocks cycling through identity, quadratic and Fourier bases.
    series_batch_size
        Number of series per minibatch before sampling windows.
    num_lr_decays
        Number of evenly spaced learning rate halvings over max_updates.

    Returns
    -------
    NBEATS
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.NBEATS(context=24, max_updates=10)
    """

    covariates: ClassVar[bool] = False
    n_blocks: int = 3
    hidden_size: int = 512
    n_layers: int = 3
    scaler: str | None = None
    num_lr_decays: int = 3
    _sample_windows = True

    def _build(self, shape: _Shape) -> nn.Module:
        from ._networks import _Basis

        return _Basis(self, shape, blocks=self.n_blocks)


@dataclass(frozen=True, kw_only=True)
class NBEATSx(Neural):
    """Residual basis expansion with exogenous inputs.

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
    n_blocks
        Residual blocks cycling through identity, quadratic and Fourier bases.

    Returns
    -------
    NBEATSx
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.NBEATSx(context=24, max_updates=10)
    """

    n_blocks: int = 3

    def _build(self, shape: _Shape) -> nn.Module:
        from ._networks import _Basis

        return _Basis(self, shape, blocks=self.n_blocks)


@dataclass(frozen=True, kw_only=True)
class NHITS(Neural):
    """Hierarchical interpolation with multiresolution residual stacks.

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
    pool_sizes
        Pooling widths from coarse to fine. Use one for the original resolution.
    downsample
        Horizon reduction factors before interpolation. Defaults to successive
        powers of two ending at one.
    series_batch_size
        Number of series per minibatch before sampling windows.
    num_lr_decays
        Number of evenly spaced learning rate halvings over max_updates.

    Returns
    -------
    NHITS
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.NHITS(context=24, max_updates=10)
    """

    pool_sizes: tuple[int, ...] = (2, 2, 1)
    downsample: tuple[int, ...] | None = None
    hidden_size: int = 512
    n_layers: int = 3
    scaler: str | None = None
    num_lr_decays: int = 3
    _sample_windows = True

    def __post_init__(self) -> None:
        """Validate the pooling widths and the corresponding horizon reductions."""
        super().__post_init__()
        if not self.pool_sizes or min(self.pool_sizes) < 1:
            raise ValueError("pool_sizes must be non-empty with positive widths")
        if self.downsample is not None and (
            len(self.pool_sizes) != len(self.downsample) or min(self.downsample) < 1
        ):
            raise ValueError("downsample must specify a positive factor per pooling width")

    def _build(self, shape: _Shape) -> nn.Module:
        from ._networks import _Basis

        return _Basis(self, shape, pool_sizes=self.pool_sizes, downsample=self.downsample)


@dataclass(frozen=True, kw_only=True)
class NLinear(Neural):
    """Linear mapping of last-value centered windows.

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
    NLinear
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.NLinear(context=24, max_updates=10)
    """

    covariates: ClassVar[bool] = False

    def _build(self, shape: _Shape) -> nn.Module:
        from ._networks import _Dense

        return _Dense(self, shape, mode="centered")


@dataclass(frozen=True, kw_only=True)
class TiDE(Neural):
    """Residual dense encoder with a temporal decoder.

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
    decoder_size
        Width of the representation at each future step.
    decoder_layers
        Depth of the dense decoder.
    temporal_decoder_size
        Width of the per-step prediction head.
    temporal_width
        Width of the projected temporal covariates.
    layernorm
        Whether to normalize each residual block.
    series_batch_size
        Number of series per minibatch before sampling windows.
    num_lr_decays
        Number of evenly spaced learning rate halvings over max_updates.

    Returns
    -------
    TiDE
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.TiDE(context=24, max_updates=10)
    """

    decoder_size: int = 32
    decoder_layers: int = 1
    temporal_decoder_size: int = 128
    temporal_width: int = 4
    layernorm: bool = True
    n_layers: int = 1
    dropout: float = 0.3
    _sample_windows = True

    def __post_init__(self) -> None:
        """Check decoder dimensions and temporal projection widths."""
        super().__post_init__()
        if (
            min(
                self.decoder_size,
                self.decoder_layers,
                self.temporal_decoder_size,
                self.temporal_width,
            )
            < 1
        ):
            raise ValueError("TiDE decoder and temporal dimensions must be positive")

    def _build(self, shape: _Shape) -> nn.Module:
        from ._sequence import DenseTemporal

        return DenseTemporal(self, shape.context, shape.horizon, shape.outputs, shape.roles)


@dataclass(frozen=True, kw_only=True)
class DeepNPTS(Neural):
    """Nonparametric neural distribution on past observations.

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
    DeepNPTS
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.DeepNPTS(context=24, max_updates=10)
    """

    def _build(self, shape: _Shape) -> nn.Module:
        from ._networks import _Dense

        return _Dense(self, shape, mode="weighted")


@dataclass(frozen=True, kw_only=True)
class MLPMultivariate(Neural):
    """Dense forecasts of all series in one output layer.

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
    MLPMultivariate
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.MLPMultivariate(context=24, max_updates=10)
    """

    multivariate: ClassVar[bool] = True

    def _build(self, shape: _Shape) -> nn.Module:
        from ._networks import _Dense

        return _Dense(self, shape, mode="joint")


@dataclass(frozen=True, kw_only=True)
class SOFTS(Neural):
    """Stochastic pooling and redistribution of a shared core.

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
    core_size
        Dimension of the representation shared across series.

    Returns
    -------
    SOFTS
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.SOFTS(context=24, max_updates=10)
    """

    multivariate: ClassVar[bool] = True
    core_size: int = 16

    def _build(self, shape: _Shape) -> nn.Module:
        from ._networks import _Mixer

        return _Mixer(self, shape, core_size=self.core_size)


@dataclass(frozen=True, kw_only=True)
class SOFTSSharp(Neural):
    """Core fusion with a sharpened stochastic pooling distribution.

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
    core_size
        Dimension of the representation shared across series.

    Returns
    -------
    SOFTSSharp
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.SOFTSSharp(context=24, max_updates=10)
    """

    multivariate: ClassVar[bool] = True
    core_size: int = 16

    def _build(self, shape: _Shape) -> nn.Module:
        from ._networks import _Mixer

        return _Mixer(self, shape, core_size=self.core_size, sharp=True)


@dataclass(frozen=True, kw_only=True)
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

    def _build(self, shape: _Shape) -> nn.Module:
        from ._networks import _Mixer

        return _Mixer(self, shape, scales=self.scales)


@dataclass(frozen=True, kw_only=True)
class TSMixer(Neural):
    """Alternating temporal and cross-series mixing.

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
    TSMixer
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.TSMixer(context=24, max_updates=10)
    """

    multivariate: ClassVar[bool] = True
    covariates: ClassVar[bool] = False

    def _build(self, shape: _Shape) -> nn.Module:
        from ._networks import _Mixer

        return _Mixer(self, shape)


@dataclass(frozen=True, kw_only=True)
class TSMixerx(Neural):
    """Time and series mixing with exogenous inputs.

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
    TSMixerx
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.TSMixerx(context=24, max_updates=10)
    """

    multivariate: ClassVar[bool] = True

    def _build(self, shape: _Shape) -> nn.Module:
        from ._networks import _Mixer

        return _Mixer(self, shape)


@dataclass(frozen=True, kw_only=True)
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

    def _build(self, shape: _Shape) -> nn.Module:
        from ._networks import _Dense

        return _Dense(self, shape, mode="decomposed")


@dataclass(frozen=True, kw_only=True)
class RNN(Neural):
    """Elman recurrent encoder.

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
    RNN
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.RNN(context=24, max_updates=10)
    """

    def _build(self, shape: _Shape) -> nn.Module:
        from ._networks import _Recurrent

        return _Recurrent(self, shape, cell="rnn")


@dataclass(frozen=True, kw_only=True)
class LSTM(Neural):
    """Long short-term memory encoder.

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
    LSTM
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.LSTM(context=24, max_updates=10)
    """

    def _build(self, shape: _Shape) -> nn.Module:
        from ._networks import _Recurrent

        return _Recurrent(self, shape, cell="lstm")


@dataclass(frozen=True, kw_only=True)
class GRU(Neural):
    """Gated recurrent encoder.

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
    GRU
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.GRU(context=24, max_updates=10)
    """

    def _build(self, shape: _Shape) -> nn.Module:
        from ._networks import _Recurrent

        return _Recurrent(self, shape, cell="gru")


@dataclass(frozen=True, kw_only=True)
class DilatedRNN(Neural):
    """Stacked recurrent layers with exponentially spaced transitions.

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
    dilation
        Base for the exponentially increasing spacing between recurrent inputs.

    Returns
    -------
    DilatedRNN
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.DilatedRNN(context=24, max_updates=10)
    """

    dilation: int = 2

    def _build(self, shape: _Shape) -> nn.Module:
        from ._networks import _Recurrent

        return _Recurrent(self, shape, cell="dilated", dilation=self.dilation)


@dataclass(frozen=True, kw_only=True)
class DeepAR(Neural):
    """Autoregressive recurrent decoder with a probabilistic head.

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

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.DeepAR(context=24, max_updates=10)
    """

    loss: str = "student_t"
    dropout: float = 0.1
    num_lr_decays: int = 3
    _sample_windows = True

    def _build(self, shape: _Shape) -> nn.Module:
        from ._sequence import Autoregression

        return Autoregression(self, shape.horizon, shape.outputs, shape.roles)


@dataclass(frozen=True, kw_only=True)
class xLSTM(Neural):
    """Stabilized exponential-gate recurrent memory.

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
    xLSTM
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.xLSTM(context=24, max_updates=10)
    """

    def _build(self, shape: _Shape) -> nn.Module:
        from ._networks import _Recurrent

        return _Recurrent(self, shape, cell="xlstm")


@dataclass(frozen=True, kw_only=True)
class TCN(Neural):
    """Dilated causal convolutions with residual connections.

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
    kernel_size
        Number of time steps in each filter.

    Returns
    -------
    TCN
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.TCN(context=24, max_updates=10)
    """

    kernel_size: int = 3

    def _build(self, shape: _Shape) -> nn.Module:
        from ._networks import _Convolution

        return _Convolution(self, shape, kernel_size=self.kernel_size)


@dataclass(frozen=True, kw_only=True)
class BiTCN(Neural):
    """Forward and backward temporal convolution stacks.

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
    kernel_size
        Number of time steps in each filter.

    Returns
    -------
    BiTCN
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.BiTCN(context=24, max_updates=10)
    """

    kernel_size: int = 3

    def _build(self, shape: _Shape) -> nn.Module:
        from ._networks import _Convolution

        return _Convolution(self, shape, kernel_size=self.kernel_size, bidirectional=True)


@dataclass(frozen=True, kw_only=True)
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

    def _build(self, shape: _Shape) -> nn.Module:
        from ._networks import _Convolution

        return _Convolution(self, shape, top_k=self.top_k)


@dataclass(frozen=True, kw_only=True)
class TFT(Neural):
    """Gated temporal fusion with recurrent and attention layers.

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
    n_heads
        Number of attention heads. Must divide hidden_size.
    series_batch_size
        Number of series per minibatch before sampling windows.
    num_lr_decays
        Number of evenly spaced learning rate halvings over max_updates.

    Returns
    -------
    TFT
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.TFT(context=24, max_updates=10)
    """

    n_heads: int = 4
    hidden_size: int = 128
    n_layers: int = 1
    dropout: float = 0.1
    scaler: str | None = "robust"
    _sample_windows = True

    def _build(self, shape: _Shape) -> nn.Module:
        from ._fusion import TemporalFusion

        return TemporalFusion(self, shape.context, shape.horizon, shape.outputs, shape.roles)


@dataclass(frozen=True, kw_only=True)
class VanillaTransformer(Neural):
    """Self-attention over time with positional embeddings.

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
    n_heads
        Number of attention heads. Must divide hidden_size.

    Returns
    -------
    VanillaTransformer
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.VanillaTransformer(context=24, max_updates=10)
    """

    n_heads: int = 4

    def _build(self, shape: _Shape) -> nn.Module:
        from ._networks import _Attention

        return _Attention(self, shape, mode="standard")


@dataclass(frozen=True, kw_only=True)
class Informer(Neural):
    """Sparse query attention with temporal distillation.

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
    n_heads
        Number of attention heads. Must divide hidden_size.

    Returns
    -------
    Informer
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.Informer(context=24, max_updates=10)
    """

    n_heads: int = 4

    def _build(self, shape: _Shape) -> nn.Module:
        from ._networks import _Attention

        return _Attention(self, shape, mode="sparse")


@dataclass(frozen=True, kw_only=True)
class Autoformer(Neural):
    """Seasonal decomposition with lag autocorrelation mixing.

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
    kernel_size
        Number of time steps in each filter.

    Returns
    -------
    Autoformer
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.Autoformer(context=24, max_updates=10)
    """

    kernel_size: int = 5

    def _build(self, shape: _Shape) -> nn.Module:
        from ._networks import _Spectral

        return _Spectral(self, shape, autocorrelation=True, kernel_size=self.kernel_size)


@dataclass(frozen=True, kw_only=True)
class FEDformer(Neural):
    """Fourier mode mixing with trend decomposition.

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
    modes
        Number of low-frequency Fourier modes to retain.

    Returns
    -------
    FEDformer
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.FEDformer(context=24, max_updates=10)
    """

    modes: int = 8

    def _build(self, shape: _Shape) -> nn.Module:
        from ._networks import _Spectral

        return _Spectral(self, shape, modes=self.modes)


@dataclass(frozen=True, kw_only=True)
class PatchTST(Neural):
    """Channel-independent attention on temporal patches.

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
    n_heads
        Number of attention heads. Must divide hidden_size.
    patch_len
        Number of observations in a patch.
    stride
        Spacing of successive patches.
    series_batch_size
        Number of series per minibatch before sampling windows.
    num_lr_decays
        Number of evenly spaced learning rate halvings over max_updates.
    linear_hidden_size
        Width of the feed-forward sublayer in each attention block.

    Returns
    -------
    PatchTST
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.PatchTST(context=24, max_updates=10)
    """

    covariates: ClassVar[bool] = False
    n_heads: int | None = None
    patch_len: int = 16
    stride: int = 8
    hidden_size: int = 128
    linear_hidden_size: int = 256
    n_layers: int = 3
    learning_rate: float = 1e-4
    dropout: float = 0.2
    scaler: str | None = None
    _sample_windows = True

    def __post_init__(self) -> None:
        """Choose a compatible head count and validate patch dimensions."""
        if self.n_heads is None:
            object.__setattr__(
                self, "n_heads", next(i for i in (16, 8, 4, 2, 1) if self.hidden_size % i == 0)
            )
        super().__post_init__()
        if min(self.patch_len, self.stride, self.linear_hidden_size) <= 0:
            raise ValueError("patch_len, stride and linear_hidden_size must be positive")

    def _build(self, shape: _Shape) -> nn.Module:
        from ._patch import PatchEncoder

        return PatchEncoder(self, shape.context, shape.horizon, shape.outputs)


@dataclass(frozen=True, kw_only=True)
class iTransformer(Neural):
    """Cross-channel attention with one token for each series.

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
    n_heads
        Number of attention heads. Must divide hidden_size.

    Returns
    -------
    iTransformer
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.iTransformer(context=24, max_updates=10)
    """

    multivariate: ClassVar[bool] = True
    n_heads: int = 4

    def _build(self, shape: _Shape) -> nn.Module:
        from ._networks import _Attention

        return _Attention(self, shape, mode="inverted")


@dataclass(frozen=True, kw_only=True)
class TimeXer(Neural):
    """Attention between temporal patches and exogenous series tokens.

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
    n_heads
        Number of attention heads. Must divide hidden_size.
    patch_len
        Number of observations in a patch.

    Returns
    -------
    TimeXer
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.TimeXer(context=24, max_updates=10)
    """

    multivariate: ClassVar[bool] = True
    n_heads: int = 4
    patch_len: int = 8

    def _build(self, shape: _Shape) -> nn.Module:
        from ._networks import _Attention

        return _Attention(self, shape, mode="cross")


@dataclass(frozen=True, kw_only=True)
class KAN(Neural):
    """Learned univariate spline maps on network edges.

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
    grid_size
        Number of nonlinear basis functions per input.

    Returns
    -------
    KAN
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.KAN(context=24, max_updates=10)
    """

    grid_size: int = 8

    def _build(self, shape: _Shape) -> nn.Module:
        from ._networks import _KAN

        return _KAN(self, shape, experts=1)


@dataclass(frozen=True, kw_only=True)
class RMoK(Neural):
    """Routing between nonlinear basis experts for each series.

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
    grid_size
        Number of nonlinear basis functions per input.

    Returns
    -------
    RMoK
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.RMoK(context=24, max_updates=10)
    """

    multivariate: ClassVar[bool] = True
    grid_size: int = 8

    def _build(self, shape: _Shape) -> nn.Module:
        from ._networks import _KAN

        return _KAN(self, shape, experts=3)


@dataclass(frozen=True, kw_only=True)
class StemGNN(Neural):
    """Graph spectral and temporal Fourier filtering.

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
    StemGNN
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.StemGNN(context=24, max_updates=10)
    """

    multivariate: ClassVar[bool] = True

    def _build(self, shape: _Shape) -> nn.Module:
        from ._networks import _Spectral

        return _Spectral(self, shape, graph=True)


@dataclass(frozen=True, kw_only=True)
class TimeLLM(Neural):
    """Reprogram temporal patches into a frozen language model.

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
    checkpoint
        Local path or hub identifier for the frozen language model.
    revision
        Hub revision to load.
    patch_len
        Number of observations in a patch.

    Returns
    -------
    TimeLLM
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.TimeLLM(context=24, max_updates=10)
    """

    checkpoint: str = "openai-community/gpt2"
    revision: str | None = None
    patch_len: int = 8

    def _build(self, shape: _Shape) -> nn.Module:
        from ._networks import _Language

        return _Language(self, shape.context, shape.horizon, shape.outputs)


@dataclass(frozen=True, kw_only=True)
class HINT(Neural):
    """Mixture forecasting with optional linear hierarchical reconciliation.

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
    model
        Network that emits the parameters of the mixture.
    reconciliation
        Optional square projection matrix in sorted series order.

    Returns
    -------
    HINT
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.HINT(context=24, max_updates=10)
    """

    multivariate: ClassVar[bool] = True
    model: Neural | None = None
    reconciliation: Any = None
    loss: str = "gmm"

    def _build(self, shape: _Shape) -> nn.Module:
        model = self.model or MLP(
            context=shape.context, hidden_size=self.hidden_size, n_layers=self.n_layers
        )
        return model._build(shape)
