"""Optional zero-shot model adapters.

Only the hosted TimeGPT adapter transmits a panel to a remote service. All
other adapters resolve checkpoint files and run inference on the local host.
"""

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import polars as pl

from .._utils import Spec, qname
from ..base import Capabilities
from ..panel import Panel, steps

__all__ = ["Chronos", "TimesFM", "TimeGPT"]

_DECILES = [i / 10 for i in range(1, 10)]
_TARGET_ONLY = Capabilities(
    static=False, known=False, observed=False, quantiles=True, requires_h=False
)
_COVARIATES = _TARGET_ONLY.replace(known=True, observed=True)


def _config(checkpoint: str | Path) -> dict[str, Any]:
    """Local checkpoints may be renamed without changing their architecture."""
    path = Path(checkpoint) / "config.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _array(x: Any) -> np.ndarray:
    if isinstance(x, list):
        return np.stack([_array(i) for i in x])
    if hasattr(x, "detach"):
        x = x.detach().cpu().float().numpy()
    return np.asarray(x, dtype=float)


def _values(
    point: Any, predictions: Any, levels: Sequence[float], requested: Sequence[float]
) -> pl.DataFrame:
    mean = _array(point).reshape(-1)
    result = {"pred": mean}
    if requested:
        data = _array(predictions).reshape(len(mean), len(levels))
        order = np.argsort(levels)
        axis = np.asarray(levels)[order]
        data = data[:, order]
        for q in requested:
            if q < axis[0] - 1e-7 or q > axis[-1] + 1e-7:
                raise ValueError(
                    f"Requested quantile {q} outside checkpoint range [{axis[0]}, {axis[-1]}]"
                )
            right = min(int(axis.searchsorted(q)), len(axis) - 1)
            if right == 0 or abs(axis[right] - q) < 1e-7:
                v = data[:, right]
            else:
                r = (q - axis[right - 1]) / (axis[right] - axis[right - 1])
                v = (1 - r) * data[:, right - 1] + r * data[:, right]
            result[qname(q)] = v
    return pl.DataFrame(result)


@dataclass(frozen=True)
class Pretrained(Spec, ABC):
    """Common checkpoint, revision, context and role declaration."""

    checkpoint: str | Path
    context: int | str = field(default=512, kw_only=True)
    revision: str | None = field(default=None, kw_only=True)
    transforms: Sequence[Any] = field(default=(), kw_only=True)
    seed: int = field(default=0, kw_only=True)

    _roles: ClassVar[Capabilities] = _TARGET_ONLY
    _uses_torch: ClassVar[bool] = True
    _compiled_horizon: ClassVar[bool] = False

    def __post_init__(self) -> None:
        if not self.checkpoint:
            raise ValueError("Provide a model hub ID or checkpoint path")
        if isinstance(self.context, int) and self.context < 1:
            raise ValueError("context must be positive")
        object.__setattr__(self, "transforms", tuple(self.transforms))
        object.__setattr__(self, "checkpoint", str(self.checkpoint))

    @property
    def capabilities(self) -> Capabilities:
        """Return supported roles and native quantiles."""
        return self._roles

    @property
    def _revision(self) -> dict[str, str]:
        return {"revision": self.revision} if self.revision else {}

    @abstractmethod
    def _load(self, panel: Panel, h: int, context: int) -> Any: ...

    @abstractmethod
    def _predict_batch(
        self, model: Any, panel: Panel, groups: list[pl.DataFrame], h: int, qs: Sequence[float]
    ) -> pl.DataFrame: ...

    def _load_checkpoint(self, panel: Panel, h: int, context: int) -> Any:
        try:
            return self._load(panel, h, context)
        except ImportError as error:
            extra = type(self).__name__.lower()
            raise ImportError(f"Install zukunft[{extra}] to load {self.checkpoint}") from error

    @contextmanager
    def _inference(self) -> Generator[None]:
        if not self._uses_torch:
            yield
            return
        import torch

        with torch.inference_mode(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            yield

    def inputs(self, panel: Panel) -> tuple[str, ...]:
        """Resolve the role columns read by this model."""
        roles = self.capabilities
        static = panel.static if roles.static else ()
        known = panel.known if roles.known else ()
        observed = panel.observed if roles.observed else ()
        return (panel.target, *static, *known, *observed)

    def fit(self, panel: Panel, h: int, quantiles: Sequence[float] | None = None) -> _Fitted:
        """Load a pinned model without updating its weights."""
        context = steps(self.context, panel.freq)
        data = _context(panel, self, context, 0)
        model = self._load_checkpoint(panel, h, context)
        return _Fitted(self, model, data, context, h)


def _target(group: pl.DataFrame, panel: Panel, h: int) -> np.ndarray:
    return group[panel.target].head(len(group) - h).cast(pl.Float32).to_numpy()


@dataclass(frozen=True)
class Chronos(Pretrained):
    """Load a Chronos, Chronos-Bolt, Chronos-2 or Chronos-3 checkpoint.

    Parameters
    ----------
    checkpoint
        Local directory or hub identifier.
    context
        Number of recent observations supplied as context.
    revision
        Optional checkpoint revision.
    transforms
        Ordered transformations applied before fitting and reversed after
        prediction.
    seed
        Random seed used for local stochastic inference.

    Returns
    -------
    Chronos
        Zero-shot forecast specification. Loading starts at fit.

    Examples
    --------
    >>> model = Chronos("amazon/chronos-2", context=512)
    """

    @property
    def capabilities(self) -> Capabilities:
        """Resolve covariate support from the checkpoint pipeline or hub ID."""
        pipeline = _config(self.checkpoint).get("chronos_pipeline_class")
        covariates = (
            pipeline in {"Chronos2Pipeline", "Chronos3Pipeline"}
            if pipeline
            else any(f"chronos-{v}" in str(self.checkpoint).lower() for v in (2, 3))
        )
        return _COVARIATES if covariates else _TARGET_ONLY

    def _load(self, panel: Panel, h: int, context: int) -> Any:
        return import_module("chronos").BaseChronosPipeline.from_pretrained(
            str(self.checkpoint), **self._revision
        )

    def _predict_batch(
        self, model: Any, panel: Panel, groups: list[pl.DataFrame], h: int, qs: Sequence[float]
    ) -> pl.DataFrame:
        import torch

        if self.capabilities.known and (panel.known or panel.observed):
            inputs = []
            for group in groups:
                history = group.head(len(group) - h)
                inputs.append(
                    {
                        "target": history[panel.target].cast(pl.Float32).to_numpy(),
                        "past_covariates": {
                            k: history[k].to_numpy() for k in (*panel.known, *panel.observed)
                        },
                        "future_covariates": {k: group[k].tail(h).to_numpy() for k in panel.known},
                    }
                )
        else:
            inputs = [torch.tensor(_target(group, panel, h)) for group in groups]
        levels = list(getattr(model, "quantiles", None) or qs or [0.5])
        preds, point = model.predict_quantiles(inputs, prediction_length=h, quantile_levels=levels)
        return _values(point, preds, levels, qs)


@dataclass(frozen=True)
class TimesFM(Pretrained):
    """Load a TimesFM 2.5 PyTorch checkpoint.

    With JAX and scikit-learn installed, TimesFM uses its XReg regression
    step for static and known covariates. It otherwise reads the target alone.

    Parameters
    ----------
    checkpoint
        Local directory or hub identifier.
    context
        Number of recent observations supplied as context.
    revision
        Optional checkpoint revision.
    transforms
        Ordered transformations applied before fitting and reversed after
        prediction.
    seed
        Random seed used for local stochastic inference.

    Returns
    -------
    TimesFM
        Zero-shot forecast specification. Loading starts at fit.

    Examples
    --------
    >>> model = TimesFM("google/timesfm-2.5-200m-pytorch")
    """

    _compiled_horizon = True

    @property
    def capabilities(self) -> Capabilities:
        """Enable XReg when both optional regression dependencies are available."""
        xreg = all(find_spec(k) for k in ("jax", "sklearn"))
        return _TARGET_ONLY.replace(static=xreg, known=xreg)

    def _load(self, panel: Panel, h: int, context: int) -> Any:
        package = import_module("timesfm")
        model = package.TimesFM_2p5_200M_torch.from_pretrained(
            str(self.checkpoint), torch_compile=False, revision=self.revision
        )
        model.compile(
            package.ForecastConfig(
                max_context=context,
                max_horizon=h,
                return_backcast=len(self.inputs(panel)) > 1,
                normalize_inputs=True,
                use_continuous_quantile_head=True,
                fix_quantile_crossing=True,
            )
        )
        return model

    def _predict_batch(
        self, model: Any, panel: Panel, groups: list[pl.DataFrame], h: int, qs: Sequence[float]
    ) -> pl.DataFrame:
        history = [_target(group, panel, h) for group in groups]
        if model.forecast_config.return_backcast:
            covariates: dict[str, dict[str, list[Any]]] = {}
            for column in (*panel.known, *panel.static):
                dynamic = column in panel.known
                role = "dynamic" if dynamic else "static"
                kind = "numerical" if groups[0].schema[column].is_numeric() else "categorical"
                values = [g[column].to_list() if dynamic else g[column][0] for g in groups]
                covariates.setdefault(f"{role}_{kind}_covariates", {})[column] = values
            point, preds = model.forecast_with_covariates(inputs=history, **covariates)
        else:
            point, preds = model.forecast(inputs=history, horizon=h)
        # Static-only XReg returns max_horizon, rounded up to a whole output patch.
        return _values(_array(point)[:, :h], _array(preds)[:, :h, 1:], _DECILES, qs)


@dataclass(frozen=True)
class TimeGPT(Pretrained):
    """Send declared model inputs to the Nixtla service when predicting.

    Parameters
    ----------
    api_key
        Nixtla credential. Defaults to NIXTLA_API_KEY and is omitted when saved.
    checkpoint
        Nixtla model name.
    context
        Number of recent observations supplied to the service.
    revision
        Optional hosted model version. It takes precedence over checkpoint.
    transforms
        Ordered transformations applied before fitting and reversed after
        prediction.
    seed
        Shared adapter setting. The hosted request sends no random seed.

    Returns
    -------
    TimeGPT
        Zero-shot forecast specification. Loading starts at fit.

    Examples
    --------
    >>> model = TimeGPT(context=128)
    """

    checkpoint: str = "timegpt-2.1"
    api_key: str | None = field(default=None, repr=False, kw_only=True)

    _roles = _COVARIATES
    _uses_torch = False

    def __getstate__(self) -> dict[str, Any]:
        """Exclude credentials and runtime clients from saved specifications."""
        return {**vars(self), "api_key": None}

    def _load(self, panel: Panel, h: int, context: int) -> Any:
        key = self.api_key or os.getenv("NIXTLA_API_KEY")
        if not key:
            raise ValueError("TimeGPT needs api_key= or NIXTLA_API_KEY")
        client = import_module("nixtla").NixtlaClient
        return client(api_key=key)

    def _predict_batch(
        self, model: Any, panel: Panel, groups: list[pl.DataFrame], h: int, qs: Sequence[float]
    ) -> pl.DataFrame:
        # Do not transmit key values or any undeclared columns.
        series = pl.concat(
            [g.with_columns(pl.lit(str(i)).alias("_zk_id")) for i, g in enumerate(groups)]
        )
        data = series.filter(pl.col("__step") <= 0).drop("__step")
        known = (
            series.filter(pl.col("__step") > 0).select("_zk_id", panel.time, *panel.known)
            if panel.known
            else None
        )
        dtype = data.schema[panel.time]
        freq = None if dtype.is_integer() else panel.freq
        result = model.forecast(
            df=data.drop(panel.keys),
            id_col="_zk_id",
            time_col=panel.time,
            target_col=panel.target,
            X_df=known,
            h=h,
            model=self.revision or self.checkpoint,
            quantiles=list(qs) or None,
            hist_exog_list=list(panel.observed) or None,
            freq=int(panel.freq[:-1]) if freq is None else freq,
        )
        sorted_result = result.sort(pl.col("_zk_id").cast(pl.UInt32), panel.time)
        expected = series.filter(pl.col("__step") > 0).select("_zk_id", panel.time)
        actual = sorted_result.select(
            pl.col("_zk_id").cast(pl.String), pl.col(panel.time).cast(dtype)
        )
        if not expected.equals(actual):
            raise ValueError("TimeGPT returned unexpected series or timestamps")
        return sorted_result.select(
            pl.col("TimeGPT").cast(pl.Float64).alias("pred"),
            *[pl.col(f"TimeGPT-q-{int(q * 100)}").cast(pl.Float64).alias(qname(q)) for q in qs],
        )


def _context(p: Panel, m: Pretrained, context: int, h: int) -> pl.DataFrame:
    return (
        p._indexed()
        .filter(pl.col("__step").is_between(1 - context, h))
        .select(*p.keys, p.time, *m.inputs(p), "__step")
        .collect()
    )


@dataclass
class _Fitted:
    spec: Pretrained
    model: Any
    history: pl.DataFrame
    context: int
    h: int

    def __getstate__(self) -> dict[str, Any]:
        """Exclude credentials and runtime clients from saved specifications."""
        return {**vars(self), "model": None}

    def predict(
        self, panel: Panel, h: int, quantiles: Sequence[float] | None = None
    ) -> pl.DataFrame:
        qs = tuple(quantiles or ())
        if self.model is None or (self.spec._compiled_horizon and h > self.h):
            self.model = self.spec._load_checkpoint(panel, h, self.context)
            self.h = h
        frame = _context(panel, self.spec, self.context, h)
        future = frame.filter(pl.col("__step") > 0).select(*panel.keys, panel.time)
        groups = frame.partition_by(panel.keys, maintain_order=True)
        with self.spec._inference():
            result = self.spec._predict_batch(self.model, panel, groups, h, qs)
        if len(result) != len(future):
            raise ValueError("Checkpoint returned an unexpected forecast length")
        return future.hstack(result)
