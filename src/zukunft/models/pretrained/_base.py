"""Shared checkpoint configuration, fitting and prediction for pretrained models."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import polars as pl

from ..._utils import Spec
from ...base import Capabilities
from ...panel import Panel, steps

_TARGET_ONLY = Capabilities(
    static=False, known=False, observed=False, quantiles=True, requires_h=False
)
_COVARIATES = _TARGET_ONLY.replace(known=True, observed=True)


def _config(checkpoint: str | Path) -> dict[str, Any]:
    """Local checkpoints may be renamed without changing their architecture."""
    path = Path(checkpoint) / "config.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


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
