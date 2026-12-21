"""Shared checkpoint configuration, fitting and prediction for pretrained models."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Self

import numpy as np
import polars as pl
from attrs import define, evolve, field, frozen

from ...base import Capabilities
from ...panel import Panel, steps

if TYPE_CHECKING:
    from ...transforms import TransformStage

_TARGET_ONLY = Capabilities(
    static=False, known=False, observed=False, quantiles=True, requires_h=False
)
_COVARIATES = _TARGET_ONLY.replace(known=True, observed=True)


def checkpoint_config(checkpoint: str | Path) -> dict[str, object]:
    """Local checkpoints may be renamed without changing their architecture."""
    path = Path(checkpoint) / "config.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def checkpoint_name(value: str | Path) -> str:
    """Normalize a local path or model hub ID to a checkpoint name."""
    if not value:
        raise ValueError("Provide a model hub ID or checkpoint path")
    return str(value)


@frozen(kw_only=True)
class Pretrained[Backend](ABC):
    """Common checkpoint, revision, context and role declaration."""

    checkpoint: str = field(kw_only=False, converter=checkpoint_name)
    context: int | str = 512
    revision: str | None = None
    transforms: tuple[TransformStage, ...] = field(default=(), converter=tuple)
    seed: int = 0

    _compiled_horizon: ClassVar[bool] = False

    def replace(self, **changes: object) -> Self:
        """Return a checkpoint specification with updated inference settings."""
        return evolve(self, **changes)

    def __attrs_post_init__(self) -> None:
        """Check context length."""
        if isinstance(self.context, int) and self.context < 1:
            raise ValueError("context must be positive")

    @property
    @abstractmethod
    def capabilities(self) -> Capabilities:
        """Return supported roles and native quantiles."""

    @property
    def revision_options(self) -> dict[str, str]:
        """Select the requested checkpoint revision when one is supplied."""
        return {"revision": self.revision} if self.revision else {}

    @abstractmethod
    def load_model(self, panel: Panel, h: int, context: int) -> Backend:
        """Initialize the backend for the requested context and horizon."""

    @abstractmethod
    def predict_batch(
        self, model: Backend, panel: Panel, groups: list[pl.DataFrame], h: int, qs: Sequence[float]
    ) -> pl.DataFrame:
        """Forecast a batch of series with the loaded backend."""

    def load_checkpoint(self, panel: Panel, h: int, context: int) -> Backend:
        """Load the checkpoint and identify any missing optional dependency."""
        try:
            return self.load_model(panel, h, context)
        except ImportError as error:
            extra = type(self).__name__.lower()
            raise ImportError(f"Install zukunft[{extra}] to load {self.checkpoint}") from error

    @contextmanager
    def inference_mode(self) -> Generator[None]:
        """Disable gradient tracking and seed PyTorch for inference."""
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

    def fit(
        self, panel: Panel, h: int, quantiles: Sequence[float] | None = None
    ) -> FittedPretrained[Backend]:
        """Load a pinned model without updating its weights."""
        context = steps(self.context, panel.freq)
        data = context_frame(panel, self, context, 0)
        model = self.load_checkpoint(panel, h, context)
        return FittedPretrained(self, model, data, context, h)


def target_values(group: pl.DataFrame, panel: Panel, h: int) -> np.ndarray:
    """Extract the historical target without forecast rows."""
    return group[panel.target].head(len(group) - h).cast(pl.Float32).to_numpy()


def context_frame(p: Panel, m: Pretrained, context: int, h: int) -> pl.DataFrame:
    """Select the requested history window and future inputs for each series."""
    return (
        p.indexed()
        .filter(pl.col("__step").is_between(1 - context, h))
        .select(*p.keys, p.time, *m.inputs(p), "__step")
        .collect()
    )


@define(eq=False, slots=False)
class FittedPretrained[Backend]:
    """A loaded checkpoint and its resolved context and forecast length."""

    spec: Pretrained[Backend]
    model: Backend | None
    history: pl.DataFrame
    context: int
    h: int

    def __getstate__(self) -> dict[str, object]:
        """Omit the loaded model so prediction reloads it from the checkpoint."""
        return {**vars(self), "model": None}

    def predict(
        self, panel: Panel, h: int, quantiles: Sequence[float] | None = None
    ) -> pl.DataFrame:
        """Run the loaded backend on successive batches of series."""
        qs = tuple(quantiles or ())
        if self.model is None or (self.spec._compiled_horizon and h > self.h):
            self.model = self.spec.load_checkpoint(panel, h, self.context)
            self.h = h
        frame = context_frame(panel, self.spec, self.context, h)
        future = frame.filter(pl.col("__step") > 0).select(*panel.keys, panel.time)
        groups = frame.partition_by(panel.keys, maintain_order=True)
        with self.spec.inference_mode():
            result = self.spec.predict_batch(self.model, panel, groups, h, qs)
        if len(result) != len(future):
            raise ValueError("Checkpoint returned an unexpected forecast length")
        return future.hstack(result)
