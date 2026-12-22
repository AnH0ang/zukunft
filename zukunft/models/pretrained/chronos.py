"""Load a Chronos, Chronos-Bolt, Chronos-2 or Chronos-3 checkpoint."""

from __future__ import annotations

from collections.abc import Sequence
from importlib import import_module
from typing import TYPE_CHECKING, Protocol

import polars as pl
from attrs import frozen

from zukunft.models.capabilities import Capabilities
from zukunft.panel import Panel

from .base import _COVARIATES, _TARGET_ONLY, Pretrained, checkpoint_config, target_values
from .outputs import ForecastArray, prediction_frame

if TYPE_CHECKING:
    import numpy as np
    from torch import Tensor


class Pipeline(Protocol):
    """Chronos pipeline for point and quantile forecasts."""

    def predict_quantiles(
        self,
        inputs: Sequence[Tensor | dict[str, np.ndarray | dict[str, np.ndarray]]],
        *,
        prediction_length: int,
        quantile_levels: list[float],
    ) -> tuple[ForecastArray, ForecastArray]:
        """Return quantile forecasts followed by point forecasts."""
        ...


@frozen
class Chronos(Pretrained[Pipeline]):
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
        pipeline = checkpoint_config(self.checkpoint).get("chronos_pipeline_class")
        covariates = (
            pipeline in {"Chronos2Pipeline", "Chronos3Pipeline"}
            if pipeline
            else any(f"chronos-{v}" in self.checkpoint.lower() for v in (2, 3))
        )
        return _COVARIATES if covariates else _TARGET_ONLY

    def load_model(self, panel: Panel, h: int, context: int) -> Pipeline:
        """Initialize Chronos for the configured checkpoint."""
        return import_module("chronos").BaseChronosPipeline.from_pretrained(
            self.checkpoint, **self.revision_options
        )

    def predict_batch(
        self,
        model: Pipeline,
        panel: Panel,
        groups: list[pl.DataFrame],
        h: int,
        qs: Sequence[float],
    ) -> pl.DataFrame:
        """Convert the panel batch to Chronos inputs and return aligned forecasts."""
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
            inputs = [torch.tensor(target_values(group, panel, h)) for group in groups]
        levels = list(getattr(model, "quantiles", None) or qs or [0.5])
        preds, point = model.predict_quantiles(inputs, prediction_length=h, quantile_levels=levels)
        return prediction_frame(point, preds, levels, qs)
