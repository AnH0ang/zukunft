"""Load a TimesFM 2.5 PyTorch checkpoint."""

from __future__ import annotations

from collections.abc import Sequence
from importlib import import_module
from importlib.util import find_spec
from typing import TYPE_CHECKING, Protocol

import polars as pl
from attrs import frozen

from zukunft.models.capabilities import Capabilities
from zukunft.panel import Panel

from .base import _TARGET_ONLY, Pretrained, target_values
from .outputs import ForecastArray, as_array, prediction_frame

if TYPE_CHECKING:
    import numpy as np

type Covariates = dict[str, list[str | float | list[str | float]]]


class Config(Protocol):
    """Forecast settings read from a compiled TimesFM checkpoint."""

    return_backcast: bool


class Checkpoint(Protocol):
    """Compiled TimesFM model used for inference."""

    forecast_config: Config

    def forecast(
        self, *, inputs: list[np.ndarray], horizon: int
    ) -> tuple[ForecastArray, ForecastArray]:
        """Return point and quantile forecasts from target histories."""
        ...

    def forecast_with_covariates(
        self, *, inputs: list[np.ndarray], **covariates: Covariates
    ) -> tuple[ForecastArray, ForecastArray]:
        """Return point and quantile forecasts using the supplied covariates."""
        ...


_DECILES = [i / 10 for i in range(1, 10)]


@frozen
class TimesFM(Pretrained[Checkpoint]):
    """Load a TimesFM 2.5 PyTorch checkpoint.

    The pretrained transformer groups recent observations into patches
    and decodes blocks of future values. It produces point forecasts and
    quantiles without updating its weights on the supplied history.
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

    References
    ----------
    [Abhimanyu Das et al. (2024). "A decoder-only foundation model for
    time-series forecasting"](https://proceedings.mlr.press/v235/das24c.html).

    [Google Research. "TimesFM 2.5
    model card"](https://huggingface.co/google/timesfm-2.5-200m-pytorch).
    """

    _compiled_horizon = True

    @property
    def capabilities(self) -> Capabilities:
        """Enable XReg when both optional regression dependencies are available."""
        xreg = all(find_spec(k) for k in ("jax", "sklearn"))
        return _TARGET_ONLY.replace(static=xreg, known=xreg)

    def load_model(self, panel: Panel, h: int, context: int) -> Checkpoint:
        """Initialize TimesFM for the configured checkpoint."""
        package = import_module("timesfm")
        model = package.TimesFM_2p5_200M_torch.from_pretrained(
            self.checkpoint, torch_compile=False, revision=self.revision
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

    def predict_batch(
        self,
        model: Checkpoint,
        panel: Panel,
        groups: list[pl.DataFrame],
        h: int,
        qs: Sequence[float],
    ) -> pl.DataFrame:
        """Convert the panel batch to TimesFM inputs and return aligned forecasts."""
        history = [target_values(group, panel, h) for group in groups]
        if model.forecast_config.return_backcast:
            covariates: dict[str, Covariates] = {}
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
        return prediction_frame(as_array(point)[:, :h], as_array(preds)[:, :h, 1:], _DECILES, qs)
