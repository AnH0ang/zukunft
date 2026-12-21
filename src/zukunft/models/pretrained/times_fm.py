"""Load a TimesFM 2.5 PyTorch checkpoint."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from importlib import import_module
from importlib.util import find_spec
from typing import Any

import polars as pl

from ...base import Capabilities
from ...panel import Panel
from .base import _TARGET_ONLY, Pretrained, target_values
from .outputs import as_array, prediction_frame

_DECILES = [i / 10 for i in range(1, 10)]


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

    def load_model(self, panel: Panel, h: int, context: int) -> Any:
        """Initialize TimesFM for the configured checkpoint."""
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

    def predict_batch(
        self, model: Any, panel: Panel, groups: list[pl.DataFrame], h: int, qs: Sequence[float]
    ) -> pl.DataFrame:
        """Convert the panel batch to TimesFM inputs and return aligned forecasts."""
        history = [target_values(group, panel, h) for group in groups]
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
        return prediction_frame(as_array(point)[:, :h], as_array(preds)[:, :h, 1:], _DECILES, qs)
