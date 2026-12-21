"""Send declared model inputs to the Nixtla service when predicting."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from importlib import import_module
from typing import Any

import polars as pl

from ...base.frames import qname
from ...panel import Panel
from .base import _COVARIATES, Pretrained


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

    def load_model(self, panel: Panel, h: int, context: int) -> Any:
        """Initialize TimeGPT for the configured checkpoint."""
        key = self.api_key or os.getenv("NIXTLA_API_KEY")
        if not key:
            raise ValueError("TimeGPT needs api_key= or NIXTLA_API_KEY")
        client = import_module("nixtla").NixtlaClient
        return client(api_key=key)

    def predict_batch(
        self, model: Any, panel: Panel, groups: list[pl.DataFrame], h: int, qs: Sequence[float]
    ) -> pl.DataFrame:
        """Convert the panel batch to TimeGPT inputs and return aligned forecasts."""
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
