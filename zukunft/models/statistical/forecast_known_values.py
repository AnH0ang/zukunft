"""Prescribed forecasts keyed by the panel's series and calendar."""

from __future__ import annotations

from collections.abc import Sequence
from math import isfinite
from typing import TYPE_CHECKING, ClassVar, Literal

import polars as pl
from attrs import cmp_using, field, frozen, validators

from zukunft.frames import Frame
from zukunft.models.capabilities import Capabilities

from .base import Statistical
from .parameters import Lengths, positive_integer

if TYPE_CHECKING:
    from zukunft.forecaster.engine import FittedModel
    from zukunft.transforms import TransformStage
    from zukunft.uncertainty.sampling import PathSampler


def _snapshot(frame: Frame) -> pl.DataFrame:
    return frame.lazy().collect()


_FILL: dict[str, Literal["backward", "forward", "nearest"]] = {
    "ffill": "backward",
    "pad": "backward",
    "bfill": "forward",
    "backfill": "forward",
    "nearest": "nearest",
}


@frozen
class ForecastKnownValues(Statistical):
    """Replay a fixed schedule of expert forecasts on the requested calendar.

    The model matches the supplied forecasts to each series and timestamp,
    then fills gaps according to `method` and `fill_value`. It never reads
    future observations from the panel. In a backtest the same schedule is
    visible at every cutoff, so supply only values available at forecast time.

    Parameters
    ----------
    y_known
        Polars frame with one numeric forecast for each series key and
        timestamp. A lazy frame is collected when creating the model.
    method
        Match exactly by default. "ffill" or "pad" uses an earlier supplied
        value. "bfill" or "backfill" uses a later one. "nearest" uses the
        closest supplied timestamp, preferring the later one on a tie.
    fill_value
        Fallback when no value matches. Omit it to reject missing forecasts.
    limit
        Maximum consecutive grid points filled from one supplied value
        with forward or backward filling.
    value
        Name of the forecast column. Defaults to the panel's target name.

    Returns
    -------
    ForecastKnownValues
        A local point forecaster for prescribed values.

    References
    ----------
    [sktime developers. "ForecastKnownValues" in the sktime
    API](https://www.sktime.net/docs/api-reference/sktimeforecastingdummyforecastknownvalues/).
    """

    y_known: pl.DataFrame = field(
        converter=_snapshot, repr=False, eq=cmp_using(eq=pl.DataFrame.equals), hash=False
    )
    method: str | None = field(default=None, validator=validators.optional(validators.in_(_FILL)))
    fill_value: float | None = None
    limit: int | None = field(default=None, validator=validators.optional(positive_integer))
    value: str | None = field(default=None, kw_only=True)
    season: Lengths = field(default=1, init=False)
    transforms: tuple[TransformStage, ...] = field(default=(), init=False)
    capabilities: ClassVar[Capabilities] = Statistical.capabilities.replace(quantiles=False)
    _parametric_errors = False

    def __attrs_post_init__(self) -> None:
        """Check the missing-value policy."""
        if self.limit is not None and self.method in (None, "nearest"):
            raise ValueError("limit requires a directional fill method")
        if self.fill_value is not None and not isfinite(self.fill_value):
            raise ValueError("fill_value must be finite")

    def fit_state(
        self,
        history: pl.DataFrame,
        keys: Sequence[str],
        time: str,
        target: str,
        state: pl.DataFrame | None,
    ) -> pl.DataFrame:
        """Select supplied schedules for the series in this batch."""
        ids = [*keys, time]
        value = self.value or target
        if not {*ids, value} <= set(self.y_known.columns) or value in ids:
            raise ValueError("y_known needs panel keys, time and a separate forecast column")
        if not self.y_known.schema[value].is_numeric():
            raise ValueError("y_known requires a numeric forecast column")
        schedule = self.y_known.select(*ids, pl.col(value).cast(pl.Float64).alias("pred"))
        if schedule.schema[time].is_integer() and history.schema[time].is_integer():
            schedule = schedule.with_columns(pl.col(time).cast(history.schema[time]))
        if schedule.schema[time] != history.schema[time] or schedule[time].null_count():
            raise ValueError("y_known needs non-null timestamps matching the panel time type")
        if not schedule["pred"].is_finite().fill_null(False).all():
            raise ValueError("y_known requires finite forecasts")
        if schedule.select(ids).is_duplicated().any():
            raise ValueError("y_known needs unique key and timestamp combinations")
        return (
            schedule.join(history.select(keys), on=keys, how="semi", nulls_equal=True)
            .sort(ids)
            .group_by(keys, maintain_order=True)
            .agg(time, "pred")
        )

    def insample_frame(
        self, state: pl.DataFrame, history: pl.DataFrame, keys: Sequence[str], time: str
    ) -> pl.DataFrame:
        """Only report historical predictions explicitly present in the schedule."""
        ids = [*keys, time]
        return history.select(ids).join(
            state.explode(time, "pred"), on=ids, nulls_equal=True, maintain_order="left"
        )

    def predict_frame(
        self,
        state: pl.DataFrame,
        future: pl.DataFrame,
        keys: Sequence[str],
        time: str,
        quantiles: Sequence[float] | None = None,
        *,
        components: bool = False,
    ) -> pl.DataFrame:
        """Align the prescribed values to the exact forecast grid."""
        if components or quantiles:
            raise ValueError("ForecastKnownValues only supplies point forecasts")
        ids = [*keys, time]
        grid = future.select(ids).sort(ids)
        schedule = state.explode(time, "pred")
        if self.method is None:
            rows = grid.join(schedule, on=ids, how="left", nulls_equal=True, maintain_order="left")
        else:
            strategy = _FILL[self.method]
            rows = grid.join_asof(
                schedule.with_columns(pl.col(time).alias("__source")),
                on=time,
                by=list(keys),
                strategy=strategy,
                check_sortedness=False,
            )
            if self.limit is not None:
                count = (
                    (pl.col(time) != pl.col("__source"))
                    .cast(pl.UInt32)
                    .cum_sum()
                    .over(*keys, "__source", order_by=time, descending=strategy == "forward")
                )
                rows = rows.with_columns(pl.when(count <= self.limit).then("pred"))
            rows = rows.drop("__source")
        if self.fill_value is not None:
            return rows.with_columns(pl.col("pred").fill_null(float(self.fill_value)))
        if rows["pred"].null_count():
            raise ValueError("y_known is missing a forecast for the requested series or timestamps")
        return rows

    def sample_paths(
        self, sampler: PathSampler, fit: FittedModel, base: pl.DataFrame
    ) -> pl.DataFrame:
        """Repeat the prescribed forecasts unchanged in each path."""
        samples = pl.int_range(sampler.n, dtype=pl.UInt32, eager=True).alias("sample")
        return base.join(samples.to_frame(), how="cross")
