"""Logarithmic transformation and smearing correction for point forecasts."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import polars as pl
from attrs import field, frozen, validators

from zukunft.panel import Names, Panel

from .base import Stage
from .pipeline import TransformStage


@frozen
class Log1p(Stage):
    """Transform selected values to log scale with an optional bias correction."""

    kind = "log1p"
    bias: str | None = field(validator=validators.in_((None, "smearing")))

    def fit(self, panel: Panel) -> pl.LazyFrame:
        """Validate the inputs and initialize the smearing factor to one."""
        self.input_columns(panel)
        return pl.LazyFrame({"smearing": [1.0]})

    def apply(self, panel: Panel, state: pl.LazyFrame) -> Panel:
        """Apply the logarithm without joining the inverse-only smearing factor."""
        frame = self.apply_frame(panel, panel.frame)
        if panel._masked is None:
            frame = frame.sort(*panel.keys, panel.time)
        return panel.replace(frame=frame)

    def apply_frame(self, p: Panel, frame: pl.LazyFrame) -> pl.LazyFrame:
        """Take the logarithm of one plus each selected value."""
        return frame.with_columns(pl.col(c).cast(pl.Float64).log1p() for c in self.input_columns(p))

    def invert_frame(
        self, p: Panel, frame: pl.LazyFrame, state: pl.LazyFrame, values: list[str]
    ) -> pl.LazyFrame:
        """Reverse the logarithm and apply smearing only to the point forecast."""
        restored = []
        for column in values:
            value = pl.col(column).cast(pl.Float64).exp()
            if self.bias == "smearing" and column == "pred":
                value *= pl.col("_zk_smearing")
            restored.append((value - 1).alias(column))
        return frame.with_columns(restored)


def log1p(*, bias: str | None = None, on: Names | None = None, name: str = "log1p") -> Log1p:
    """Transform values with the natural logarithm of one plus the value.

    Parameters
    ----------
    bias
        Use 'smearing' to correct the point forecast with fitted residuals.
    on
        Column names or selector. The default is the target.
    name
        Unique stage name.

    Returns
    -------
    Stage
        A logarithmic transform.
    """
    return Log1p(name, bias, on=on)


def smearing(
    states: dict[str, pl.DataFrame],
    stages: Sequence[TransformStage],
    p: Panel,
    insample: Callable[[Panel], pl.DataFrame],
) -> None:
    """Only request fitted values when a log transform needs bias correction."""
    names = [s.name for s in stages if isinstance(s, Log1p) and s.bias == "smearing"]
    if not names:
        return
    ids = [*p.keys, p.time]
    data = p.frame.select(*ids, p.target).join(
        insample(p).lazy().select(*ids, "pred"), on=ids, nulls_equal=True
    )
    factor = (pl.col(p.target) + 1) / (pl.col("pred") + 1)
    correction = data.select(
        factor.filter(factor.is_finite()).mean().fill_null(1.0).alias("smearing")
    ).collect()
    for name in names:
        states[name] = correction
