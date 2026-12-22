"""Fixed and rolling rescaling of numeric columns."""

from __future__ import annotations

from collections.abc import Sequence

import polars as pl
from attrs import frozen

from zukunft.features import rolling_scale
from zukunft.panel import Length, Names, Panel, steps

from .base import BasePointTransform, state_prefix


@frozen
class Scale(BasePointTransform):
    """Center and rescale numeric inputs with fixed or rolling statistics."""

    kind = "scale"
    _numeric_only = True
    method: str
    window: Length | None

    def __attrs_post_init__(self) -> None:
        """Validate the scaling method and any trailing window."""
        if self.method not in {"standard", "minmax", "robust", "robust_mad", "mean_abs"}:
            raise ValueError(
                "scale method must be standard, minmax, robust, robust_mad or mean_abs."
            )
        if self.window is not None and (
            self.method != "mean_abs"
            or self.on is not None
            or (isinstance(self.window, int) and self.window < 1)
        ):
            raise ValueError("scale window requires mean_abs on the target and a positive length.")

    @property
    def needs_history(self) -> bool:
        """Whether inversion requires a rolling divisor for each historical row."""
        return self.window is not None

    def group_keys(self, p: Panel) -> tuple[str, ...]:
        """Use per-series windows or the requested groups for fixed scaling."""
        return p.keys if self.window is not None else self.by

    def fit(self, panel: Panel) -> pl.LazyFrame:
        """Estimate centers and divisors and mark missing or zero divisors."""
        cols = self.input_columns(panel)
        aggs = []
        params = []
        for col in cols:
            x = pl.col(col).cast(pl.Float64)
            if self.window is not None:
                x = x.tail(steps(self.window, panel.freq))
            if self.method == "standard":
                center, divisor = x.mean(), x.std(ddof=0)
            elif self.method == "minmax":
                center, divisor = x.min(), x.max() - x.min()
            elif self.method == "robust":
                center = x.median()
                divisor = x.quantile(0.75, "linear") - x.quantile(0.25, "linear")
            elif self.method == "robust_mad":
                center, divisor = x.median(), (x - x.median()).abs().median()
            else:
                center, divisor = pl.lit(0.0), x.abs().mean()
            prefix = state_prefix(col, cols)
            center_name, scale_name = prefix + "center", prefix + "scale"
            aggs.extend([center.alias(center_name), divisor.alias(scale_name)])
            # Compute expensive statistics (especially MAD and quantiles) once
            # per group. Only the small parameter frame needs the zero check.
            scale = pl.col(scale_name)
            zero = (scale == 0).fill_null(True)
            params.extend(
                [
                    pl.col(center_name),
                    pl.when(zero).then(1.0).otherwise(scale).alias(scale_name),
                    zero.alias(prefix + "zero_variance"),
                ]
            )
        fitted = self.aggregate(panel, aggs)
        return fitted.select(*self.group_keys(panel), *params) if cols else fitted

    def map_value(self, x: pl.Expr, p: Panel, prefix: str, *, reverse: bool) -> pl.Expr:
        """Apply or reverse the fitted affine transformation."""
        scale_value = pl.col(prefix + "scale")
        center = pl.col(prefix + "center")
        return x * scale_value + center if reverse else (x - center) / scale_value

    def apply(self, panel: Panel, state: pl.LazyFrame) -> Panel:
        """Scale the panel and retain raw target history for rolling windows."""
        if self.window is None:
            return super().apply(panel, state)
        n = steps(self.window, panel.freq)
        raw = f"_zk_mean_abs_{n}"
        if raw in panel.frame.collect_schema():
            raise pl.exceptions.DuplicateError(
                f"{self.name} needs {raw!r} for target history, but that column already exists."
            )
        # An as-of panel is already sorted by series and time. Replacing
        # the frame invalidates this guarantee, including for custom stages.
        ordered = panel._masked is not None
        scale_value = rolling_scale(panel, panel.target, n, 1, ordered=ordered)
        frame = panel.frame.with_columns(
            pl.col(panel.target).alias(raw),
            (pl.col(panel.target) / scale_value).alias(panel.target),
        )
        return panel.replace(frame=frame if ordered else frame.sort(*panel.keys, panel.time))

    def for_inverse(self, panel: Panel, pred: pl.DataFrame) -> Scale:
        """Use only the fitted per-series scale for strictly future predictions."""
        if self.window is None or not panel._has_fixed_cutoff:
            return self
        after = pl.col(panel.time) > pl.lit(panel.cutoff).cast(panel.dtype)
        if pred.select(after.fill_null(False).all()).item():
            # Rolling mean_abs stores a zero center and the final divisor per
            # series. No row-wise divisor or intermediate history is needed.
            return self.replace(window=None, by=panel.keys)
        return self

    def invert_frame(
        self, p: Panel, frame: pl.LazyFrame, state: pl.LazyFrame, values: list[str]
    ) -> pl.LazyFrame:
        """Restore forecasts using historical or cutoff-specific divisors."""
        if self.window is None:
            return super().invert_frame(p, frame, state, values)
        n = steps(self.window, p.freq)
        rolling = rolling_scale(p, p.target, n, 1, ordered=p._masked is not None)
        divisors = p.frame.select(*p.keys, p.time, rolling.alias("_zk_rolling"))
        frame = frame.join(divisors, on=[*p.keys, p.time], how="left", nulls_equal=True)
        frame = frame.join(
            p.cutoffs().rename({"cutoff": "_zk_cut"}), on=p.keys, how="left", nulls_equal=True
        )
        factor = (
            pl.when(pl.col(p.time) > pl.col("_zk_cut"))
            .then(pl.col("_zk_scale"))
            .otherwise(pl.col("_zk_rolling"))
        )
        return frame.with_columns(pl.col(c) * factor for c in values)


def scale(
    method: str = "standard",
    *,
    by: str | Sequence[str] | None = None,
    on: Names | None = None,
    window: Length | None = None,
    name: str = "scale",
) -> Scale:
    """Normalize numeric columns over the training history.

    Parameters
    ----------
    method
        standard, minmax, robust, robust_mad or mean_abs.
    by
        Columns sharing fitted parameters. The default uses all series together.
    on
        Column names or selector. The default is the target.
    window
        Optional trailing target window for the 'mean_abs' method.
    name
        Unique stage name.

    Returns
    -------
    Stage
        A linear rescaling with unit divisor for constant groups.
    """
    return Scale(name, method, window, by=by, on=on)
