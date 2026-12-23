"""Seasonal differences of fixed or estimated order and their pathwise inverses."""

from __future__ import annotations

import polars as pl
from attrs import frozen

from zukunft.features import ordered_lag
from zukunft.frames.plugins import numerical
from zukunft.panel import Length, Panel, step_distance, steps

from .base import Stage


@frozen
class Difference(Stage):
    """Subtract observations separated by a fixed lag."""

    kind = "diff"
    differenced = True
    _per_series = True
    season: Length
    max_diffs: int = 1

    def __attrs_post_init__(self) -> None:
        """Check that an integer lag is positive."""
        if isinstance(self.season, int) and self.season < 1:
            raise ValueError("diff needs a positive lag.")

    def difference_order(self, y: pl.Expr, period: int) -> pl.Expr:
        """Apply one difference to every series."""
        return pl.lit(1)

    def fit(self, panel: Panel) -> pl.LazyFrame:
        """Record each series' period, difference order and final observations."""
        y = pl.col(panel.target).cast(pl.Float64)
        if self.season == "auto":
            lag = numerical(y, "season_length")
            order = self.difference_order(y, 1)
            last = y
        else:
            period = steps(self.season, panel.freq)
            lag = pl.lit(period)
            order = self.difference_order(y, period)
            last = y.tail(self.max_diffs * period)
        return self.aggregate(
            panel,
            [
                lag.cast(pl.Int64).alias("period"),
                order.cast(pl.Int64).alias("order"),
                last.alias("last"),
            ],
        )

    def _prior(self, p: Panel) -> pl.Expr:
        # Both the training and inverse plans put rows in key/time order.
        if self.season == "auto":
            return pl.col(p.target).shift(pl.col("_zk_period").first()).over(p.keys)
        return ordered_lag(p.keys, p.target, steps(self.season, p.freq))

    def apply_frame(self, p: Panel, frame: pl.LazyFrame, limit: int | None = None) -> pl.LazyFrame:
        """Difference each series up to its fitted order or the supplied limit."""
        target = pl.col(p.target).cast(pl.Float64)
        diff_value = target - self._prior(p).cast(pl.Float64)
        for i in range(self.max_diffs if limit is None else limit):
            frame = frame.with_columns(
                pl.when(pl.col("_zk_order") > i).then(diff_value).otherwise(target).alias(p.target)
            )
        return frame

    def _invert_future_frame(
        self, p: Panel, frame: pl.LazyFrame, state: pl.LazyFrame, values: list[str]
    ) -> pl.LazyFrame:
        return self.invert_frame(p, frame, state, values, future_only=True)

    def invert_frame(
        self,
        p: Panel,
        frame: pl.LazyFrame,
        state: pl.LazyFrame,
        values: list[str],
        *,
        future_only: bool = False,
    ) -> pl.LazyFrame:
        """Undo each difference, using real lags in-sample and phase sums after cutoff."""
        ids = [*p.keys, p.time]
        schema = frame.collect_schema()
        path = [*p.keys, *(c for c in ("sample", "scenario", "model", "fold") if c in schema)]
        # A first-order forecast only needs the final cycle. Sort its values
        # within each group instead of sorting the entire panel.
        tail_only = future_only and self.max_diffs == 1
        source = p.indexed(sort=not tail_only).filter(pl.col("__step") <= 0)
        if self.season == "auto" or self.max_diffs > 1:
            source = self.attach(source, state, p)
        if p._has_fixed_cutoff:
            cutoff = pl.lit(p.cutoff).cast(p.dtype)
        else:
            frame = frame.join(
                p.cutoffs().rename({"cutoff": "_zk_cut"}), on=p.keys, how="left", nulls_equal=True
            )
            cutoff = pl.col("_zk_cut")
        step = step_distance(cutoff, pl.col(p.time), p.freq, p.dtype)
        period = pl.col("_zk_period")
        frame = frame.with_columns(step.alias("_zk_step"), (step % period).alias("_zk_phase"))
        cycle = (
            period.first()
            if self.season == "auto"
            else pl.lit(steps(self.season, p.freq), pl.Int64)
        )
        future = pl.col("_zk_step") > 0
        anchor = pl.col("_zk_anchor")
        history = pl.col(p.target).sort_by(p.time) if tail_only else pl.col(p.target)
        for i in reversed(range(self.max_diffs)):
            base = self.apply_frame(p, source, i)
            if not future_only:
                lags = base.select(*ids, self._prior(p).alias("_zk_prev"))
                frame = frame.join(lags, on=ids, how="left", nulls_equal=True)
            # Keep one scalar per phase, counting back from the final row even
            # when a short series ends before its cutoff. The history may have
            # changed since fitting, so its current tail supplies the anchors.
            last = (
                base.group_by(p.keys)
                .agg(cycle.alias("_zk_period"), history.tail(cycle).alias("_zk_anchor"))
                .with_columns(
                    (pl.int_ranges(1 - anchor.list.len().cast(pl.Int64), 1) % period).alias(
                        "_zk_phase"
                    )
                )
                .drop("_zk_period")
                .explode("_zk_anchor", "_zk_phase")
            )
            frame = frame.join(last, on=[*p.keys, "_zk_phase"], how="left", nulls_equal=True)
            updates = []
            for value in values:
                x = pl.col(value)
                change = x if future_only else pl.when(future).then(x).otherwise(0.0)
                restored = anchor + change.cum_sum().over([*path, "_zk_phase"], order_by=p.time)
                if not future_only:
                    restored = pl.when(future).then(restored).otherwise(pl.col("_zk_prev") + x)
                updates.append(
                    pl.when(pl.col("_zk_order") > i).then(restored).otherwise(x).alias(value)
                )
            frame = frame.with_columns(updates).drop("_zk_prev", "_zk_anchor", strict=False)
        return frame


def diff(k: Length = 1, *, name: str = "diff") -> Difference:
    """Subtract the value k steps earlier and invert by accumulating forecasts.

    Parameters
    ----------
    k
        Positive lag in steps or an aligned duration.
    name
        Unique stage name.

    Returns
    -------
    Stage
        A path-dependent transform fitted per series.
    """
    return Difference(name, k)


@frozen
class AutoDifference(Difference):
    """Choose the differencing order separately for each series."""

    kind = "auto_diff"

    def __attrs_post_init__(self) -> None:
        """Validate the lag and the maximum number of differences."""
        if self.max_diffs < 1 or (isinstance(self.season, int) and self.season < 1):
            raise ValueError("auto_diff needs positive max_diffs and season.")

    def difference_order(self, y: pl.Expr, period: int) -> pl.Expr:
        """Estimate how many differences the stationarity test requires."""
        return numerical(y, "ndiffs", max_diffs=self.max_diffs, season=period)


def auto_diff(max_diffs: int = 2, season: Length = 1, *, name: str = "auto_diff") -> AutoDifference:
    """Determine differencing order per series using a stationarity test.

    Parameters
    ----------
    max_diffs
        Maximum number of successive differences.
    season
        Differencing lag. Use 'auto' to estimate the period.
    name
        Unique stage name.

    Returns
    -------
    Stage
        A path-dependent transformation.
    """
    return AutoDifference(name, season, max_diffs)
