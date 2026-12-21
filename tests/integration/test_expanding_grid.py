"""Validate shared expanding histories against independent forecasts."""

from datetime import date

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import zukunft as zk


def sample_panel(*, days: bool = False):
    frame = pl.DataFrame(
        [(k, t, float(t + 10 * k)) for k, start in enumerate([0, 3, 5]) for t in range(start, 12)],
        schema=["k", "t", "y"],
        orient="row",
    )
    if days:
        frame = frame.with_columns(t=pl.lit(date(2020, 1, 1)) + pl.duration(days="t"))
    return zk.Panel(frame, keys="k", time="t", target="y", freq="1d" if days else "1i")


@pytest.mark.parametrize("days", [False, True])
def test_expanding_unbalanced_short_prefixes_match_independent_forecasts(days):
    panel = sample_panel(days=days)
    cv = zk.splits.expanding(2, 3)
    cuts = cv.cutoffs(panel)
    starts = panel.expanding_starts(cuts["cutoff"].max())
    assert starts is not None
    fc = zk.Forecaster({"last": zk.models.Naive()})
    result = zk.backtest(fc, panel, cv)
    for i, t in cuts.iter_rows():
        individual = panel.as_of(t)
        checked = panel.fold(t, starts)
        assert_frame_equal(checked.validate(), individual.validate())
        if i == 0:
            assert checked.validate()["short"].sum() == 1
        expected = fc.forecast(individual, 2)
        actual = result.filter(pl.col("fold") == i).select(expected.columns)
        assert_frame_equal(actual, expected)
    earlier = panel.frame.select(pl.col("t").min()).collect().item()
    assert_frame_equal(panel.fold(earlier, starts).validate(), panel.as_of(earlier).validate())
    updated = checked.replace(frame=checked.frame.with_columns(y=pl.lit(None, dtype=pl.Float64)))
    assert updated.validate()["length"].sum() == 0


@pytest.mark.parametrize(
    "change", ["duplicate", "gap", "null", "late", "shuffled", "lazy", "static"]
)
def test_expanding_validation_falls_back_when_contiguity_is_unproven(change):
    panel = sample_panel()
    frame = panel.frame.collect()
    if change == "duplicate":
        frame = pl.concat([frame, frame.head(1)])
    elif change == "gap":
        frame = frame.filter(pl.col("t") != 4)
    elif change == "null":
        frame = frame.with_columns(y=pl.when(pl.col("t") != 5).then(pl.col("y")))
    elif change == "late":
        frame = frame.filter((pl.col("k") != 1) | (pl.col("t") != 9))
    elif change == "shuffled":
        frame = frame.reverse()
    elif change == "lazy":
        frame = frame.lazy()
    elif change == "static":
        frame = frame.with_columns(region=pl.lit("test"))
    panel = panel.replace(frame=frame, static="region" if change == "static" else ())
    assert panel.expanding_starts(9) is None
    if change in {"duplicate", "gap", "late"}:
        with pytest.raises(ValueError, match="regular grid"):
            zk.backtest(
                zk.Forecaster({"last": zk.models.Naive()}), panel, zk.splits.expanding(2, 3)
            )


@pytest.mark.parametrize("days", [False, True])
def test_recursive_window_on_expanding_prefixes_matches_full_history(days):
    import numpy as np

    class SumAvailable:
        def fit(self, X, y):
            return self

        def predict(self, X):
            assert X.dtype == np.float64 and X.flags.writeable
            return np.nansum(X, axis=1, keepdims=True)

    p = sample_panel(days=days)
    cv = zk.splits.expanding(2, 3)
    model = zk.models.Recursive(
        SumAvailable(),
        features=[zk.lag("y", 1), zk.lag("y", 2).rolling_sum(3).alias("trailing")],
        lookback=4,
        dtype=np.float64,
        dropna=False,
    )
    fast = zk.Forecaster({"sum": model})
    reference = zk.Forecaster({"sum": model.replace(lookback=None, by="k")})
    result = zk.backtest(fast, p, cv)
    for i, t in cv.cutoffs(p).iter_rows():
        expected = reference.forecast(p.as_of(t), 2)
        actual = result.filter(pl.col("fold") == i).select(expected.columns)
        assert_frame_equal(actual, expected)
