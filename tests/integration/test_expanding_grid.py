"""Backtesting on series that start at different times."""

import polars as pl
import pytest

import zukunft as zk


def test_expanding_folds_use_only_the_history_available_at_each_cutoff(naive_forecaster):
    frame = pl.DataFrame(
        {"id": [1] * 6 + [2] * 4, "t": [0, 1, 2, 3, 4, 5, 2, 3, 4, 5], "y": range(10)}
    )
    panel = zk.Panel(frame, keys="id", time="t", target="y", freq="1i")

    result = zk.backtest(naive_forecaster, panel, zk.splits.expanding(h=1, folds=3))

    assert result.select("id", "cutoff", "pred").rows() == [
        (1, 2, 2),
        (1, 3, 3),
        (1, 4, 4),
        (2, 2, 6),
        (2, 3, 7),
        (2, 4, 8),
    ]


@pytest.mark.parametrize("times", [[0, 1, 1, 2, 3, 4], [0, 2, 3, 4]], ids=["duplicate", "gap"])
def test_expanding_folds_reject_irregular_series(naive_forecaster, times):
    frame = pl.DataFrame({"id": [1] * len(times), "t": times, "y": times})
    panel = zk.Panel(frame, keys="id", time="t", target="y", freq="1i")

    with pytest.raises(ValueError, match="regular grid"):
        zk.backtest(naive_forecaster, panel, zk.splits.expanding(h=1, folds=2))
