"""Partitioned predictions and Parquet sinks."""

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import zukunft as zk


@pytest.fixture
def batched(monkeypatch, synthetic):
    monkeypatch.setenv("ZUKUNFT_BATCH_SIZE", "2")
    return synthetic


def test_later_writes_preserve_earlier_predictions(naive, batched, tmp_path):
    fitted = naive.fit(batched.train, 2)
    expected = fitted.predict()

    full = fitted.predict(sink=tmp_path)
    subset = fitted.predict(sink=tmp_path, where=pl.col("id") == 0)

    assert len(list(tmp_path.glob("*.parquet"))) == 4
    assert_frame_equal(full.collect(), expected)
    assert_frame_equal(subset.collect(), expected.filter(id=0))


def test_parquet_backtest_matches_in_memory_folds(naive, batched, tmp_path):
    cv = zk.splits.expanding(h=2, folds=3)

    result = zk.backtest(naive, batched.panel, cv, sink=tmp_path)

    assert_frame_equal(result.collect(), zk.backtest(naive, batched.panel, cv))


def test_interrupted_backtest_removes_partial_output(naive, synthetic, tmp_path):
    def interrupt(fold):
        if fold["fold"][0]:
            raise RuntimeError("interrupt")

    cv = zk.splits.expanding(h=2, folds=2)
    with pytest.raises(RuntimeError, match="interrupt"):
        zk.backtest(naive, synthetic.panel, cv, sink=tmp_path, log=interrupt)

    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("write", [True, False], ids=["parquet", "memory"])
def test_empty_cutoffs_leave_no_files(naive, synthetic, tmp_path, write):
    cuts = pl.DataFrame(schema={"fold": pl.UInt32, "cutoff": pl.Date})

    with pytest.raises(ValueError, match="one fold"):
        zk.backtest(naive, synthetic.panel, cuts, h=2, sink=tmp_path if write else None)

    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "method, dependence",
    [(zk.uncertainty.native(), "joint"), (zk.uncertainty.conformal(cv=4), "independent")],
    ids=["native-joint", "conformal-independent"],
)
def test_partitioning_preserves_sample_paths(monkeypatch, tmp_path, method, dependence):
    train = zk.datasets.synthetic(5, length=40, h=2).train
    models = {
        "last": zk.models.Naive(),
        "zero": zk.models.Constant(0),
        "blend": zk.models.Ensemble("last", "zero"),
    }
    fit = zk.Forecaster(models, uncertainty=method).fit(train, 2)
    expected = fit.sample(4, dependence=dependence, seed=12)
    monkeypatch.setenv("ZUKUNFT_BATCH_SIZE", "2")

    actual = fit.sample(4, dependence=dependence, seed=12, sink=tmp_path)

    assert_frame_equal(actual.collect(), expected)


class CountRows:
    capabilities = zk.Capabilities()

    def fit(self, batches, **kwargs):
        return sum(len(batch.frame) for batch in batches)

    def predict(self, state, batch, *, h, **kwargs):
        rows = batch.frame.group_by("id").tail(h)
        return rows.select("id", "time", pl.lit(state).alias("pred"))


def test_output_filter_keeps_all_series_in_pooled_training(batched):
    forecaster = zk.Forecaster({"count": CountRows()})

    result = forecaster.forecast(batched.train, 2, where=pl.col("id") == 0)

    assert result["pred"].to_list() == [5 * 28, 5 * 28]


def test_batch_size_must_be_positive(monkeypatch, naive, trend_panel):
    monkeypatch.setenv("ZUKUNFT_BATCH_SIZE", "0")

    with pytest.raises(ValueError, match="ZUKUNFT_BATCH_SIZE"):
        naive.fit(trend_panel, 2)


@pytest.fixture
def batch(trend_panel):
    rows = trend_panel.frame.filter(pl.col("id") < 2, pl.col("t") < 4)
    return zk.Batch(rows.reverse().collect(), trend_panel.roles)


def test_windows_sort_history_without_crossing_series(batch):
    past, future = batch.windows(context=2, h=1)

    np.testing.assert_array_equal(past, [[1, 2], [2, 3], [2, 4], [4, 6]])
    np.testing.assert_array_equal(future, [[3], [4], [6], [8]])


@pytest.mark.parametrize(
    "h, expected_history, expected_future",
    [
        (1, [[1, 2], [2, 3], [10, 20]], [[3], [4], [30]]),
        (2, [[1, 2]], [[3, 4]]),
    ],
    ids=["overlapping-windows", "skip-short-series"],
)
def test_windows_on_uneven_series(h, expected_history, expected_future):
    rows = pl.DataFrame(
        {"id": [1, 2, 1, 2, 1, 2, 1], "t": [1, 1, 0, 0, 3, 2, 2], "y": [2, 20, 1, 10, 4, 30, 3]}
    )
    panel = zk.Panel(rows, keys="id", time="t", target="y", freq="1i")
    batch = zk.Batch(rows, panel.roles)

    history, future = batch.windows(context=2, h=h)

    np.testing.assert_array_equal(history, expected_history)
    np.testing.assert_array_equal(future, expected_future)


def test_short_series_produce_empty_windows(batch):
    past, future = batch.windows(context=3, h=2)

    assert past.shape == (0, 3)
    assert future.shape == (0, 2)


@pytest.mark.parametrize("context, h", [(0, 2), (2, 0)])
def test_windows_require_positive_lengths(batch, context, h):
    with pytest.raises(ValueError, match="positive context"):
        batch.windows(context, h)
