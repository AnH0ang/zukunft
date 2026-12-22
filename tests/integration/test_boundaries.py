"""Forecast boundaries that must also hold across partitions and saved panels."""

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import zukunft as zk


@pytest.fixture(scope="module")
def batch_dataset():
    # Two full batches of two series and a final batch of one.
    return zk.datasets.synthetic(n_series=5, length=30, h=2)


class CountRows:
    capabilities = zk.Capabilities()

    def fit(self, batches, **kwargs):
        return sum(len(batch.frame) for batch in batches)

    def predict(self, state, batch, *, h, **kwargs):
        rows = batch.frame.group_by("id").tail(h)
        return rows.select("id", "time", pl.lit(state).alias("pred"))


def test_masked_target_not_used():
    p = zk.Panel(
        pl.DataFrame({"id": [1] * 4, "t": [1, 2, 3, 4], "y": [3.0, 3.0, 100.0, 3.0]}),
        keys="id",
        time="t",
        target="y",
        freq="1i",
    )
    fc = zk.Forecaster(
        {"a": zk.models.HistoricAverage()}, preprocessing=[zk.preprocessing.mask(3, 3)]
    )
    assert fc.forecast(p, 1)["pred"].item() == pytest.approx(3.0)


def test_prediction_batches_preserve_previous_scans(
    batch_dataset, naive_forecaster, tmp_path, monkeypatch
):
    monkeypatch.setenv("ZUKUNFT_BATCH_SIZE", "2")
    fit = naive_forecaster.fit(batch_dataset.train, batch_dataset.h)
    expected = fit.predict()

    full = fit.predict(sink=tmp_path)
    subset = fit.predict(sink=tmp_path, where=pl.col("id") == 0)

    assert len(list(tmp_path.glob("*.parquet"))) == 4
    assert_frame_equal(full.collect(), expected)
    assert_frame_equal(subset.collect(), expected.filter(id=0))


def test_backtest_sink_matches_in_memory_folds(
    batch_dataset, naive_forecaster, tmp_path, monkeypatch
):
    monkeypatch.setenv("ZUKUNFT_BATCH_SIZE", "2")
    cv = zk.splits.expanding(batch_dataset.h, folds=3)

    scan = zk.backtest(naive_forecaster, batch_dataset.panel, cv, sink=tmp_path)

    assert_frame_equal(scan.collect(), zk.backtest(naive_forecaster, batch_dataset.panel, cv))


def test_empty_selection_preserves_schema(batch_dataset, naive_forecaster):
    train, h = batch_dataset.train, batch_dataset.h
    fit = naive_forecaster.fit(train, h, zk.interval(0.8))

    forecast = naive_forecaster.forecast(train, h, where=pl.lit(False))

    assert_frame_equal(fit.predict(where=pl.lit(False)), fit.predict().head(0))
    assert_frame_equal(forecast, fit.predict(quantiles=[]).head(0))


def test_where_preserves_pooled_training_population(three_series, monkeypatch):
    monkeypatch.setenv("ZUKUNFT_BATCH_SIZE", "2")
    fc = zk.Forecaster({"count": CountRows()})

    result = fc.forecast(three_series.train, three_series.h, where=pl.col("id") == 0)

    assert result["pred"].to_list() == [3 * 28, 3 * 28]


def test_kernel_respects_selection(three_series):
    model = zk.models.kernel(
        fit=lambda y, x: y.last(),
        predict=lambda state, h, x: pl.concat_list([state] * h),
        capabilities=zk.Capabilities(local=True),
    )
    scaled = model.replace(transforms=[zk.transforms.scale()])
    fit = zk.Forecaster({"kernel": scaled}).fit(three_series.train, three_series.h)
    full = fit.predict()
    where = pl.col("id") == full["id"][1]

    assert_frame_equal(fit.predict(where=where), full.filter(where))


def test_skipped_models_leave_typed_empty_result(three_series):
    train, h = three_series.train, three_series.h
    fc = zk.Forecaster(
        {
            "a": zk.models.Naive(),
            "b": zk.models.SeasonalNaive(season=7),
            "c": zk.models.Ensemble("a", "b"),
        }
    )
    fit = fc.replace(min_history=200).fit(train, h, zk.interval(0.8))

    assert_frame_equal(fit.predict(), fc.forecast(train, h, zk.interval(0.8)).head(0))
    assert set(fit.report()["status"]) == {"skipped"}
    assert fit.sample(3).is_empty()


def test_backtest_where_applies_to_insample(three_series, naive_forecaster):
    cv = zk.splits.holdout(three_series.h)
    full = zk.backtest(naive_forecaster, three_series.panel, cv, insample=True)
    where = pl.col("id") == full["id"][0]

    subset = zk.backtest(naive_forecaster, three_series.panel, cv, insample=True, where=where)

    assert_frame_equal(subset, full.filter(where))


def test_sink_cleans_failed_partial_runs(three_series, naive_forecaster, tmp_path):
    def fail(fold):
        if fold["fold"][0]:
            raise RuntimeError("interrupt")

    cv = zk.splits.expanding(three_series.h, folds=2)
    with pytest.raises(RuntimeError, match="interrupt"):
        zk.backtest(naive_forecaster, three_series.panel, cv, sink=tmp_path, log=fail)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("write", [True, False], ids=["parquet", "memory"])
def test_backtest_rejects_empty_cutoffs_without_writing_files(
    single_series, naive_forecaster, tmp_path, write
):
    cuts = pl.DataFrame(schema={"fold": pl.UInt32, "cutoff": pl.Date})
    sink = tmp_path if write else None

    with pytest.raises(ValueError, match="one fold"):
        zk.backtest(naive_forecaster, single_series.panel, cuts, h=single_series.h, sink=sink)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "method, dependence",
    [(zk.uncertainty.native(), "joint"), (zk.uncertainty.conformal(cv=4), "independent")],
    ids=["native-joint", "conformal-independent"],
)
def test_sample_batches_preserve_realizations(monkeypatch, tmp_path, method, dependence):
    p = zk.datasets.synthetic(5, length=40, h=2).train
    models = {
        "last": zk.models.Naive(),
        "zero": zk.models.Constant(0),
        "blend": zk.models.Ensemble("last", "zero"),
    }
    fit = zk.Forecaster(models, uncertainty=method).fit(p, 2)
    expected = fit.sample(4, dependence=dependence, seed=12)
    monkeypatch.setenv("ZUKUNFT_BATCH_SIZE", "2")

    actual = fit.sample(4, dependence=dependence, seed=12, sink=tmp_path)

    assert_frame_equal(actual.collect(), expected)
