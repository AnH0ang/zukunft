"""Forecast boundaries that must also hold across partitions and saved panels."""

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import zukunft as zk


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


def test_prediction_batches_preserve_previous_scans(tmp_path, monkeypatch):
    monkeypatch.setenv("ZUKUNFT_BATCH_SIZE", "2")
    p = zk.datasets.synthetic(5, length=30, h=2).train
    fit = zk.Forecaster({"last": zk.models.Naive()}).fit(p, 2)

    full = fit.predict(sink=tmp_path)
    subset = fit.predict(sink=tmp_path, where=pl.col("id") == 0)

    assert len(list(tmp_path.glob("*.parquet"))) == 4
    assert_frame_equal(full.collect(), fit.predict())
    assert_frame_equal(subset.collect(), fit.predict().filter(id=0))


def test_backtest_sink_matches_in_memory_folds(tmp_path, monkeypatch):
    monkeypatch.setenv("ZUKUNFT_BATCH_SIZE", "2")
    p = zk.datasets.synthetic(n_series=5, length=30, h=2).panel
    fc = zk.Forecaster({"a": zk.models.Naive()})
    cv = zk.splits.expanding(2, 3)

    scan = zk.backtest(fc, p, cv, sink=tmp_path)

    assert_frame_equal(scan.collect(), zk.backtest(fc, p, cv))


def test_empty_selection_preserves_schema():
    p = zk.datasets.synthetic(n_series=5, length=30, h=2).train
    fc = zk.Forecaster({"a": zk.models.Naive()})
    fit = fc.fit(p, 2, zk.interval(0.8))
    assert_frame_equal(fit.predict(where=pl.lit(False)), fit.predict().head(0))
    assert_frame_equal(fc.forecast(p, 2, where=pl.lit(False)), fit.predict(quantiles=[]).head(0))


def test_where_preserves_pooled_training_population(monkeypatch):
    monkeypatch.setenv("ZUKUNFT_BATCH_SIZE", "2")
    p = zk.datasets.synthetic(3, length=30, h=2).train
    fc = zk.Forecaster({"count": CountRows()})

    result = fc.forecast(p, 2, where=pl.col("id") == 0)

    assert result["pred"].to_list() == [3 * 28, 3 * 28]


def test_kernel_respects_selection():
    p = zk.datasets.synthetic(3, length=30, h=2).train
    model = zk.models.kernel(
        fit=lambda y, x: y.last(),
        predict=lambda state, h, x: pl.concat_list([state] * h),
        capabilities=zk.Capabilities(local=True),
    )
    scaled = model.replace(transforms=[zk.transforms.scale()])
    f = zk.Forecaster({"kernel": scaled}).fit(p, 2)
    full = f.predict()
    where = pl.col("id") == full["id"][1]
    assert_frame_equal(f.predict(where=where), full.filter(where))


def test_skipped_models_leave_typed_empty_result():
    p = zk.datasets.synthetic(3, length=30, h=2).train
    fc = zk.Forecaster(
        {
            "a": zk.models.Naive(),
            "b": zk.models.SeasonalNaive(season=7),
            "c": zk.models.Ensemble("a", "b"),
        }
    )
    f = fc.replace(min_history=200).fit(p, 2, zk.interval(0.8))
    assert_frame_equal(f.predict(), fc.forecast(p, 2, zk.interval(0.8)).head(0))
    assert set(f.report()["status"]) == {"skipped"}
    assert f.sample(3).is_empty()


def test_backtest_where_applies_to_insample():
    p = zk.datasets.synthetic(3, length=30, h=2).panel
    fc = zk.Forecaster({"a": zk.models.Naive()})
    cv = zk.splits.holdout(2)
    result = zk.backtest(fc, p, cv, insample=True)
    condition = pl.col("id") == result["id"][0]
    assert_frame_equal(
        zk.backtest(fc, p, cv, insample=True, where=condition), result.filter(condition)
    )


def test_sink_cleans_failed_partial_runs(tmp_path):
    p = zk.datasets.synthetic(3, length=30, h=2).panel
    fc = zk.Forecaster({"a": zk.models.Naive()})

    def fail(fold):
        if fold["fold"][0]:
            raise RuntimeError("interrupt")

    with pytest.raises(RuntimeError, match="interrupt"):
        zk.backtest(fc, p, zk.splits.expanding(2, 2), sink=tmp_path, log=fail)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("write", [True, False])
def test_backtest_rejects_empty_cutoffs_without_writing_files(tmp_path, write):
    p = zk.datasets.synthetic(1, 12, h=2).panel
    fc = zk.Forecaster({"last": zk.models.Naive()})
    cuts = pl.DataFrame(schema={"fold": pl.UInt32, "cutoff": pl.Date})

    with pytest.raises(ValueError, match="one fold"):
        zk.backtest(fc, p, cuts, h=2, sink=tmp_path if write else None)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "method,dependence",
    [(zk.uncertainty.native(), "joint"), (zk.uncertainty.conformal(cv=4), "independent")],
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
