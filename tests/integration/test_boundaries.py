"""Forecast boundaries that must also hold across partitions and saved panels."""

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import zukunft as zk


def test_where_skips_unread_series():
    class Local:
        capabilities = zk.Capabilities(local=True)

        def fit(self, y, X, **kwargs):
            return {"value": y[-1]}

        def predict(self, state, X, **kwargs):
            assert state["value"] < 100
            return pl.DataFrame({"pred": [state["value"]]})

    p = zk.Panel(
        pl.DataFrame({"id": [1, 1, 2, 2], "t": [1, 2, 1, 2], "y": [4.0, 8.0, 103.0, 108.0]}),
        keys="id",
        time="t",
        target="y",
        freq="1i",
    )
    f = zk.Forecaster({"a": Local()}).fit(p, 1)
    assert f.predict(where=pl.col("id") == 1)["pred"].to_list() == [8.0]


def test_fitted_save_includes_input_snapshot(tmp_path):
    p = zk.datasets.synthetic(n_series=2, length=60, h=4).train
    source = tmp_path / "source.parquet"
    p.frame.sink_parquet(source)
    model = zk.Forecaster({"last": zk.models.Naive()}).fit(
        p.replace(frame=pl.scan_parquet(source)), 4
    )
    expected = model.predict()
    model.save(tmp_path / "fit")
    source.unlink()
    assert_frame_equal(zk.load(tmp_path / "fit").predict(), expected)


def test_batches_hold_whole_series(monkeypatch):
    class Global:
        capabilities = zk.Capabilities()

        def fit(self, batches, **kwargs):
            return [(len(b.frame), b.frame["id"].n_unique()) for b in batches]

        def predict(self, state, batch, **kwargs):
            assert sum(n for _, n in state) == 5
            assert all(n <= 2 and length == 26 * n for length, n in state)
            return (
                batch.frame.group_by("id").tail(4).select("id", "time", pl.lit(2.0).alias("pred"))
            )

    monkeypatch.setenv("ZUKUNFT_BATCH_SIZE", "2")
    p = zk.datasets.synthetic(n_series=5, length=30, h=4).train
    assert len(zk.Forecaster({"g": Global()}).forecast(p, 4)) == 20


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


def test_sink_bounds_prediction_batches_and_keeps_each_scan(tmp_path, monkeypatch):
    sizes = []

    class Global:
        capabilities = zk.Capabilities()

        def fit(self, batches, **kwargs):
            return sum(len(b.frame) for b in batches)

        def predict(self, state, batch, **kwargs):
            sizes.append(batch.frame["id"].n_unique())
            return (
                batch.frame.group_by("id").tail(2).select("id", "time", pl.lit(2.0).alias("pred"))
            )

    monkeypatch.setenv("ZUKUNFT_BATCH_SIZE", "2")
    p = zk.datasets.synthetic(n_series=5, length=30, h=2).train
    f = zk.Forecaster({"g": Global()}).fit(p, 2)
    scan = f.predict(sink=tmp_path)
    assert sizes == [2, 2, 1]
    subset = f.predict(sink=tmp_path, where=pl.col("id") == scan.first().collect()["id"][0])
    assert subset.collect().height == 2
    assert_frame_equal(scan.collect(), f.predict())
    assert len(list(tmp_path.glob("*.parquet"))) == 4


def test_sink_writes_folds_incrementally(tmp_path, monkeypatch):
    monkeypatch.setenv("ZUKUNFT_BATCH_SIZE", "2")
    p = zk.datasets.synthetic(n_series=5, length=30, h=2).panel
    fc = zk.Forecaster({"a": zk.models.Naive()})
    cv = zk.splits.expanding(2, 3)
    counts = []
    scan = zk.backtest(
        fc,
        p,
        cv,
        sink=tmp_path,
        log=lambda fold: counts.append(len(list(tmp_path.glob("*.parquet")))),
    )
    assert counts == [0, 3, 6]
    assert_frame_equal(scan.collect(), zk.backtest(fc, p, cv))
    fit = fc.fit(p, 2)
    assert_frame_equal(fit.sample(3, sink=tmp_path).collect(), fit.sample(3))


def test_empty_selection_preserves_schema():
    p = zk.datasets.synthetic(n_series=5, length=30, h=2).train
    fc = zk.Forecaster({"a": zk.models.Naive()})
    fit = fc.fit(p, 2, zk.interval(0.8))
    assert_frame_equal(fit.predict(where=pl.lit(False)), fit.predict().head(0))
    assert_frame_equal(fc.forecast(p, 2, where=pl.lit(False)), fit.predict(quantiles=[]).head(0))


def test_where_preserves_pooled_training_population():
    class Global:
        capabilities = zk.Capabilities()

        def fit(self, batches, **kwargs):
            return sum(len(batch.frame) for batch in batches)

        def predict(self, state, batch, **kwargs):
            return (
                batch.frame.group_by("id").tail(2).select("id", "time", pl.lit(state).alias("pred"))
            )

    p = zk.datasets.synthetic(3, length=30, h=2).train
    fc = zk.Forecaster({"global": Global()})
    full = fc.forecast(p, 2)
    where = pl.col("id") == full["id"][0]
    assert_frame_equal(fc.forecast(p, 2, where=where), full.filter(where))


def test_kernel_respects_selection():
    p = zk.datasets.synthetic(3, length=30, h=2).train
    model = zk.models.kernel(
        fit=lambda y, x: y.last(),
        predict=lambda state, h, x: pl.concat_list([state] * h),
        capabilities=zk.Capabilities(local=True),
    )
    scaled = model.replace(transforms=[zk.transforms.scale()])
    assert model.transforms == ()
    assert scaled.transforms == (zk.transforms.scale(),)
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


@pytest.mark.parametrize("dependence", ["joint", "independent"])
@pytest.mark.parametrize("calibrate", [False, True])
def test_sample_batches_preserve_realizations(monkeypatch, tmp_path, dependence, calibrate):
    from zukunft.forecaster import paths

    p = zk.datasets.synthetic(n_series=5, length=40, h=2).train
    method = zk.uncertainty.conformal(cv=4) if calibrate else zk.uncertainty.native()
    f = zk.Forecaster(
        {"a": zk.models.Naive(), "b": zk.models.HistoricAverage()}, uncertainty=method
    ).fit(p, 2)
    expected = f.sample(4, dependence=dependence, seed=12)
    monkeypatch.setenv("ZUKUNFT_BATCH_SIZE", "2")
    original = paths.sample
    sizes = []

    def limited(*args):
        for batch in original(*args):
            sizes.append(batch["id"].n_unique())
            yield batch

    monkeypatch.setattr(paths, "sample", limited)
    actual = f.sample(4, dependence=dependence, seed=12, sink=tmp_path)
    assert sizes == [2, 2, 1]
    assert_frame_equal(actual.collect(), expected)
