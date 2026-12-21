"""Benchmark protocol and metrics are independently testable on local data."""

import json
from dataclasses import asdict

import numpy as np
import polars as pl
import pytest

from benchmarks.report import read_results
from benchmarks.runners.common import Data, accuracy, naive2
from benchmarks.runners.zukunft import prepare
from benchmarks.suites import Cell, cells


def example() -> Data:
    t = np.arange(-15, 3)
    return Data(
        pl.DataFrame(
            {"unique_id": np.ones_like(t), "ds": t, "y": t.astype(float) + 16, "calendar": t % 2}
        ),
        2,
        1,
    )


def test_seasonal_naive_scores():
    data = example()
    cell = Cell("statistical", "SeasonalNaive", "zukunft", "m4.yearly")
    pred = prepare(cell, data)()
    metrics = accuracy(data, pred, cell)
    assert metrics["mase"] == 1.5
    assert metrics["owa"] == 1
    assert metrics["smape"] == pytest.approx(100 * (1 / 33 + 2 / 34))
    with pytest.raises(ValueError, match="unique"):
        accuracy(data, pl.concat([pred, pred]), cell)


def test_backtest_scores():
    data = example()
    cell = Cell("backtest", "SeasonalNaive", "zukunft", "synthetic")
    result = prepare(cell, data)()
    assert len(result) == 10
    assert accuracy(data, result, cell)["mase"] == 1.5


def test_seasonal_naive2():
    y = np.tile([3.0, 6.0, 9.0, 12.0], 50)
    np.testing.assert_allclose(naive2(y, 4, 8), y[:8])


@pytest.mark.parametrize("model", ["SeasonalNaive", "lags"])
def test_native_report_and_archived_smoke_budget(tmp_path, model):
    from benchmarks.verify import smoke_comparison, violations

    cell = cells("smoke", model=model)[0]
    scores = {} if cell.suite == "features" else {"mase": 1.5, "smape": 2.5}
    report = {
        "version": "5.3.1",
        "machine_info": {
            "system": "Darwin",
            "cpu": {"brand_raw": "Apple M2 Pro", "count": 10},
            "python_version": "3.13.12",
        },
        "commit_info": {"id": "candidate"},
        "benchmarks": [
            {
                "params": {"cell": asdict(cell)},
                "extra_info": {
                    "versions": {"numpy": "2.1"},
                    "series": 4,
                    "h": 18,
                    "season": 12,
                    **scores,
                },
                "stats": {"median": 2.4, "total": 53.0, "rounds": 21},
            }
        ],
    }
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report))
    data = read_results(path)
    assert violations(data, [cell]) == []
    assert "sample" in str(violations(data.with_columns(sample=pl.lit(2)), [cell]))
    row = data.row(0, named=True)
    assert row["total"] == 2.4
    assert row["revision"] == "candidate"
    assert row["machine"] == "Darwin-Apple-M2-Pro"
    assert row["mase"] == scores.get("mase")
    assert json.loads(row["versions"]) == {"numpy": "2.1"}

    prior = dict(**asdict(cell), machine=row["machine"], series=4, h=18, season=12, total=2.0)
    path.write_text(json.dumps([prior]))
    baseline = read_results(path)
    assert smoke_comparison(data, baseline)["within_budget"].item()
    slower = data.with_columns(total=pl.lit(2.5))
    other = data.with_columns(threads=pl.lit(2, dtype=pl.Int64))
    assert not smoke_comparison(slower, baseline)["within_budget"].item()
    assert smoke_comparison(other, baseline)["previous"].item() is None


def test_plan():
    assert {c.suite for c in cells("smoke")} == {
        "statistical",
        "features",
        "tabular",
        "backtest",
        "neural",
    }
    assert all(c.folds == 5 for c in cells("backtest"))
    assert [
        c.library for c in cells("statistical", model="SeasonalNaive", dataset="synthetic")
    ] == ["zukunft", "statsforecast"]
    assert {c.library for c in cells("tabular")} == {"zukunft", "mlforecast"}


def test_release_cohorts_are_fixed_for_both_engines():
    for suite, dataset, model, size in [
        ("statistical", "m4.monthly", "SeasonalNaive", None),
        ("statistical", "m4.monthly", "AutoARIMA", 8),
        ("backtest", "vn1", "AutoARIMA", 2),
        ("features", "m4.daily", "efficient", 32),
        ("neural", "m4.hourly", "TFT", 128),
    ]:
        pair = cells(suite, dataset=dataset, model=model)
        assert [c.sample for c in pair] == [size, size]
        pair = cells(suite, dataset=dataset, model=model, sample=5)
        assert [c.sample for c in pair] == [5, 5]


def test_release_comparison_keeps_largest_shared_sample():
    from benchmarks.verify import paired

    rows = []
    for lib, size, seconds in [
        ("zukunft", 48000, 25.0),
        ("zukunft", 32, 1.0),
        ("statsforecast", 32, 1.2),
        ("zukunft", 8, 0.1),
        ("statsforecast", 8, 0.3),
    ]:
        rows.append(
            dict(
                machine="host",
                suite="statistical",
                model="AutoARIMA",
                library=lib,
                dataset="m4.monthly",
                series=size,
                total=seconds,
                threads=1,
                smoke=False,
                h=18,
                season=12,
                mase=2.0,
            )
        )
    pairs = paired(pl.DataFrame(rows)).sort("library")
    assert pairs["series"].to_list() == [32]
    assert pairs["total"].to_list() == [1.0]
    assert pairs["reference_total"].to_list() == [1.2]
    assert paired(pl.DataFrame(rows[:1] + rows[2:3])).is_empty()


def test_release_validation_requires_every_cell_and_matching_reference():
    from benchmarks.verify import violations

    plan = cells("statistical", dataset="m4.monthly", model="AutoTheta")
    base = dict(
        machine="host",
        threads=1,
        suite="statistical",
        model="AutoTheta",
        library="zukunft",
        dataset="m4.monthly",
        h=18,
        season=12,
        smoke=False,
        series=32,
        repeats=3,
        sample=32,
        total=1.0,
        cold_fit=1.0,
        cold_predict=0.1,
        fit=0.9,
        predict=0.1,
        peak_mb=32.0,
        versions="{}",
        mase=2.0,
        smape=1.0,
        owa=1.0,
        python="3.13",
        timed_out=True,
    )
    ref = dict(base, library="statsforecast")
    assert violations(pl.DataFrame([base, ref]), plan) == []
    assert "missing" in str(violations(pl.DataFrame([base]), plan))
    assert "matched" in str(violations(pl.DataFrame([base, dict(ref, series=8, sample=8)]), plan))
    assert "slower" in str(violations(pl.DataFrame([base, dict(ref, total=0.999)]), plan))
    assert "repeats" in str(violations(pl.DataFrame([base, dict(ref, repeats=1)]), plan))


def test_release_neural_relative_accuracy():
    from benchmarks.verify import violations

    plan = cells("neural", dataset="m4.hourly", model="TFT")
    rows = [
        dict(
            **asdict(c),
            machine="host",
            python="3.13",
            repeats=3,
            series=128,
            h=48,
            season=24,
            total=1.0,
            cold_fit=1.0,
            cold_predict=0.1,
            fit=0.9,
            predict=0.1,
            peak_mb=500.0,
            versions="{}",
            mase=score,
            smape=1.0,
            owa=1.0,
            timed_out=False,
        )
        for c, score in zip(plan, (2.1, 2.0), strict=True)
    ]
    assert violations(pl.DataFrame(rows), plan) == []
    rows[0]["mase"] = 2.101
    assert "MASE" in str(violations(pl.DataFrame(rows), plan))


def test_smoke_nhits_preserves_baseline_configuration(monkeypatch):
    from benchmarks.runners import zukunft

    # These are the training settings of the stored four-series M3 baseline.
    def capture(specs):
        model = specs["predicted"]
        assert model.hidden_size == 64
        assert model.n_layers == 2
        assert model.pool_sizes == (4, 2, 1)
        assert model.scaler == "standard"
        assert model.max_updates == 2
        assert model.batch_size == 32

    monkeypatch.setattr(zukunft.zk, "Forecaster", capture)
    prepare(cells("smoke", model="NHITS")[0], example())


def test_nonseasonal_mstl_on_short_histories():
    pytest.importorskip("statsforecast")
    pytest.importorskip("supersmoother")
    from benchmarks.runners import statsforecast

    data = example()
    cell = Cell("statistical", "MSTL", "statsforecast", "synthetic")
    reference = statsforecast.prepare(cell, data)()
    predicted = prepare(cell, data)()
    np.testing.assert_allclose(predicted["pred"], reference["pred"], rtol=1e-3)
