"""Benchmark protocol and metrics are independently testable on local data."""

import json
from dataclasses import asdict

import numpy as np
import polars as pl
import pytest

from benchmarks.report import read_results, regressions, store, summarize
from benchmarks.runners.common import Data, accuracy, naive2
from benchmarks.runners.zukunft import run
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
    pred = run(cell, data).result
    metrics = accuracy(data, pred, cell)
    assert metrics["mase"] == 1.5
    assert metrics["owa"] == 1
    assert metrics["smape"] == pytest.approx(100 * (1 / 33 + 2 / 34))
    with pytest.raises(ValueError, match="unique"):
        accuracy(data, pl.concat([pred, pred]), cell)


def test_backtest_scores():
    data = example()
    cell = Cell("backtest", "SeasonalNaive", "zukunft", "synthetic")
    result = run(cell, data).result
    assert len(result) == 10
    assert accuracy(data, result, cell)["mase"] == 1.5


def test_seasonal_naive2():
    y = np.tile([3.0, 6.0, 9.0, 12.0], 50)
    np.testing.assert_allclose(naive2(y, 4, 8), y[:8])


def test_replicates_and_regressions(tmp_path):
    cell = cells("smoke")[0]
    rows = [
        dict(fit=v, predict=0.0, total=v, versions='{"numpy":"2.1"}', h=5, series=4)
        for v in [2.0, 20.0, 1.0]
    ]
    row = {**asdict(cell), **summarize(rows), "machine": "test", "season": 3}
    assert row["total"] == 2
    path = tmp_path / "test.json"
    baseline = store([row], path)
    current = store([dict(row, total=2.4)], path)
    assert not len(regressions(current, baseline))
    slower = store([dict(row, total=2.5)], path)
    assert len(regressions(slower, baseline)) == 1
    records = json.loads(path.read_text(encoding="utf-8"))
    assert len(records) == 1
    assert records[0]["versions"] == {"numpy": "2.1"}
    assert records[0]["total"] == 2.5
    with pytest.raises(ValueError, match="JSON"):
        store([row], tmp_path / "obsolete.parquet")
    with pytest.raises(ValueError):
        store([dict(row, total=float("nan"))], path)
    assert json.loads(path.read_text(encoding="utf-8")) == records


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


def test_benchmark_timeouts_and_matched_samples(monkeypatch, tmp_path):
    import subprocess

    from benchmarks import release

    invocations = []

    def execute(cell, timeout):
        invocations.append((cell.library, cell.sample))
        if cell.library == "statsforecast" and (cell.sample is None or cell.sample > 8):
            raise subprocess.TimeoutExpired("test", timeout)
        return dict(
            series=cell.sample or 96,
            fit=0.1,
            predict=0.1,
            total=0.2,
            h=5,
            season=12,
            versions='{"numpy":"2.1"}',
        )

    monkeypatch.setattr(release, "execute", execute)
    plan = cells("statistical", dataset="m4.monthly", model="AutoTheta")
    path = tmp_path / "measures.json"
    release.measure(plan, path, timeout=2)
    timed = pl.read_json(path).sort("series", "library")
    assert timed["series"].to_list() == [8, 8, 96]
    assert timed["timed_out"].to_list() == [True, False, False]
    assert timed["repeats"].to_list() == [3, 3, 3]
    assert invocations.count(("statsforecast", 8)) == 3
    invocations.clear()
    release.measure(plan, path, timeout=2)
    assert not invocations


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
    zukunft.prepare(cells("smoke", model="NHITS")[0], example())


def test_nonseasonal_mstl_on_short_histories():
    pytest.importorskip("statsforecast")
    pytest.importorskip("supersmoother")
    from benchmarks.runners import statsforecast

    data = example()
    cell = Cell("statistical", "MSTL", "statsforecast", "synthetic")
    reference = statsforecast.run(cell, data).result
    predicted = run(cell, data).result
    np.testing.assert_allclose(predicted["pred"], reference["pred"], rtol=1e-3)


def test_release_resume_is_scoped_to_revision(monkeypatch, tmp_path):
    from benchmarks import release

    invocations = []

    def execute(cell, timeout):
        invocations.append(cell)
        return dict(
            series=2, fit=0.1, predict=0.1, total=0.2, h=5, season=12, versions='{"numpy":"2.1"}'
        )

    monkeypatch.setattr(release, "execute", execute)
    path = tmp_path / "measurements.json"
    plan = cells("statistical", dataset="synthetic", model="AutoTheta", library="zukunft")
    for revision in ["first", "first", "next"]:
        monkeypatch.setenv("GITHUB_SHA", revision)
        release.measure(plan, path, timeout=1)
    assert len(invocations) == 6
    assert pl.read_json(path)["revision"].to_list() == ["next"]


def test_terminal_sample_gets_a_recorded_extended_budget(monkeypatch, tmp_path):
    import subprocess

    from benchmarks import release

    seen = []

    def execute(cell, timeout):
        seen.append((cell.sample, timeout))
        if timeout == 2:
            raise subprocess.TimeoutExpired("worker", timeout)
        return dict(
            series=1, fit=0.1, predict=0.1, total=0.2, h=5, season=12, versions='{"numpy":"2.1"}'
        )

    monkeypatch.setattr(release, "execute", execute)
    path = tmp_path / "timings.json"
    plan = cells("statistical", dataset="m4.monthly", model="AutoARIMA", library="statsforecast")
    release.measure(plan, path, timeout=2, terminal_timeout=30)
    assert seen == [(n, 2) for n in (None, 32, 8, 2, 1)] + [(1, 30)] * 3
    row = pl.read_json(path).row(0, named=True)
    assert row["timed_out"] and row["timeout_seconds"] == 2
    assert row["sample_timeout_seconds"] == 30


def test_smoke_reruns_and_compares_only_selected_cells(monkeypatch, tmp_path):
    from benchmarks import __main__, release

    invocations = []
    host = {"machine": "test", "python": "3.13"}
    monkeypatch.setattr(release, "machine", lambda: host)

    def execute(cell, timeout):
        invocations.append(cell)
        return dict(
            series=4, h=18, season=12, versions="{}", fit=1.0, predict=0.0, total=1.0, peak_mb=1.0
        )

    monkeypatch.setattr(release, "execute", execute)
    path = tmp_path / "smoke.json"
    baseline = tmp_path / "base.json"
    args = ["smoke", "--model", "lags", "--repeats", "2", "--output", str(path)]
    __main__.main(args)
    (row,) = read_results(path).to_dicts()
    assert row["repeats"] == 2
    store([dict(row, model="other")], path)
    store([row], baseline)
    __main__.main([*args, "--baseline", str(baseline)])
    assert invocations == cells("smoke", model="lags") * 4
    assert len(json.loads(path.read_text())) == 2
    store([dict(row, total=0.5)], baseline)
    with pytest.raises(SystemExit, match="regression exceeding 20%"):
        __main__.main([*args, "--baseline", str(baseline)])


def test_release_filters_and_synthetic_override(capsys):
    from benchmarks import __main__, release

    release.main(
        ["--suite", "statistical", "--dataset", "m4.monthly", "--model", "AutoETS", "--list"]
    )
    expected = cells("statistical", dataset="m4.monthly", model="AutoETS")
    assert [json.loads(line) for line in capsys.readouterr().out.splitlines()] == [
        asdict(cell) for cell in expected
    ]
    __main__.main(
        [
            "features",
            "--model=lags",
            "--dataset=synthetic",
            "--sample=3",
            "--library=zukunft",
            "--list",
        ]
    )
    assert json.loads(capsys.readouterr().out) == asdict(
        Cell("features", "lags", "zukunft", "synthetic", sample=3)
    )


@pytest.mark.parametrize(
    ("cell", "fresh", "sizes"),
    [
        (cells("smoke")[0], False, [4]),
        (cells("neural")[0], False, [128]),
        (cells("statistical", sample=10)[0], True, [10]),
        (cells("statistical")[0], True, [None, 32]),
    ],
)
def test_timeout_respects_sample_policy(cell, fresh, sizes, monkeypatch, tmp_path):
    import subprocess

    from benchmarks import release

    seen = []

    def execute(candidate, timeout):
        seen.append(candidate.sample)
        raise subprocess.TimeoutExpired("worker", timeout)

    monkeypatch.setattr(release, "execute", execute)
    output = tmp_path / "timings.json"
    with pytest.raises(RuntimeError, match="incomplete"):
        release.measure([cell], output, timeout=1, fresh=fresh)
    assert seen == sizes
    assert not output.exists()
