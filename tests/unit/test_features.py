"""Safety boundaries, clamps and reductions."""

import sys
from datetime import date

import polars as pl
import pytest
from polars.testing import assert_frame_equal, assert_series_equal

from zukunft import recency
from zukunft.features import across, fourier, history, holidays, lag, lags, window
from zukunft.panel import Panel


@pytest.fixture
def panel():
    return Panel(
        pl.DataFrame(
            {
                "k": ["a"] * 6 + ["b"] * 6,
                "t": list(range(6)) * 2,
                "y": range(12),
                "x": range(12, 24),
                "o": range(12),
                "s": ["A"] * 12,
                "secret": [100] * 12,
            }
        ).sample(fraction=1, shuffle=True, seed=12),
        keys="k",
        time="t",
        freq="1i",
        target="y",
        known="x",
        static="s",
        observed="o",
        delay={"o": 1},
    )


def test_lags_respect_horizon_and_observation_delay(panel):
    features = [
        lags("y", 1, 3),
        lag("o", 1),
        lag("y", 1).rolling_mean(2).alias("ma"),
        (pl.col("ma") * 2).alias("double"),
        pl.int_range(pl.len()).alias("age"),
    ]

    frame = panel.featurize(features, step=2).collect()

    assert frame["y_lag1"].to_list() == [None, None, 0, 1, 2, 3, None, None, 6, 7, 8, 9]
    assert_series_equal(frame["y_lag3"], frame["o_lag1"], check_names=False)
    assert frame["double"].head(6).to_list() == [None, None, None, 1, 3, 5]
    assert frame["age"].to_list() == list(range(6)) * 2
    assert not set(frame.columns) & {"y", "o", "secret"}


def test_uneven_series_order_preserves_scalar_and_rolling_alignment():
    rows = pl.DataFrame(
        {
            "store": [2, 1, 2, 1, 1, 1, 1],
            "item": ["a", "c", "a", "b", "c", "c", "c"],
            "t": [1, 3, 0, 0, 0, 1, 2],
            "y": [10, 4, 9, 0, 1, 2, 3],
        }
    )
    panel = Panel(rows, keys=["store", "item"], time="t", freq="1i", target="y").as_of(2)
    features = [
        lag("y", 1).mean().alias("mean"),
        lag("y", 1).rolling_mean(2).alias("rolling"),
        (pl.col("rolling") - pl.col("mean")).alias("diff"),
    ]

    result = panel.featurize(features).select("mean", "rolling", "diff").collect()

    expected = pl.DataFrame(
        {
            "mean": [None, 2.0, 2.0, 2.0, 2.0, 9.0, 9.0],
            "rolling": [None, None, None, 1.5, 2.5, None, None],
            "diff": [None, None, None, -0.5, 0.5, None, None],
        }
    )
    assert_frame_equal(result, expected, check_exact=True)


def test_lazy_lags_cross_chunks_but_stop_at_key_changes():
    rows = pl.DataFrame(
        {"id": [None] * 4 + ["a", "a"], "t": [2, 1, 4, 3, 2, 1], "y": [2, 1, 4, 3, 6, 5]}
    )
    lazy = pl.concat([rows[:2].lazy(), rows[2:].lazy()], rechunk=False)
    panel = Panel(lazy, keys="id", time="t", freq="1i", target="y")

    result = panel.featurize([lags("y", 1, 3)]).select("y_lag1", "y_lag3").collect()

    expected = pl.DataFrame(
        {"y_lag1": [None, 1, 2, 3, None, 5], "y_lag3": [None, None, None, 1, None, None]}
    )
    assert_frame_equal(result, expected)


@pytest.mark.parametrize(
    "expr, error",
    [
        pytest.param(pl.col("x").mean().over("k").alias("mean"), "Use across", id="over"),
        pytest.param(pl.col("y").alias("unlagged"), "cannot read", id="raw-target"),
        pytest.param(lag("x", 1), "target or observed", id="known-lag"),
        pytest.param([lag("y", 1), lag("y", 1)], "duplicates", id="duplicate-lag"),
        pytest.param(
            across(lag("y", 1).sum().alias("m"), by="y"), "across by=", id="group-by-target"
        ),
        pytest.param(pl.all(), "single name", id="wildcard"),
    ],
)
def test_invalid_features(panel, expr, error):
    with pytest.raises(ValueError, match=error):
        panel.featurize([expr])


def test_feature_scopes_respect_cutoff(panel):
    features = [
        across(lag("y", 1).mean().alias("m"), by="s"),
        window(lag("y", 1).sum().alias("w"), 2),
        window(lag("y", 1).sum().alias("total"), None),
        history(pl.col("x").mean().alias("avg")),
    ]

    frame = panel.as_of(3).featurize(features).collect()

    assert frame["m"].to_list() == [None, 3, 4, 5, 6, None] * 2
    assert frame["w"].head(6).to_list() == [0, 0, 1, 3, 5, 3]
    assert frame["total"].head(6).to_list() == [0, 0, 1, 3, 6, 6]
    assert frame["avg"].to_list() == [13.5] * 6 + [19.5] * 6


@pytest.fixture
def rolling_stats():
    return window([pl.col("x").sum().alias("total"), pl.col("x").mean().alias("avg")], 2)


def test_replacing_window_length_preserves_expressions(panel, rolling_stats):
    longer = rolling_stats.replace(n=3)

    assert panel.featurize([longer]).select("total", "avg").collect().row(2) == (39, 13.0)
    assert panel.featurize([rolling_stats]).select("total", "avg").collect().row(2) == (27, 13.5)


def test_replacing_window_length_rejects_zero(rolling_stats):
    with pytest.raises(ValueError, match="positive"):
        rolling_stats.replace(n=0)


def test_holiday_distance():
    pytest.importorskip("holidays")
    panel = Panel(
        pl.DataFrame({"k": [1, 1], "t": [date(2024, 1, 1), date(2024, 1, 2)], "y": [1, 2]}),
        keys="k",
        time="t",
        freq="1d",
        target="y",
    )
    frame = panel.featurize(holidays("t", "DE", distance=True)).collect()
    assert frame["is_holiday"].to_list() == [True, False]
    assert frame["since_holiday"].to_list() == [0, 1]


def test_lag_rejects_zero():
    with pytest.raises(ValueError, match="positive"):
        lag("y", 0)


def test_featurize_rejects_zero_step(panel):
    with pytest.raises(ValueError, match="positive"):
        panel.featurize([lag("y", 1)], step=0)


@pytest.mark.parametrize(
    "freq, time",
    [
        pytest.param("1i", pl.col("t"), id="integer"),
        pytest.param("1d", pl.date(2024, 1, 1) + pl.duration(days=pl.col("t")), id="date"),
        pytest.param("1h", pl.datetime(2024, 1, 1) + pl.duration(hours=pl.col("t")), id="datetime"),
    ],
)
def test_fourier_starts_at_phase_zero_for_each_series(panel, freq, time):
    rows = panel.frame.filter((pl.col("k") == "a") | (pl.col("t") >= 2))
    staggered = panel.replace(frame=rows.with_columns(t=time), freq=freq)

    result = staggered.featurize(fourier("t", season=4, order=2)).collect()

    cycle = pl.DataFrame(
        {
            "t_sin1": [0.0, 1, 0, -1],
            "t_cos1": [1.0, 0, -1, 0],
            "t_sin2": [0.0] * 4,
            "t_cos2": [1.0, -1, 1, -1],
        }
    )
    expected = pl.concat([cycle, cycle.head(2), cycle])
    assert_frame_equal(result.select(expected.columns), expected, abs_tol=1e-12, rel_tol=0)


@pytest.mark.parametrize("season, order", [(-1, 2), (float("inf"), 1), (4, 0), (4, 1.5)])
def test_fourier_rejects_invalid_harmonics(season, order):
    with pytest.raises(ValueError, match="positive"):
        fourier("time", season, order=order)


@pytest.mark.parametrize(
    "half_life, expected",
    [(1, [1 / 16, 1 / 4, 1]), (2, [1 / 4, 1 / 2, 1])],
    ids=["one-step", "two-steps"],
)
def test_recency_weights_are_relative_to_the_cutoff(panel, half_life, expected):
    rows = panel.as_of(4).indexed().filter(pl.col("t").is_in([0, 2, 4]))

    weights = rows.select(recency(half_life)).collect().to_series()

    assert weights.to_list() == expected * 2


def test_feature_names_must_be_expressions(panel):
    with pytest.raises(TypeError, match="Polars expressions"):
        panel.featurize(["y"])


def test_holidays_dependency_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "holidays", None)
    with pytest.raises(ImportError, match="zukunft"):
        holidays("t", "US")
