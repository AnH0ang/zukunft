import sys
from datetime import date

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from zukunft import Panel, recency
from zukunft.features import across, fourier, history, holidays, lag, lags, window


@pytest.fixture
def sales():
    data = pl.DataFrame(
        {
            "store": ["a"] * 6 + ["b"] * 6,
            "t": list(range(6)) * 2,
            "y": range(12),
            "price": range(12, 24),
            "traffic": range(100, 112),
            "region": ["north"] * 12,
            "secret": [100] * 12,
        }
    )
    return Panel(
        data.sample(fraction=1, shuffle=True, seed=12),
        keys="store",
        time="t",
        freq="1i",
        target="y",
        known="price",
        static="region",
        observed="traffic",
        delay={"traffic": 1},
    )


def test_lags_respect_horizon_and_reporting_delay(sales):
    features = [lags("y", 1, 3), lag("traffic", 1)]

    result = sales.featurize(features, step=2).collect()

    expected = pl.DataFrame(
        {
            "y_lag1": [None, None, 0, 1, 2, 3, None, None, 6, 7, 8, 9],
            "y_lag3": [None, None, None, 0, 1, 2, None, None, None, 6, 7, 8],
            "traffic_lag1": [None, None, None, 100, 101, 102, None, None, None, 106, 107, 108],
        }
    )
    assert {"y", "traffic", "secret"}.isdisjoint(result.columns)
    assert_frame_equal(result.select(expected.columns), expected)


def test_features_can_use_earlier_results_within_each_store(sales):
    features = [
        lag("y", 1).rolling_mean(2).alias("mean"),
        (pl.col("mean") * 2).alias("double"),
        pl.int_range(pl.len()).alias("age"),
    ]

    result = sales.featurize(features, step=2).collect()

    assert result["age"].to_list() == list(range(6)) * 2
    assert result["double"].to_list() == [None, None, None, 1, 3, 5, None, None, None, 13, 15, 17]


def test_rolling_and_scalar_features_align_for_uneven_series():
    rows = pl.DataFrame(
        {
            "store": [2, 1, 2, 1, 1, 1, 1],
            "item": ["a", "c", "a", "b", "c", "c", "c"],
            "t": [1, 3, 0, 0, 0, 1, 2],
            "y": [10, 4, 9, 0, 1, 2, 3],
        }
    )
    panel = Panel(rows, keys=["store", "item"], time="t", freq="1i", target="y")
    previous = lag("y", 1)
    features = [
        previous.mean().alias("mean"),
        previous.rolling_mean(2).alias("rolling"),
        (pl.col("rolling") - pl.col("mean")).alias("diff"),
    ]

    result = panel.as_of(2).featurize(features).collect()

    expected = pl.DataFrame(
        {
            "item": ["b", "c", "c", "c", "c", "a", "a"],
            "mean": [None, 2.0, 2.0, 2.0, 2.0, 9.0, 9.0],
            "rolling": [None, None, None, 1.5, 2.5, None, None],
            "diff": [None, None, None, -0.5, 0.5, None, None],
        }
    )
    assert_frame_equal(result.select(expected.columns), expected, check_exact=True)


@pytest.mark.parametrize("ordered", [False, True], ids=["shuffled", "sorted"])
def test_lazy_lags_cross_chunks_but_stop_at_key_changes(ordered):
    rows = pl.DataFrame(
        {"id": [None] * 4 + ["a", "a"], "t": [2, 1, 4, 3, 2, 1], "y": [2, 1, 4, 3, 6, 5]}
    )
    if ordered:
        rows = rows.sort("id", "t")
    chunks = pl.concat([rows[:2].lazy(), rows[2:].lazy()], rechunk=False)
    panel = Panel(chunks, keys="id", time="t", freq="1i", target="y")

    result = panel.featurize([lags("y", 1, 3)]).select("y_lag1", "y_lag3").collect()

    expected = pl.DataFrame(
        {"y_lag1": [None, 1, 2, 3, None, 5], "y_lag3": [None, None, None, 1, None, None]}
    )
    assert_frame_equal(result, expected)


def test_reductions_use_only_history_available_at_cutoff(sales):
    previous = lag("y", 1)
    features = [
        across(previous.mean().alias("regional"), by="region"),
        window(previous.sum().alias("rolling"), 2),
        window(previous.sum().alias("expanding"), None),
        history(pl.col("price").mean().alias("historical")),
    ]

    result = sales.as_of(3).featurize(features).collect()

    expected = pl.DataFrame(
        {
            "regional": [None, 3.0, 4.0, 5.0, 6.0, None] * 2,
            "rolling": [0, 0, 1, 3, 5, 3, 0, 6, 13, 15, 17, 9],
            "expanding": [0, 0, 1, 3, 6, 6, 0, 6, 13, 21, 30, 30],
            "historical": [13.5] * 6 + [19.5] * 6,
        }
    )
    assert_frame_equal(result.select(expected.columns), expected)


def test_replacing_window_length_keeps_both_reductions(sales):
    price = pl.col("price")
    original = window([price.sum().alias("total"), price.mean().alias("avg")], 2)
    longer = original.replace(n=3)

    def third_row(scope):
        return sales.featurize([scope]).select("total", "avg").collect().row(2)

    assert third_row(longer) == (39, 13.0)
    assert third_row(original) == (27, 13.5)


@pytest.mark.parametrize(
    "half_life, expected",
    [(1, [1 / 16, 1 / 4, 1]), (2, [1 / 4, 1 / 2, 1])],
    ids=["one-step", "two-steps"],
)
def test_recency_weights_are_relative_to_the_cutoff(sales, half_life, expected):
    history = sales.as_of(4).indexed().filter(pl.col("t").is_in([0, 2, 4]))

    weights = history.select(weight=recency(half_life)).collect()

    assert weights["weight"].to_list() == expected * 2


@pytest.mark.parametrize(
    "freq, time",
    [
        pytest.param("1i", pl.col("t"), id="integer"),
        pytest.param("1d", pl.date(2024, 1, 1) + pl.duration(days=pl.col("t")), id="date"),
        pytest.param("1h", pl.datetime(2024, 1, 1) + pl.duration(hours=pl.col("t")), id="datetime"),
    ],
)
def test_fourier_harmonics_start_at_zero_in_each_store(sales, freq, time):
    rows = sales.frame.filter((pl.col("store") == "a") | (pl.col("t") >= 2))
    staggered = sales.replace(frame=rows.with_columns(t=time), freq=freq)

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


def test_days_since_new_year():
    pytest.importorskip("holidays")
    days = [date(2024, 1, 1), date(2024, 1, 2)]
    frame = pl.DataFrame({"id": [1, 1], "day": days, "y": [1, 2]})
    panel = Panel(frame, keys="id", time="day", freq="1d", target="y")

    result = panel.featurize(holidays("day", "DE", distance=True)).collect()

    assert result.select("is_holiday", "since_holiday").rows() == [(True, 0), (False, 1)]


def test_holidays_explains_missing_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "holidays", None)
    with pytest.raises(ImportError, match="zukunft"):
        holidays("t", "US")


@pytest.mark.parametrize(
    "feature, error",
    [
        (pl.col("price").mean().over("store").alias("mean"), "over"),
        (pl.col("y").alias("unlagged"), "cannot read"),
        (lag("price", 1), "target or observed"),
        (lags("y", 1, 1), "duplicates"),
        (across(lag("y", 1).sum().alias("total"), by="y"), "across by"),
        (pl.all(), "single name"),
    ],
    ids=["explicit-window", "target", "known-lag", "duplicate-lag", "group-by-target", "wildcard"],
)
def test_invalid_feature(sales, feature, error):
    with pytest.raises(ValueError, match=error):
        sales.featurize([feature])


def test_feature_must_be_an_expression(sales):
    with pytest.raises(TypeError, match="Polars expressions"):
        sales.featurize(["y"])


def test_step_must_be_positive(sales):
    with pytest.raises(ValueError, match="positive"):
        sales.featurize([lag("y", 1)], step=0)


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda: lag("y", 0), id="lag"),
        pytest.param(lambda: window(pl.col("price").mean(), 2).replace(n=0), id="window"),
    ],
)
def test_feature_length_must_be_positive(build):
    with pytest.raises(ValueError, match="positive"):
        build()
