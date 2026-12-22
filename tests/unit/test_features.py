"""Safety boundaries, clamps and reductions."""

from datetime import date

import polars as pl
import pytest

from zukunft.features import across, fourier, history, holidays, lag, lags, window
from zukunft.panel import Panel


def example():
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


def test_order_and_clamp():
    panel = example()
    feats = [
        lags("y", 1, 3),
        lag("o", 1),
        lag("y", 1).rolling_mean(2).alias("ma"),
        (pl.col("ma") * 2).alias("double"),
        pl.int_range(pl.len()).alias("age"),
    ]
    frame = panel.featurize(feats, step=2).collect()
    assert frame["y_lag1"].to_list() == [None, None, 0, 1, 2, 3, None, None, 6, 7, 8, 9]
    assert frame["y_lag3"].to_list() == frame["o_lag1"].to_list()
    assert frame["double"].to_list()[:6] == [None, None, None, 1, 3, 5]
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

    frame = panel.featurize(features).collect()

    assert frame["mean"].to_list() == [None, 2, 2, 2, 2, 9, 9]
    assert frame["rolling"].to_list() == [None, None, None, 1.5, 2.5, None, None]
    assert frame["diff"].to_list() == [None, None, None, -0.5, 0.5, None, None]


def test_lazy_lags_cross_chunks_but_stop_at_key_changes():
    rows = pl.DataFrame(
        {"id": [None] * 4 + ["a", "a"], "t": [2, 1, 4, 3, 2, 1], "y": [2, 1, 4, 3, 6, 5]}
    )
    lazy = pl.concat([rows[:2].lazy(), rows[2:].lazy()], rechunk=False)
    panel = Panel(lazy, keys="id", time="t", freq="1i", target="y")

    result = panel.featurize([lags("y", 1, 3)]).select("y_lag1", "y_lag3").collect()

    assert result["y_lag1"].to_list() == [None, 1, 2, 3, None, 5]
    assert result["y_lag3"].to_list() == [None, None, None, 1, None, None]


@pytest.mark.parametrize(
    "expr",
    [
        pl.col("x").mean().over("k").alias("mean"),
        pl.col("y").alias("unlagged"),
        lag("x", 1),
        [lag("y", 1), lag("y", 1)],
        across(lag("y", 1).sum().alias("m"), by="y"),
        pl.all(),
    ],
)
def test_invalid_features(expr):
    with pytest.raises(ValueError):
        example().featurize([expr])


def test_scopes():
    p = example().as_of(3)
    frame = p.featurize(
        [
            across(lag("y", 1).mean().alias("m"), by="s"),
            window(lag("y", 1).sum().alias("w"), 2),
            window(lag("y", 1).sum().alias("total"), None),
            history(pl.col("x").mean().alias("avg")),
        ]
    ).collect()
    assert frame["m"].to_list() == [None, 3, 4, 5, 6, None] * 2
    assert frame["w"].to_list()[:6] == [0, 0, 1, 3, 5, 3]
    assert frame["total"].to_list()[:6] == [0, 0, 1, 3, 6, 6]
    assert frame["avg"].to_list() == [13.5] * 6 + [19.5] * 6


def test_window_variants_keep_all_expressions_and_validate_the_new_length():
    p = example()
    original = window([pl.col("x").sum().alias("total"), pl.col("x").mean().alias("avg")], 2)
    longer = original.replace(n=3)
    assert p.featurize([longer]).select("total", "avg").collect().row(2) == (39, 13.0)
    assert p.featurize([original]).select("total", "avg").collect().row(2) == (27, 13.5)
    with pytest.raises(ValueError, match="positive"):
        original.replace(n=0)


def test_holiday_distance():
    pytest.importorskip("holidays")
    p = Panel(
        pl.DataFrame({"k": [1, 1], "t": [date(2024, 1, 1), date(2024, 1, 2)], "y": [1, 2]}),
        keys="k",
        time="t",
        freq="1d",
        target="y",
    )
    frame = p.featurize(holidays("t", "DE", distance=True)).collect()
    assert frame["is_holiday"].to_list() == [True, False]
    assert frame["since_holiday"].to_list() == [0, 1]


def test_nonpositive_feature_lengths():
    with pytest.raises(ValueError):
        lag("y", 0)
    with pytest.raises(ValueError, match="positive"):
        example().featurize([lag("y", 1)], step=0)
    with pytest.raises(ValueError, match="positive"):
        fourier("time", -1, order=2)


def test_feature_names_must_be_expressions():
    with pytest.raises(TypeError, match="Polars expressions"):
        example().featurize(["y"])


def test_holidays_dependency_error(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "holidays", None)
    with pytest.raises(ImportError, match="zukunft"):
        holidays("t", "US")
