"""Role resolution, grid and cutoff contracts."""

from datetime import date, datetime, timedelta

import polars as pl
import polars.selectors as cs
import pytest
from polars.testing import assert_frame_equal

from zukunft.panel import Panel, steps


def example():
    return Panel(
        pl.DataFrame(
            {
                "store": ["x", "x", "x", "y", "y", "y"],
                "t": [1, 0, 2, 1, 2, 0],
                "y": [2, 1, 3, 5, None, 4],
                "loc": ["a"] * 3 + ["b"] * 3,
                "price": [1, 2, 3, 4, 5, 6],
                "o": [11, 12, 13, 14, 15, 16],
                "extra": [0] * 6,
            }
        ),
        keys="store",
        time="t",
        freq="1i",
        target="y",
        static="loc",
        known=cs.starts_with("pr"),
        observed=["o"],
        delay={"o": 1},
        lead={"price": 1},
    )


def test_roles_masks_and_composition():
    panel = example()
    assert panel.keys == ("store",)
    assert panel.known == ("price",)
    assert panel.roles.known == ("price",)
    masked = panel.as_of(1)
    assert masked.cutoff == 1
    assert masked.frame.collect()["y"].to_list() == [1, 2, None, 4, 5, None]
    assert masked.frame.collect()["o"].to_list() == [12, None, None, 16, None, None]
    assert masked.frame.collect()["price"].null_count() == 0
    early = masked.as_of(0)
    assert early.frame.collect()["price"].null_count() == 2
    assert_frame_equal(early.frame.collect(), panel.as_of(0).frame.collect())
    assert panel.frame.collect()["y"].null_count() == 1
    assert panel.as_of("latest")._cutoffs().collect()["cutoff"].to_list() == [2, 2]


def test_extension_and_profile():
    panel = example().replace(cutoff="series")
    assert panel.validate()["lagging"].to_list() == [False, True]
    assert panel.profile()["length"].to_list() == [3, 2]
    frame = panel.extend(2).frame.collect()
    assert frame["t"].to_list() == [0, 1, 2, 3, 4, 0, 1, 2, 3]
    assert frame["price"].null_count() == 3
    assert frame["loc"].null_count() == 0
    assert panel.extend(2)._indexed().collect()["__step"].to_list() == [
        -2,
        -1,
        0,
        1,
        2,
        -1,
        0,
        1,
        2,
    ]
    assert_frame_equal(frame, panel.extend(2).extend(1).frame.collect())


@pytest.mark.parametrize(
    "time,freq,last",
    [
        (date(2024, 1, 31), "1mo", date(2024, 3, 31)),
        (datetime(2024, 1, 31, 12), "30m", datetime(2024, 1, 31, 13)),
        (10, "3i", 16),
    ],
)
def test_time_types(time, freq, last):
    panel = Panel(
        pl.DataFrame({"k": ["a"], "t": [time], "y": [1]}), keys="k", time="t", freq=freq, target="y"
    )
    extended = panel.extend(2)
    assert extended.frame.collect()["t"][-1] == last
    assert extended._indexed().collect()["__step"].to_list() == [0, 1, 2]


def test_grid_report():
    when = date(2024, 1, 1)
    panel = Panel(
        pl.DataFrame(
            {
                "k": [1] * 4,
                "t": [when + timedelta(days=d) for d in [0, 3, 3, 4]],
                "y": [4, 3, 6, 9],
                "s": [1, 1, 2, 1],
            }
        ),
        keys="k",
        time="t",
        freq="2d",
        target="y",
        static=["s"],
    )
    report = panel.validate()
    assert report.select("duplicates", "gaps", "off_grid", "varying_static").row(0) == (
        1,
        1,
        1,
        True,
    )


def test_bind():
    panel = example()
    for changes in (
        {"known": ["o"]},
        {"keys": []},
        {"freq": "1d"},
        {"target": "zzz"},
        {"delay": {"price": 1}},
    ):
        with pytest.raises(ValueError):
            panel.replace(**changes)
    for name in ("model", "q0.1", "step", "other_lag5"):
        with pytest.raises(ValueError, match="reserved"):
            panel.replace(frame=panel.frame.with_columns(pl.lit(1).alias(name)))
    assert steps("4w", "1d") == 28
    assert steps("1y", "1mo") == 12
    with pytest.raises(ValueError):
        steps("3d", "1w")


def test_month_end_alignment_after_leap_day():
    days = [date(2024, 1, 31), date(2024, 2, 29), date(2024, 3, 31)]
    panel = Panel(
        pl.DataFrame({"k": [1] * 3, "t": days, "y": [1, 2, None], "x": [2, 3, 4]}),
        keys="k",
        time="t",
        target="y",
        freq="1mo",
        known="x",
        lead={"x": 1},
    )
    frame = panel.as_of(None).extend(2).frame.collect()
    assert frame["t"].to_list() == [*days, date(2024, 4, 30)]
    assert frame["x"].to_list() == [2, 3, 4, None]
    assert panel.lead == {"x": 1}


def test_invalid_schema():
    p = example()
    with pytest.raises(TypeError, match="Polars"):
        p.replace(frame={"y": [1, 2]})
    with pytest.raises(ValueError, match="frequency"):
        p.replace(freq="irregular")
    with pytest.raises(ValueError, match="numeric"):
        p.replace(frame=p.frame.with_columns(pl.col("y").cast(pl.String)))
    with pytest.raises(ValueError, match="integer"):
        p.replace(frame=p.frame.with_columns(pl.col("t").cast(pl.Float64)))
    with pytest.raises(ValueError, match="incompatible"):
        p.replace(frame=p.frame.with_columns(pl.col("t").cast(pl.Date)), freq="3h")
    assert p.replace(static=None).static == ()


def test_daily_datetime_index_counts_days():
    p = Panel(
        pl.DataFrame({"k": [1], "t": [datetime(2026, 1, 1, 9)], "y": [1.0]}),
        keys="k",
        time="t",
        target="y",
        freq="1d",
    )
    assert p.extend("1w")._indexed().collect()["__step"].to_list() == list(range(8))


def test_repeated_cutoff_reuses_only_an_unchanged_plan():
    import pickle

    p = example().replace(weight="extra").as_of(1)
    assert p.as_of(1) is p
    assert p.as_of(None) is p
    assert p.frame.collect()["extra"].null_count() == 2
    new = p.replace(frame=p.frame.with_columns(pl.lit(9).alias("y")))
    assert new.as_of(1).frame.collect()["y"].to_list() == [9, 9, None, 9, 9, None]
    loaded = pickle.loads(pickle.dumps(p))
    assert loaded._masked is None
    assert_frame_equal(loaded.frame.collect(), p.frame.collect())


@pytest.mark.parametrize(
    "timestamps", [[1, 2, 3, 4], [4, 1, 2, 3], [1, 3, 3, 4], [1, 3, 4], [1, 2, None, 4]]
)
def test_masked_grid_diagnostics_match_general_plan(timestamps):
    frame = pl.DataFrame(
        {"k": ["a"] * len(timestamps), "t": timestamps, "y": range(len(timestamps))}
    )
    p = Panel(frame, keys="k", time="t", target="y", freq="1i", cutoff=5)
    assert_frame_equal(p.validate(), p.as_of(5).validate())
