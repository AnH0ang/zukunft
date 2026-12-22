"""Role resolution, grid and cutoff contracts."""

from datetime import date, datetime, timedelta

import polars as pl
import polars.selectors as cs
import pytest
from polars.testing import assert_frame_equal

from zukunft.panel import Panel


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


def test_cutoff_respects_observation_delay_and_known_lead():
    panel = example()

    frame = panel.as_of(1).frame.collect()

    assert panel.roles.known == ("price",)
    assert frame["y"].to_list() == [1, 2, None, 4, 5, None]
    assert frame["o"].to_list() == [12, None, None, 16, None, None]
    assert frame["price"].null_count() == 0


def test_earlier_cutoff_masks_previously_known_values():
    panel = example()

    early = panel.as_of(1).as_of(0).frame.collect()

    assert early["price"].null_count() == 2
    assert_frame_equal(early, panel.as_of(0).frame.collect())


def test_series_profile_stops_at_last_observation():
    panel = example().replace(cutoff="series")
    assert panel.validate()["lagging"].to_list() == [False, True]
    assert panel.profile()["length"].to_list() == [3, 2]


def test_latest_uses_one_cutoff_for_all_series():
    cutoffs = example().as_of("latest").cutoffs().collect()
    assert cutoffs["cutoff"].to_list() == [2, 2]


def test_replace_can_clear_a_static_role():
    panel = example().replace(static=None)
    assert panel.static == ()


def test_extension_preserves_static_values_and_per_series_origins():
    panel = example().replace(cutoff="series")

    extended = panel.extend(2)
    frame = extended.frame.collect()

    assert frame["t"].to_list() == [0, 1, 2, 3, 4, 0, 1, 2, 3]
    assert frame["price"].null_count() == 3
    assert frame["loc"].null_count() == 0
    assert extended.indexed().collect()["__step"].to_list() == [-2, -1, 0, 1, 2, -1, 0, 1, 2]
    assert_frame_equal(frame, extended.extend(1).frame.collect())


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
    issues = report.select("duplicates", "gaps", "off_grid", "varying_static")
    assert issues.row(0) == (1, 1, 1, True)


@pytest.mark.parametrize(
    "changes",
    [
        {"known": ["o"]},
        {"keys": []},
        {"freq": "1d"},
        {"freq": "irregular"},
        {"target": "zzz"},
        {"delay": {"price": 1}},
    ],
)
def test_rejects_invalid_panel_settings(changes):
    with pytest.raises(ValueError):
        example().replace(**changes)


def test_rejects_generated_lag_column_names():
    panel = example()
    frame = panel.frame.with_columns(other_lag5=pl.lit(1))
    with pytest.raises(ValueError, match="reserved"):
        panel.replace(frame=frame)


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


def test_panel_requires_a_polars_frame():
    with pytest.raises(TypeError, match="Polars"):
        example().replace(frame={"y": [1, 2]})


@pytest.mark.parametrize(
    "column,dtype,freq,error",
    [
        ("y", pl.String, "1i", "numeric"),
        ("t", pl.Float64, "1i", "integer"),
        ("t", pl.Date, "3h", "incompatible"),
    ],
)
def test_rejects_invalid_column_types(column, dtype, freq, error):
    p = example()
    frame = p.frame.cast({column: dtype})
    with pytest.raises(ValueError, match=error):
        p.replace(frame=frame, freq=freq)


def test_daily_datetime_index_counts_days():
    p = Panel(
        pl.DataFrame({"k": [1], "t": [datetime(2026, 1, 1, 9)], "y": [1.0]}),
        keys="k",
        time="t",
        target="y",
        freq="1d",
    )
    assert p.extend("1w").indexed().collect()["__step"].to_list() == list(range(8))


def test_repeated_cutoff_masks_replaced_values():
    panel = example().replace(weight="extra").as_of(1)
    changed = panel.replace(frame=panel.frame.with_columns(y=pl.lit(9)))

    frame = changed.as_of(1).frame.collect()

    assert frame["y"].to_list() == [9, 9, None, 9, 9, None]
    assert frame["extra"].null_count() == 2


def test_pickle_preserves_the_masked_panel():
    import pickle

    panel = example().as_of(1)
    restored = pickle.loads(pickle.dumps(panel))
    assert_frame_equal(restored.frame.collect(), panel.frame.collect())
