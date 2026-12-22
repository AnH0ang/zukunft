import pickle
from datetime import date, datetime, timedelta

import polars as pl
import polars.selectors as cs
import pytest
from polars.testing import assert_frame_equal

from zukunft import Panel


@pytest.fixture
def stores():
    """Unsorted daily sales. The second store has yet to report day two."""
    sales = pl.DataFrame(
        {
            "store": ["x"] * 3 + ["y"] * 3,
            "day": [1, 0, 2, 1, 2, 0],
            "sales": [2, 1, 3, 5, None, 4],
            "region": ["a"] * 3 + ["b"] * 3,
            "price": [1, 2, 3, 4, 5, 6],
            "traffic": [11, 12, 13, 14, 15, 16],
            "weight": [1] * 6,
        }
    )
    return Panel(
        sales,
        keys="store",
        time="day",
        freq="1i",
        target="sales",
        static="region",
        known=cs.starts_with("pr"),
        observed=["traffic"],
        delay={"traffic": 1},
        lead={"price": 1},
    )


def test_as_of_applies_each_columns_reporting_schedule(stores):
    result = stores.as_of(1).frame.select("sales", "traffic", "price").collect()

    expected = pl.DataFrame(
        {
            "sales": [1, 2, None, 4, 5, None],
            "traffic": [12, None, None, 16, None, None],
            "price": [2, 1, 3, 6, 4, 5],
        }
    )
    assert stores.roles.known == ("price",)
    assert_frame_equal(result, expected)


def test_moving_cutoff_back_hides_future_prices(stores):
    result = stores.as_of(1).as_of(0).frame.collect()

    assert result["price"].to_list() == [2, 1, None, 6, 4, None]
    assert_frame_equal(result, stores.as_of(0).frame.collect())


def test_reapplying_cutoff_hides_replaced_sales_and_weights(stores):
    panel = stores.replace(weight="weight").as_of(1)
    updated = panel.replace(frame=panel.frame.with_columns(sales=pl.lit(9), weight=pl.lit(2)))

    result = updated.as_of(1).frame.collect()

    assert result["sales"].to_list() == [9, 9, None] * 2
    assert result["weight"].to_list() == [2, 2, None] * 2


@pytest.mark.parametrize(
    "cutoff, expected", [("latest", [2, 2]), ("series", [2, 1])], ids=["latest", "series"]
)
def test_cutoffs_by_store(stores, cutoff, expected):
    result = stores.as_of(cutoff).cutoffs().collect()
    assert_frame_equal(result, pl.DataFrame({"store": ["x", "y"], "cutoff": expected}))


def test_profile_counts_only_reported_days(stores):
    panel = stores.replace(cutoff="series")

    assert panel.validate()["lagging"].to_list() == [False, True]
    assert panel.profile()["length"].to_list() == [3, 2]


def test_extend_starts_at_each_stores_last_sale(stores):
    extended = stores.replace(cutoff="series").extend(2)

    expected = pl.DataFrame(
        {
            "day": [0, 1, 2, 3, 4, 0, 1, 2, 3],
            "region": ["a"] * 5 + ["b"] * 4,
            "price": [2, 1, 3, None, None, 6, 4, 5, None],
            "__step": [-2, -1, 0, 1, 2, -1, 0, 1, 2],
        }
    )
    assert_frame_equal(extended.indexed().select(expected.columns).collect(), expected)
    assert_frame_equal(extended.extend(1).frame.collect(), extended.frame.collect())


def test_extend_preserves_month_ends_across_leap_day():
    days = [date(2024, 1, 31), date(2024, 2, 29), date(2024, 3, 31)]
    sales = pl.DataFrame({"id": [1] * 3, "t": days, "y": [1, 2, None], "x": [2, 3, 4]})
    panel = Panel(sales, keys="id", time="t", target="y", freq="1mo", known="x", lead={"x": 1})

    result = panel.as_of(None).extend(2).frame.select("t", "x").collect()

    expected = pl.DataFrame({"t": [*days, date(2024, 4, 30)], "x": [2, 3, 4, None]})
    assert_frame_equal(result, expected)


def test_extend_week_on_daily_grid_preserves_time_of_day():
    start = datetime(2026, 1, 1, 9)
    frame = pl.DataFrame({"id": [1], "t": [start], "y": [1.0]})
    panel = Panel(frame, keys="id", time="t", target="y", freq="1d")

    result = panel.extend("1w").indexed().collect()

    assert result["t"].to_list() == [start + timedelta(days=i) for i in range(8)]
    assert result["__step"].to_list() == list(range(8))


def test_validate_reports_duplicate_off_grid_rows_and_missing_days():
    days = [date(2024, 1, day) for day in [1, 4, 4, 5]]
    data = pl.DataFrame({"id": [1] * 4, "t": days, "y": [4, 3, 6, 9], "s": [1, 1, 2, 1]})
    panel = Panel(data, keys="id", time="t", freq="2d", target="y", static=["s"])

    report = panel.validate()

    assert report.select("duplicates", "gaps", "off_grid", "varying_static").row(0) == (
        1,
        1,
        1,
        True,
    )


def test_replace_clears_static_role(stores):
    assert stores.replace(static=None).static == ()
    assert stores.static == ("region",)


@pytest.mark.parametrize(
    "changes, error",
    [
        ({"known": ["traffic"]}, "duplicate roles"),
        ({"keys": []}, "at least one key"),
        ({"freq": "1d"}, "Integer panel time"),
        ({"freq": "irregular"}, "Invalid frequency"),
        ({"target": "absent"}, "missing"),
        ({"delay": {"price": 1}}, "observed column"),
    ],
    ids=["overlapping-roles", "no-keys", "calendar-frequency", "bad-frequency", "target", "delay"],
)
def test_invalid_roles_and_frequency(stores, changes, error):
    with pytest.raises(ValueError, match=error):
        stores.replace(**changes)


@pytest.mark.parametrize(
    "column, dtype, freq, error",
    [
        ("sales", pl.String, "1i", "numeric"),
        ("day", pl.Float64, "1i", "integer"),
        ("day", pl.Date, "3h", "incompatible"),
    ],
)
def test_incompatible_dtype(stores, column, dtype, freq, error):
    frame = stores.frame.cast({column: dtype})
    with pytest.raises(ValueError, match=error):
        stores.replace(frame=frame, freq=freq)


def test_generated_lag_names_are_reserved(stores):
    with pytest.raises(ValueError, match="reserved"):
        stores.replace(frame=stores.frame.with_columns(other_lag5=pl.lit(1)))


def test_requires_polars_frame(stores):
    with pytest.raises(TypeError, match="Polars"):
        stores.replace(frame={"sales": [1, 2]})


def test_pickle_preserves_cutoff_and_mask(stores):
    panel = stores.as_of(1)

    restored = pickle.loads(pickle.dumps(panel))

    assert restored.cutoff == panel.cutoff
    assert_frame_equal(restored.frame.collect(), panel.frame.collect())
