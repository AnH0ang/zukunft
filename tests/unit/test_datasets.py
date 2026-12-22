"""Small, offline versions of the published competition archives."""

import hashlib
from datetime import date, datetime, timedelta
from zipfile import ZipFile

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from zukunft import datasets
from zukunft.datasets.archives import cached_file
from zukunft.datasets.bundle import make_bundle
from zukunft.datasets.competitions import read_tsf
from zukunft.datasets.sources import SOURCES


@pytest.fixture
def publish(tmp_path, monkeypatch):
    """Serve real ZIP files over file:// with an independent checksum."""
    monkeypatch.setenv("ZUKUNFT_CACHE", str(tmp_path))

    def publish_archive(name, files):
        path = tmp_path / f"{name}-source.zip"
        with ZipFile(path, "w") as archive:
            for member, contents in files.items():
                archive.writestr(member, contents)
        checksum = hashlib.sha256(path.read_bytes()).hexdigest()
        monkeypatch.setitem(SOURCES, name, (path.as_uri(), checksum))
        return path

    return publish_archive


def test_catalog_lists_public_names_and_archive_checksums():
    catalog = datasets.catalog()

    assert catalog["name"].is_sorted()
    assert catalog["name"].n_unique() == catalog.height
    builtins = catalog.filter(pl.col("sha256").is_null())
    assert builtins["name"].to_list() == ["air_passengers", "synthetic"]
    assert {"vn1", "vn2", "hierarchical", "long_horizon"} <= set(catalog["name"])
    assert catalog["sha256"].drop_nulls().str.contains(r"^[0-9a-f]{64}$").all()


def test_synthetic_masks_exactly_the_holdout():
    data = datasets.synthetic(n_series=3, length=30, h=6, season=7, freq="2i")
    train = data.train.frame.collect()
    full = data.panel.frame.collect()

    assert data.train.cutoff == 46
    assert data.test["time"].to_list() == [48, 50, 52, 54, 56, 58] * 3
    assert_frame_equal(data.test, full.filter(pl.col("time") > 46))
    assert_frame_equal(train.filter(pl.col("y").is_null()).drop("y"), data.test.drop("y"))


def test_synthetic_subhourly_cutoff():
    data = datasets.synthetic(1, 20, h=1, freq="15m")

    assert data.train.cutoff == datetime(2000, 1, 1, 4, 30)
    assert data.train.indexed().collect()["__step"].tail(3).to_list() == [-1, 0, 1]


def test_tsf_aligns_unequal_series_at_zero(publish):
    contents = "@frequency hourly\n@horizon 2\n@data\na:1,?,3,4\nb:2,3,4\n"
    path = publish("hourly", {"series.tsf": contents})

    with ZipFile(path) as archive:
        result = read_tsf(archive)

    expected = pl.DataFrame(
        {
            "id": ["a"] * 4 + ["b"] * 3,
            "time": [-3, -2, -1, 0, -2, -1, 0],
            "y": [1.0, None, 3.0, 4.0, 2.0, 3.0, 4.0],
        }
    )
    assert_frame_equal(result.select(expected.columns), expected)


@pytest.mark.parametrize(
    "loader, frequency, season",
    [
        (datasets.m1, "monthly", 12),
        (datasets.tourism, "quarterly", 4),
        (datasets.m4, "weekly", 1),
    ],
)
def test_competition_season_and_holdout(publish, loader, frequency, season):
    name = f"{loader.__name__}_{frequency}"
    contents = f"@frequency {frequency}\n@horizon 2\n@data\na:1,2,3,4\nb:2,3,4\n"
    publish(name, {"data.tsf": contents})

    data = loader(frequency.upper())

    assert data.info["name"] == name
    assert data.season == season
    assert data.train.cutoff == -2
    assert data.test["y"].to_list() == [3, 4, 3, 4]


def test_parquet_cache_survives_removal_of_both_archives(publish, tmp_path):
    contents = "@frequency monthly\n@horizon 2\n@data\na:1,2,3,4\n"
    source = publish("m3_monthly", {"data.tsf": contents})
    first = datasets.m3(cache_dir=tmp_path)
    source.unlink()
    (tmp_path / "m3_monthly.zip").unlink()

    cached = datasets.m3(cache_dir=tmp_path)

    assert cached.test["y"].to_list() == [3, 4]
    assert_frame_equal(cached.test, first.test)


def test_corrupt_archive_fails_checksum(tmp_path):
    (tmp_path / "m3_monthly.zip").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum mismatch"):
        datasets.m3(cache_dir=tmp_path)


@pytest.mark.parametrize("group", ["../outside", "nested/group"])
def test_cache_requires_a_group_name_without_directories(tmp_path, group):
    with pytest.raises(ValueError, match="Invalid dataset group"):
        cached_file("long", tmp_path, read_tsf, group)

    assert not list(tmp_path.iterdir())


def _weekly_sales(start, stop):
    weeks = range(start, stop)
    dates = ",".join(str(date(2024, 1, 1) + timedelta(weeks=w)) for w in weeks)
    return f"Store,Product,{dates}\nA,B,{','.join(map(str, weeks))}\n"


@pytest.mark.parametrize(
    "loader, source, files, horizon",
    [
        pytest.param(
            datasets.vn1,
            "vn1-forecasting-competition",
            {
                "Phase 0 - Sales.csv": _weekly_sales(0, 5),
                "Phase 1 - Sales.csv": _weekly_sales(5, 18),
            },
            13,
            id="combine-phases",
        ),
        pytest.param(
            datasets.vn2,
            "vn2-inventory-competition",
            {
                "Week 0 - Sales.csv": _weekly_sales(0, 10),
                "Week 8 - Sales.csv": _weekly_sales(0, 18),
            },
            8,
            id="last-snapshot",
        ),
    ],
)
def test_weekly_sales(publish, loader, source, files, horizon):
    publish(source, files)

    data = loader()

    assert data.panel.frame.collect()["y"].to_list() == list(range(18))
    assert data.panel.validate()["duplicates"].item() == 0
    assert data.test["y"].to_list() == list(range(18 - horizon, 18))
    assert data.test["id"].to_list() == ["A/B"] * horizon


def test_m5_maps_day_numbers_to_calendar_dates(publish):
    def sales(start, stop):
        days = range(start, stop)
        headers = ",".join(f"d_{i}" for i in days)
        return f"store_id,item_id,{headers}\nX,01,{','.join(map(str, days))}\n"

    publish(
        "m5", {"sales_train_evaluation.csv": sales(1, 4), "sales_test_evaluation.csv": sales(4, 32)}
    )

    data = datasets.m5()

    assert data.train.cutoff == date(2011, 1, 31)
    assert data.test["time"].to_list() == [date(2011, 2, d) for d in range(1, 29)]
    assert data.test["y"].to_list() == list(range(4, 32))


def test_hierarchical_includes_summing_matrix_and_all_nodes(publish):
    rows = "\n".join(f"{i},{3 * i},{i},{2 * i}" for i in range(7))
    publish(
        "hierarchy",
        {
            "TourismSmall/data.csv": f",total,a,b\n{rows}",
            "TourismSmall/agg_mat.csv": ",a,b\ntotal,1,1\na,1,0\nb,0,1\n",
        },
    )

    data = datasets.hierarchical("tourismsmall")

    expected = pl.DataFrame({"node": ["total", "a", "b"], "a": [1, 1, 0], "b": [1, 0, 1]})
    assert_frame_equal(data.info["matrix"], expected)
    assert data.train.cutoff == 2
    assert data.test["id"].to_list() == ["a"] * 4 + ["b"] * 4 + ["total"] * 4


def test_long_horizon_holds_out_each_series(publish):
    rows = "\n".join(f"2024-01-01 {i:02}:00:00,{key},{i}" for i in range(10) for key in ["a", "b"])
    publish("long", {"ETTh1/M/df_y.csv": f"ds,unique_id,y\n{rows}"})

    data = datasets.long_horizon("etth1", h=3)

    assert data.panel.freq == "1h"
    assert data.train.cutoff == datetime(2024, 1, 1, 6)
    assert data.test["id"].to_list() == ["a"] * 3 + ["b"] * 3
    assert data.test["y"].to_list() == [7, 8, 9] * 2


@pytest.mark.parametrize(
    "loader, options, error",
    [
        (datasets.synthetic, {"length": 3, "h": 4}, "length"),
        (datasets.hierarchical, {"group": "missing"}, "Unknown group"),
        (datasets.monash, {"name": "missing"}, "Unknown dataset"),
        (datasets.monash, {"name": "m5"}, "dedicated"),
    ],
    ids=["short-history", "unknown-group", "unknown-dataset", "dedicated-loader"],
)
def test_invalid_dataset(loader, options, error):
    with pytest.raises(ValueError, match=error):
        loader(**options)


@pytest.mark.parametrize("length, h, error", [(24, 0, "positive"), (0, 1, "no usable series")])
def test_invalid_holdout(length, h, error):
    frame = datasets.synthetic(1, 24, h=2, freq="1mo").panel.frame.head(length)
    with pytest.raises(ValueError, match=error):
        make_bundle(frame, "sample", h, 12, "1mo")
