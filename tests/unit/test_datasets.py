"""Offline loader checks."""

import hashlib
from datetime import date, timedelta
from zipfile import ZipFile

import pytest

from zukunft import datasets as ds
from zukunft.datasets.archives import cached_file
from zukunft.datasets.bundle import make_bundle
from zukunft.datasets.competitions import read_tsf
from zukunft.datasets.sources import SOURCES


def test_synthetic_masks_the_holdout():
    data = ds.synthetic(n_series=3, length=30, h=6, season=7, freq="2i")
    assert data.test.height == 18
    assert data.train.frame.collect()["y"].null_count() == 18
    assert data.panel.frame.collect()["time"].max() == 58
    assert data.train.cutoff == 46


def test_synthetic_subhourly_cutoff():
    data = ds.synthetic(1, 20, h=1, freq="15m")
    steps = data.train.indexed().collect()["__step"]
    assert data.train.cutoff.minute == 30
    assert steps.tail(3).to_list() == [-1, 0, 1]


def test_tsf_aligns_uneven_series_and_preserves_missing_values(tmp_path):
    with ZipFile(tmp_path / "example.zip", "w") as z:
        z.writestr("a.tsf", "@frequency hourly\n@horizon 2\n@data\na:1,?,3,4\nb:2,3,4\n")
        data = read_tsf(z)
    assert data["time"].to_list() == [-3, -2, -1, 0, -2, -1, 0]
    assert data["y"].to_list() == [1, None, 3, 4, 2, 3, 4]


def test_corrupt_archive_fails_checksum(tmp_path):
    (tmp_path / "m3_monthly.zip").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum mismatch"):
        ds.m3(cache_dir=tmp_path)


@pytest.fixture
def publish_archive(monkeypatch, tmp_path):
    """Serve a ZIP and its checksum over file:// for the offline loader tests."""

    def publish(name, files):
        source = tmp_path / f"{name}-published.zip"
        with ZipFile(source, "w") as archive:
            for path, text in files.items():
                archive.writestr(path, text)
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        monkeypatch.setitem(SOURCES, name, (source.as_uri(), digest))
        return source

    return publish


def test_weekly_m4_uses_a_one_step_season(publish_archive, tmp_path):
    tsf = "@frequency weekly\n@horizon 2\n@data\na:1,2,3,4\nb:2,3,4\n"
    publish_archive("m4_weekly", {"data.tsf": tsf})

    data = ds.m4("weekly", cache_dir=tmp_path)

    assert data.test["y"].to_list() == [3, 4, 3, 4]
    assert data.season == 1
    assert data.train.cutoff == -2


def test_cached_panel_is_usable_without_the_archive(publish_archive, tmp_path):
    tsf = "@frequency monthly\n@horizon 2\n@data\na:1,2,3,4\n"
    published = publish_archive("m3_monthly", {"data.tsf": tsf})
    ds.m3(cache_dir=tmp_path)
    published.unlink()
    (tmp_path / "m3_monthly.zip").unlink()

    cached = ds.m3(cache_dir=tmp_path)

    assert cached.test["y"].to_list() == [3, 4]


def phase(start, end):
    weeks = range(start, end)
    dates = ",".join(str(date(2024, 1, 1) + timedelta(weeks=w)) for w in weeks)
    return f"Store,Product,{dates}\nA,B,{','.join(map(str, weeks))}\n"


def test_vn1_combines_sales_phases(publish_archive, tmp_path):
    publish_archive(
        "vn1-forecasting-competition",
        {"Phase 0 - Sales.csv": phase(0, 5), "Phase 1 - Sales.csv": phase(5, 18)},
    )

    data = ds.vn1(cache_dir=tmp_path)

    assert data.test["y"].to_list() == list(range(5, 18))
    assert data.test["id"].unique().to_list() == ["A/B"]


def test_vn2_uses_the_last_snapshot(publish_archive, tmp_path):
    publish_archive(
        "vn2-inventory-competition",
        {"Week 0 - Sales.csv": phase(0, 10), "Week 8 - Sales.csv": phase(0, 18)},
    )

    data = ds.vn2(cache_dir=tmp_path)

    assert data.test["y"].to_list() == list(range(10, 18))
    assert data.panel.validate()["duplicates"].item() == 0


def test_retail_calendar(publish_archive, tmp_path):
    def sales(start, end):
        headers = ",".join(f"d_{i}" for i in range(start, end))
        values = ",".join(map(str, range(start, end)))
        return f"store_id,item_id,{headers}\nX,01,{values}\n"

    publish_archive(
        "m5",
        {"sales_train_evaluation.csv": sales(1, 4), "sales_test_evaluation.csv": sales(4, 32)},
    )

    retail = ds.m5(cache_dir=tmp_path)

    assert retail.train.cutoff == date(2011, 1, 31)
    assert retail.test["y"].to_list() == list(range(4, 32))


def test_hierarchical_dataset_includes_the_aggregation_matrix(publish_archive, tmp_path):
    publish_archive(
        "hierarchy",
        {
            "TourismSmall/data.csv": ",total,a,b\n"
            + "\n".join(f"{i},{3 * i},{i},{2 * i}" for i in range(7)),
            "TourismSmall/agg_mat.csv": ",a,b\ntotal,1,1\na,1,0\nb,0,1\n",
        },
    )

    hier = ds.hierarchical("tourismsmall", cache_dir=tmp_path)

    assert hier.info["matrix"].row(0) == ("total", 1, 1)
    assert hier.train.cutoff == 2
    assert hier.test.height == 12


def test_long_horizon_holds_out_each_series(publish_archive, tmp_path):
    publish_archive(
        "long",
        {
            "ETTh1/M/df_y.csv": "ds,unique_id,y\n"
            + "\n".join(
                f"2024-01-01 {i:02}:00:00,{key},{i}" for i in range(10) for key in ["a", "b"]
            )
        },
    )

    long = ds.long_horizon("etth1", h=3, cache_dir=tmp_path)

    assert long.train.cutoff.hour == 6
    assert long.test.height == 6
    assert long.panel.freq == "1h"


def test_synthetic_requires_history_before_holdout():
    with pytest.raises(ValueError, match="length"):
        ds.synthetic(length=3, h=4)


def test_hierarchical_rejects_unknown_group():
    with pytest.raises(ValueError, match="Unknown group"):
        ds.hierarchical("missing")


@pytest.mark.parametrize("name, error", [("missing", "Unknown dataset"), ("m5", "dedicated")])
def test_monash_rejects_unsupported_dataset(name, error):
    with pytest.raises(ValueError, match=error):
        ds.monash(name)


def test_cache_rejects_paths_as_group_names(tmp_path):
    with pytest.raises(ValueError, match="Invalid dataset group"):
        cached_file("long", tmp_path, read_tsf, "../outside")


@pytest.mark.parametrize(
    "length, horizon, error",
    [(24, 0, "positive"), (0, 1, "no usable series")],
)
def test_invalid_bundle(length, horizon, error):
    history = ds.synthetic(1, 24, h=2, freq="1mo").panel.frame.head(length)

    with pytest.raises(ValueError, match=error):
        make_bundle(history, "sample", horizon, 12, "1mo")
