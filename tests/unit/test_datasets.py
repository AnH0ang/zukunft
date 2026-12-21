"""Offline loader checks."""

from datetime import date
from io import BytesIO
from zipfile import ZipFile

import pytest

from zukunft import datasets as ds
from zukunft.datasets.archives import cached_file
from zukunft.datasets.bundle import make_bundle
from zukunft.datasets.competitions import read_tsf
from zukunft.datasets.sources import SOURCES


def test_synthetic():
    data = ds.synthetic(n_series=3, length=30, h=6, season=7, freq="2i")
    assert data.test.height == 18
    assert data.train.frame.collect()["y"].null_count() == 18
    assert data.panel.frame.collect()["time"].max() == 58
    assert data.train.cutoff == 46
    assert ds.synthetic(n_series=3, length=30, h=6, season=7, freq="2i").test.equals(data.test)
    assert ds.synthetic(1, 20, h=1, freq="15m").train.cutoff.minute == 30


def test_air_passengers():
    data = ds.air_passengers()
    assert data.train.cutoff == date(1959, 12, 1)
    assert data.test["y"].to_list() == [417, 391, 419, 461, 472, 535, 622, 606, 508, 461, 390, 432]
    assert data.panel.validate()["gaps"].item() == 0


def test_tsf_and_checksum(tmp_path):
    archive = BytesIO()
    with ZipFile(archive, "w") as z:
        z.writestr("a.tsf", "@frequency hourly\n@horizon 2\n@data\na:1,?,3,4\nb:2,3,4\n")
    with ZipFile(archive) as z:
        data = read_tsf(z)
    assert data["time"].to_list() == [-3, -2, -1, 0, -2, -1, 0]
    assert data["y"].to_list() == [1, None, 3, 4, 2, 3, 4]
    (tmp_path / "m3_monthly.zip").write_bytes(archive.getvalue())
    with pytest.raises(ValueError, match="checksum mismatch"):
        ds.m3(cache_dir=tmp_path)
    assert ds.catalog()["name"].n_unique() == ds.catalog().height


def local_source(monkeypatch, root, name, files):
    """Provide a real ZIP over file://, including the independent integrity hash."""
    import hashlib

    source = root / (name + "-published.zip")
    with ZipFile(source, "w") as archive:
        for path, text in files.items():
            archive.writestr(path, text)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    monkeypatch.setitem(SOURCES, name, (source.as_uri(), digest))
    return source


@pytest.mark.parametrize(
    "loader,source,freq,season",
    [
        (ds.m1, "m1_yearly", "yearly", 1),
        (ds.m3, "m3_quarterly", "quarterly", 4),
        (ds.m4, "m4_weekly", "weekly", 1),
        (ds.tourism, "tourism_monthly", "monthly", 12),
    ],
)
def test_archive_lengths_and_cache(monkeypatch, tmp_path, loader, source, freq, season):
    published = local_source(
        monkeypatch,
        tmp_path,
        source,
        {"data.tsf": f"@frequency {freq}\n@horizon 2\n@data\na:1,2,3,4\nb:2,3,4\n"},
    )
    cache = tmp_path / "cache"
    data = loader(freq, cache_dir=cache)
    assert data.test["y"].to_list() == [3, 4, 3, 4]
    assert data.season == season and data.h == 2
    assert data.train.cutoff == -2
    assert data.train.frame.collect()["y"].null_count() == 4
    published.unlink()
    (cache / (source + ".zip")).unlink()
    assert loader(freq, cache_dir=cache).test.equals(data.test)


def test_vn_sales(monkeypatch, tmp_path):
    from datetime import timedelta

    def phase(start, end):
        dates = [str(date(2024, 1, 1) + timedelta(weeks=w)) for w in range(start, end)]
        return (
            "Store,Product,"
            + ",".join(dates)
            + "\nA,B,"
            + ",".join(map(str, range(start, end)))
            + "\n"
        )

    local_source(
        monkeypatch,
        tmp_path,
        "vn1-forecasting-competition",
        {"Phase 0 - Sales.csv": phase(0, 5), "Phase 1 - Sales.csv": phase(5, 18)},
    )
    local_source(
        monkeypatch,
        tmp_path,
        "vn2-inventory-competition",
        {"Week 0 - Sales.csv": phase(0, 10), "Week 8 - Sales.csv": phase(0, 18)},
    )
    first, second = ds.vn1(cache_dir=tmp_path), ds.vn2(cache_dir=tmp_path)
    assert first.test["y"].to_list() == list(range(5, 18))
    assert second.test["y"].to_list() == list(range(10, 18))
    assert second.panel.validate()["duplicates"].item() == 0
    assert first.test["id"].unique().to_list() == ["A/B"]


def test_retail_calendar(monkeypatch, tmp_path):
    def sales(start, end):
        headers = ",".join(f"d_{i}" for i in range(start, end))
        values = ",".join(map(str, range(start, end)))
        return f"store_id,item_id,{headers}\nX,01,{values}\n"

    local_source(
        monkeypatch,
        tmp_path,
        "m5",
        {"sales_train_evaluation.csv": sales(1, 4), "sales_test_evaluation.csv": sales(4, 32)},
    )
    retail = ds.m5(cache_dir=tmp_path)
    assert retail.train.cutoff == date(2011, 1, 31)
    assert retail.test["y"].to_list() == list(range(4, 32))


def test_hierarchical_and_multivariate(monkeypatch, tmp_path):
    local_source(
        monkeypatch,
        tmp_path,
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
    local_source(
        monkeypatch,
        tmp_path,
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


def test_invalid_dataset_specs(tmp_path):
    with pytest.raises(ValueError, match="length"):
        ds.synthetic(length=3, h=4)
    with pytest.raises(ValueError, match="Unknown group"):
        ds.hierarchical("missing")
    with pytest.raises(ValueError, match="Unknown dataset"):
        ds.monash("missing")
    with pytest.raises(ValueError, match="dedicated"):
        ds.monash("m5")
    with pytest.raises(ValueError, match="Invalid dataset group"):
        cached_file("long", tmp_path, lambda _: None, "../outside")
    with pytest.raises(ValueError, match="positive"):
        make_bundle(ds.air_passengers().panel.frame, "sample", 0, 12, "1mo")
    with pytest.raises(ValueError, match="no usable series"):
        make_bundle(ds.air_passengers().panel.frame.head(0), "sample", 1, 12, "1mo")
