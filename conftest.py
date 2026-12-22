"""Local dataset archives shared by loader tests and API examples."""

import hashlib
from datetime import date, datetime, timedelta
from zipfile import ZipFile

import pytest


@pytest.fixture
def local_source(monkeypatch, tmp_path):
    """Publish a checksummed ZIP over file:// without changing the public catalogue."""
    from zukunft.datasets import archives

    # An unregistered example should fail before attempting a network request.
    monkeypatch.setattr(archives, "SOURCES", {})

    def publish(name, files):
        source = tmp_path / f"{name}-published.zip"
        with ZipFile(source, "w") as archive:
            for path, text in files.items():
                archive.writestr(path, text)
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        archives.SOURCES[name] = (source.as_uri(), digest)
        return source

    return publish


def phase(start, end):
    weeks = range(start, end)
    dates = ",".join(str(date(2024, 1, 1) + timedelta(weeks=w)) for w in weeks)
    return f"Store,Product,{dates}\nA,B,{','.join(map(str, weeks))}\n"


def sales(start, end):
    headers = ",".join(f"d_{i}" for i in range(start, end))
    values = ",".join(map(str, range(start, end)))
    return f"store_id,item_id,{headers}\nX,01,{values}\n"


@pytest.fixture
def benchmark_cache(local_source, tmp_path):
    """Provide small benchmark files with enough history for the published holdouts."""
    for name, frequency, horizon in [
        ("m1_monthly", "monthly", 18),
        ("m3_yearly", "yearly", 6),
        ("m4_daily", "daily", 14),
        ("tourism_monthly", "monthly", 24),
    ]:
        values = ",".join(map(str, range(horizon + 2)))
        tsf = f"@frequency {frequency}\n@horizon {horizon}\n@data\na:{values}\n"
        local_source(name, {"data.tsf": tsf})

    local_source(
        "vn1-forecasting-competition",
        {"Phase 0 - Sales.csv": phase(0, 5), "Phase 1 - Sales.csv": phase(5, 18)},
    )
    local_source(
        "vn2-inventory-competition",
        {"Week 0 - Sales.csv": phase(0, 10), "Week 8 - Sales.csv": phase(0, 18)},
    )
    local_source(
        "m5",
        {"sales_train_evaluation.csv": sales(1, 4), "sales_test_evaluation.csv": sales(4, 32)},
    )
    local_source(
        "hierarchy",
        {
            "TourismSmall/data.csv": ",total,a,b\n"
            + "\n".join(f"{i},{3 * i},{i},{2 * i}" for i in range(7)),
            "TourismSmall/agg_mat.csv": ",a,b\ntotal,1,1\na,1,0\nb,0,1\n",
        },
    )
    start = datetime(2024, 1, 1)
    rows = (f"{start + timedelta(hours=i)},{key},{i}" for i in range(98) for key in ["a", "b"])
    local_source("long", {"ETTh1/M/df_y.csv": "ds,unique_id,y\n" + "\n".join(rows)})
    return tmp_path


@pytest.fixture
def doctest_namespace(request, doctest_namespace, monkeypatch):
    """Run dataset examples with a fresh cache backed only by local archives."""
    if request.node.name.startswith("zukunft.datasets."):
        cache = request.getfixturevalue("benchmark_cache")
        monkeypatch.setenv("ZUKUNFT_CACHE", str(cache))
    return doctest_namespace
