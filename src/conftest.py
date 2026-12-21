"""Supply small local archives to executable dataset examples in offline CI."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterator
from datetime import datetime, timedelta
from zipfile import ZipFile

import pytest


@pytest.fixture(autouse=True, scope="module")
def dataset_doctest_cache(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[None]:
    """Run loader examples with local archives when no dataset cache is configured."""
    # An explicit cache opts into running on the original verified downloads.
    if request.path.parent.name != "datasets" or os.getenv("ZUKUNFT_CACHE"):
        yield
        return

    from zukunft.datasets.sources import SOURCES

    root = tmp_path_factory.mktemp("archives")
    patches = pytest.MonkeyPatch()
    patches.setenv("ZUKUNFT_CACHE", str(root / "cache"))

    def archive(name: str, files: dict[str, str]) -> None:
        path = root / f"{name}.zip"
        with ZipFile(path, "w") as stream:
            for file, data in files.items():
                stream.writestr(file, data)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        patches.setitem(SOURCES, name, (path.as_uri(), digest))

    for name, freq, h in (
        ("m1_monthly", "monthly", 18),
        ("m3_yearly", "yearly", 6),
        ("m4_daily", "daily", 14),
        ("tourism_monthly", "monthly", 24),
    ):
        ys = ",".join(map(str, range(h * 3)))
        archive(name, {"data.tsf": f"@frequency {freq}\n@horizon {h}\n@data\nA:{ys}\n"})

    start = datetime(2024, 1, 1)
    dates = ",".join(str((start + timedelta(weeks=i)).date()) for i in range(32))
    sales = "Store,Product," + dates + "\nX,A," + ",".join(map(str, range(32))) + "\n"
    archive("vn1-forecasting-competition", {"Phase 0 - Sales.csv": sales})
    archive("vn2-inventory-competition", {"Week 8 - Sales.csv": sales})

    retail = {}
    for part, days in (("train", range(1, 29)), ("test", range(29, 57))):
        cols = ",".join(f"d_{i}" for i in days)
        row = ",".join(map(str, days))
        retail[f"sales_{part}_evaluation.csv"] = f"store_id,item_id,{cols}\nA,P,{row}\n"
    archive("m5", retail)
    archive(
        "hierarchy",
        {
            "TourismSmall/data.csv": ",total,a,b\n"
            + "\n".join(f"{i},{3 * i},{i},{2 * i}" for i in range(24)),
            "TourismSmall/agg_mat.csv": ",a,b\ntotal,1,1\na,1,0\nb,0,1\n",
        },
    )
    archive(
        "long",
        {
            "ETTh1/M/df_y.csv": "ds,unique_id,y\n"
            + "\n".join(f"{start + timedelta(hours=i)},a,{i}" for i in range(192))
        },
    )
    try:
        yield
    finally:
        patches.undo()
