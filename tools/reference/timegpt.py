"""Extract the five TimeGPT forecast rows published by Nixtla, without an API call."""

import json
import re
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import polars as pl

REVISION = "07e6c03d89297d2d4a1309fb45538a2e2339b931"
NOTEBOOK = "nbs/docs/tutorials/10_uncertainty_quantification_with_quantile_forecasts.ipynb"
SOURCE = f"https://raw.githubusercontent.com/Nixtla/nixtla/{REVISION}/{NOTEBOOK}"
DATA = Path(__file__).resolve().parents[2] / "tests/reference/data"


def extract(blob: bytes) -> dict:
    cell = json.loads(blob)["cells"][15]
    source = "".join(cell["source"])
    assert 'model="timegpt-1"' in source and "h=12" in source and ".head()" in source
    html = "".join(
        part for out in cell["outputs"] for part in out.get("data", {}).get("text/html", [])
    )
    header = re.findall(r"<th>([^<]+)</th>", html)[:11]
    assert header == ["timestamp", "TimeGPT", *[f"TimeGPT-q-{q}" for q in range(10, 100, 10)]]
    fields = re.findall(r"<td>([^<]+)</td>", html)
    assert len(fields) == 5 * len(header)
    return dict(
        source=SOURCE,
        sha256=sha256(blob).hexdigest(),
        cell=15,
        model="timegpt-1",
        dataset="AirPassengers",
        requested_horizon=12,
        reported_rows=5,
        result={key: [float(v) if i else v for v in fields[i::11]] for i, key in enumerate(header)},
    )


def write(fixture: dict) -> None:
    pl.DataFrame(fixture["result"]).write_parquet(DATA / "timegpt.parquet")
    metadata = {key: value for key, value in fixture.items() if key != "result"}
    (DATA / "timegpt_manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    with urlopen(SOURCE, timeout=30) as response:
        fixture = extract(response.read())
    write(fixture)
