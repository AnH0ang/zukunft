"""Non-default tsfresh reductions with explicitly supplied time indices and queries.

The optional matrixprofile package uses a separate CPython 3.11 reference
environment with NumPy 1.26 and matrixprofile 1.1.10. Other environments
regenerate the query and timewise cases only.
"""

import json
from datetime import datetime, timedelta
from importlib.metadata import version
from pathlib import Path

import numpy as np
import polars as pl
from tsfresh.feature_extraction import feature_calculators as fc

DATA = Path(__file__).resolve().parents[2] / "tests/reference/data"


def main() -> None:
    values = np.asarray(json.loads((DATA / "tsfresh_manifest.json").read_text())["values"])
    query = values[5:13].tolist()
    timeline = [datetime(2020, 1, 1) + timedelta(hours=i) for i in range(len(values))]
    indexed = pl.DataFrame({"time": timeline, "y": values}).to_pandas().set_index("time")["y"]
    rows = []
    for name, args, signal in [
        (
            "linear_trend_timewise",
            [dict(attr=a) for a in ("slope", "intercept", "stderr", "pvalue", "rvalue")],
            indexed,
        ),
        (
            "query_similarity_count",
            [dict(query=query, threshold=2.0, normalize=flag) for flag in (True, False)],
            values,
        ),
    ]:
        for kw in args:
            value = getattr(fc, name)(signal, [kw])[0][1]
            rows.append((name, json.dumps(kw), float(value), version("tsfresh")))
    columns = ["name", "params", "value", "version"]
    pl.DataFrame(rows, schema=columns, orient="row").write_parquet(DATA / "tsfresh_extra.parquet")
    if fc.mp is not None:
        matrix = []
        for width in (6, 12):
            for feature in ("mean", "min", "max", "median", "25", "75"):
                kw = dict(windows=width, feature=feature)
                value = fc.matrix_profile(values, [kw])[0][1]
                matrix.append(
                    ("matrix_profile", json.dumps(kw), float(value), version("matrixprofile"))
                )
        pl.DataFrame(matrix, schema=columns, orient="row").write_parquet(
            DATA / "tsfresh_matrix.parquet"
        )


if __name__ == "__main__":
    main()
