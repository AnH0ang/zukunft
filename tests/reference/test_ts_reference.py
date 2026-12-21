"""Parity of individual calculator settings against stored tsfresh results."""

import json
from pathlib import Path

import numpy as np
import polars as pl

from zukunft import ts

DATA = Path(__file__).parent / "data"


def test_reductions():
    values = json.loads((DATA / "tsfresh_manifest.json").read_text())["values"]
    sample = pl.DataFrame({"y": values})
    reference = pl.read_parquet(DATA / "tsfresh.parquet")
    expressions = []
    for i, (name, params, _) in enumerate(reference.iter_rows()):
        expr = getattr(ts, name)("y", **json.loads(params))
        expressions.append(expr.cast(pl.Float64).alias(str(i)))
    actual = sample.select(expressions).to_numpy()[0]
    expected = reference["value"].to_numpy()
    mismatches = ~np.isclose(actual, expected, rtol=1e-8, atol=1e-8, equal_nan=True)
    assert not mismatches.any(), (
        reference.with_columns(actual=pl.Series(actual)).filter(mismatches).to_dicts()
    )


def test_timewise_query_and_matrix_profile():
    values = json.loads((DATA / "tsfresh_manifest.json").read_text())["values"]
    sample = pl.DataFrame({"y": values})
    for name in ("extra", "matrix"):
        reference = pl.read_parquet(DATA / f"tsfresh_{name}.parquet")
        assert len(reference) == (7 if name == "extra" else 12)
        for key, params, expected, _ in reference.iter_rows():
            value = sample.select(getattr(ts, key)("y", **json.loads(params))).item()
            np.testing.assert_allclose(
                value, expected, rtol=1e-8, atol=0, err_msg=key + " " + params
            )
