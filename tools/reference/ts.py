"""Generate tsfresh golden reductions in the optional reference environment."""

from __future__ import annotations

import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import polars as pl
from tsfresh.feature_extraction import ComprehensiveFCParameters
from tsfresh.feature_extraction import feature_calculators as fc

DATA = Path(__file__).resolve().parents[2] / "tests/reference/data"
SEED = 587


def main() -> None:
    """Compute each preset calculator on a reproducible nonlinear signal."""
    rng = np.random.default_rng(SEED)
    values = rng.standard_normal(136) + np.sin(np.arange(136) / 5)
    params = ComprehensiveFCParameters()
    records = []
    for name, args in params.items():
        if name in {"linear_trend_timewise", "query_similarity_count"}:
            # These require a DateTimeIndex or an externally supplied query.
            continue
        calculator = getattr(fc, name)
        for kw in args or [{}]:
            if calculator.fctype == "combiner":
                result = list(calculator(values, param=[kw]))[0][1]
            else:
                result = calculator(values, **kw)
            records.append((name, json.dumps(kw), float(result)))
    pl.DataFrame(records, schema=["name", "params", "value"], orient="row").write_parquet(
        DATA / "tsfresh.parquet"
    )
    (DATA / "tsfresh_manifest.json").write_text(
        json.dumps(
            {
                "seed": SEED,
                "values": values.tolist(),
                "versions": {
                    key: version(key) for key in ["tsfresh", "scipy", "numpy", "statsmodels"]
                },
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
