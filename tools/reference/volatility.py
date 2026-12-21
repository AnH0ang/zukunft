"""Generate StatsForecast ARCH and GARCH trajectories and native intervals."""

from pathlib import Path

import numpy as np
import polars as pl
from statsforecast import models

if __package__:
    from .volatility_fixture import fixture_name
else:
    from volatility_fixture import fixture_name

DATA = Path(__file__).resolve().parents[2] / "tests/reference/data"


def main() -> None:
    panel = pl.read_parquet(DATA / "statistical.parquet").filter(pl.col("model") == "Naive")
    samples = dict(panel.select("series", "y").iter_rows())
    rng = np.random.default_rng(82)
    samples["innovations"] = rng.normal(size=240).tolist()
    rows = []
    for p, q in [(1, 0), (1, 1), (2, 0), (1, 2)]:
        for name, values in samples.items():
            ref = models.GARCH(p=p, q=q) if q else models.ARCH(p=p)
            ref.fit(np.asarray(values, dtype=float))
            out = ref.predict(12, level=[80])
            rows.append(
                dict(
                    series=name,
                    p=p,
                    q=q,
                    y=values,
                    params=ref.model_["coeff"].tolist(),
                    fitted=ref.model_["fitted"].tolist(),
                    pred=out["mean"].tolist(),
                    lower=out["lo-80"].tolist(),
                    upper=out["hi-80"].tolist(),
                )
            )
    pl.DataFrame(rows).write_parquet(DATA / fixture_name())


if __name__ == "__main__":
    main()
