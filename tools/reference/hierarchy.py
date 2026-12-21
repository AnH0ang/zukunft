"""Generate reconciliation examples with HierarchicalForecast's matrix API."""

from __future__ import annotations

import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import polars as pl
from hierarchicalforecast.methods import BottomUp, MiddleOut, MinTrace, TopDown

DATA = Path(__file__).resolve().parents[2] / "tests/reference/data"
SEED = 97
H = 4
N = 35


def examples(crossed: bool) -> list[dict]:
    """Run each applicable method on a nested or crossed grouping."""
    rng = np.random.default_rng(SEED + int(crossed))
    stores = np.repeat(["a", "b"], 2)
    items = np.tile(["x", "y"], 2)
    dimensions = [("total", None), ("store", stores)]
    if crossed:
        dimensions.append(("item", items))
    dimensions.append(("store/item", np.arange(4)))
    nodes = []
    tags = {}
    for level, values in dimensions:
        first = len(nodes)
        for value in np.unique(values) if values is not None else [None]:
            members = np.ones(4, dtype=bool) if values is None else values == value
            nodes.append(
                dict(
                    level=level,
                    store=stores[members][0] if "store" in level else None,
                    item=items[members][0] if "item" in level else None,
                    members=members,
                )
            )
        tags[level] = np.arange(first, len(nodes))
    S = np.stack([node.pop("members") for node in nodes]).astype(np.float64)
    history = S @ rng.uniform(1, 20, (4, N))
    # Correlated, heteroscedastic residuals exercise both off-diagonal shrinkage
    # and per-series weights. The base forecasts are deliberately incoherent.
    errors = rng.normal(size=(len(S), N)) + rng.normal(size=(1, N)) * 1.5
    errors *= rng.uniform(0.4, 2.0, (len(S), 1))
    base = S @ rng.uniform(4, 8, (4, H)) + rng.normal(size=(len(S), H))
    inputs = dict(S=S, tags=tags, y_insample=history, y_hat_insample=history - errors, y_hat=base)
    models = {
        "bottom_up": BottomUp(),
        **{name: MinTrace(name) for name in ("ols", "wls_struct", "wls_var", "mint_shrink")},
    }
    if not crossed:
        for name, method in [
            ("historical", "proportion_averages"),
            ("forecast", "forecast_proportions"),
        ]:
            models["top_down_" + name] = TopDown(method=method)
            models["middle_out_" + name] = MiddleOut(middle_level="store", top_down_method=method)
    for i, node in enumerate(nodes):
        node.update(
            history=history[i].tolist(),
            residual=errors[i].tolist(),
            pred=base[i].tolist(),
            crossed=crossed,
        )
    for name, model in models.items():
        result = model.fit_predict(**inputs)["mean"]
        for node, values in zip(nodes, result, strict=True):
            node[name] = values.tolist()
    return nodes


def main() -> None:
    """Save inputs, residuals and numerical references without library dependencies."""
    DATA.mkdir(parents=True, exist_ok=True)
    records = examples(False) + examples(True)
    pl.DataFrame(records).write_parquet(DATA / "hierarchy.parquet")
    manifest = {
        "seed": SEED,
        "h": H,
        "length": N,
        "versions": {pkg: version(pkg) for pkg in ("hierarchicalforecast", "numpy", "polars")},
    }
    (DATA / "hierarchy_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
