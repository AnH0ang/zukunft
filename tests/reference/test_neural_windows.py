"""Compare forecasts after training on sampled windows with NeuralForecast."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

import zukunft as zk
from tools.reference.neural_fixture import fixture_stem
from zukunft.models import neural

pytest.importorskip("torch")
pytest.importorskip("lightning")

CASES = {
    row["name"]: row
    for row in pl.read_parquet(
        Path(__file__).parent / "data" / f"{fixture_stem()}.parquet"
    ).to_dicts()
}


@pytest.mark.parametrize("name", CASES)
def test_sampled_training(name):
    expected = CASES[name]
    kw = (
        dict(n_layers=2, n_heads=4, linear_hidden_size=32, patch_len=4, stride=2)
        if name == "PatchTST"
        else {}
    )
    spec = getattr(neural, name)(
        context=12,
        hidden_size=16,
        max_updates=5,
        batch_size=5,
        series_batch_size=3,
        seed=23,
        device="cpu",
        **kw,
    )
    df = pl.DataFrame(expected["train"])
    panel = zk.Panel(df, keys="unique_id", time="ds", target="y", freq="1i")
    fitted = spec.fit(panel, 4)

    pred = fitted.predict(panel.extend(4), 4).sort("unique_id", "ds")

    np.testing.assert_allclose(pred["pred"], expected["forecast"], atol=1e-5, rtol=1e-5)
