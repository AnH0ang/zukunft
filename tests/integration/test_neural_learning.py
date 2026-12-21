"""Each network should learn a trend with a weekly component on CPU."""

import numpy as np
import polars as pl
import pytest

import zukunft as zk
from zukunft.models import neural

pytest.importorskip("flax")
pytest.importorskip("optax")


@pytest.fixture(scope="module")
def toy():
    rng = np.random.default_rng(42)
    ts = np.arange(90)
    targets = np.concatenate(
        [
            3
            + i * 0.3
            + (i + 1) * (0.5 * ts + np.sin(2 * np.pi * ts / 7))
            + rng.normal(0, 0.1, len(ts))
            for i in range(3)
        ]
    )
    frame = pl.DataFrame(
        {"id": np.repeat(np.arange(3), len(ts)), "t": np.tile(ts, 3), "y": targets}
    )
    p = zk.Panel(frame, keys="id", time="t", target="y", freq="1i")
    return p, forecast_error(p, zk.models.SeasonalNaive(season=7))


def forecast_error(panel, model):
    pred = zk.Forecaster({"test": model}).forecast(panel.as_of(85), 4)
    return zk.evaluate(zk.with_actual(pred, panel), zk.metrics.mae(), by=None).item()


@pytest.mark.parametrize("name", sorted(neural.__all__))
def test_learns_trend_and_seasonality(name, toy, request):
    panel, baseline = toy
    options = {}
    if name == "TimeLLM":
        options["checkpoint"] = str(request.getfixturevalue("gpt2_checkpoint"))
    spec = getattr(neural, name)(
        context=14,
        hidden_size=16,
        batch_size=32,
        max_updates=100,
        device="cpu",
        learning_rate=0.003,
        seed=82,
        **options,
    )
    assert forecast_error(panel, spec) < baseline
