"""NeuralForecast parity at fixed weights and sampled training windows."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

import zukunft as zk
from zukunft.models import neural

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
serialization = pytest.importorskip("flax.serialization")
pytest.importorskip("optax")

DATA = Path(__file__).parent / "data"
CASES = {row["name"]: row for row in pl.read_parquet(DATA / "neural_windows.parquet").to_dicts()}
# Seed 23 weights of the original CPU networks, converted to Flax kernel
# layouts. Different backends do not initialize the same weights from a seed.
WEIGHTS = serialization.msgpack_restore((DATA / "neural_weights.msgpack").read_bytes())


def reference_model(name):
    kw = (
        dict(n_layers=2, n_heads=4, linear_hidden_size=32, patch_len=4, stride=2)
        if name == "PatchTST"
        else {}
    )
    return getattr(neural, name)(
        context=12,
        hidden_size=16,
        max_updates=5,
        batch_size=5,
        series_batch_size=3,
        seed=23,
        device="cpu",
        **kw,
    )


@pytest.fixture(params=CASES)
def pair(request):
    return reference_model(request.param), CASES[request.param]


def test_fixed_forward(pair):
    from zukunft.models.neural.base import NetworkShape

    spec, expected = pair
    recurrent = isinstance(spec, neural.DeepAR)
    network = spec.build_network(NetworkShape(12, 4, 3 if recurrent else 1, 1, (0, 0, 0)))
    x = jnp.asarray(expected["past"])[:, None]
    mask = jnp.asarray(expected["mask"])[:, None]
    shapes = jax.eval_shape(network.init, jax.random.key(spec.seed), x, mask)
    # Flax adds the input and recurrent LSTM biases into one vector per gate.
    merged = 2 * 4 * spec.hidden_size if isinstance(spec, (neural.DeepAR, neural.TFT)) else 0
    assert sum(p.size for p in jax.tree.leaves(shapes["params"])) == expected["n_params"] - merged
    raw = network.apply(WEIGHTS[expected["name"]], x, mask)
    values = raw[:, 0, 0] if recurrent else raw[:, 0, :, 0]
    np.testing.assert_allclose(values, expected["raw"], atol=1e-6, rtol=1e-6)


def reference_batches(spec, expected):
    """Select the recorded windows from the eligible starts, independent of RNG order."""
    from zukunft.models.neural.windows import collect_series, draw_windows, prepare_frames

    p = zk.Panel(
        pl.DataFrame(expected["train"]), keys="unique_id", time="ds", target="y", freq="1i"
    )
    frame, cols = prepare_frames(spec, p, 4, True)
    series = collect_series(frame, p, cols, {}, 4)
    h = 1 if isinstance(spec, neural.DeepAR) else 4
    # Each series ends at the cutoff and has at least 12 observations. All
    # starts with a nonempty history and a nonempty horizon are eligible.
    lengths = series[:, :, 1].sum(axis=1).astype(int)
    count = np.minimum(lengths - 1, lengths.max() - 12).sum()
    batch = draw_windows(series, 12, h, count, (), np.random.default_rng(spec.seed))
    lookup = {tuple(past): i for i, past in enumerate(batch[0][:, 0])}
    for values in expected["values"]:
        rows = [lookup[tuple(past)] for past in values]
        yield tuple(jnp.asarray(column[rows]) for column in batch)


def test_sampled_windows(pair):
    from zukunft.models.neural.losses import location_scale, normalize

    spec, expected = pair
    for i, (x, _, _, mask, _) in enumerate(reference_batches(spec, expected)):
        np.testing.assert_array_equal(x[:, 0], expected["values"][i])
        np.testing.assert_array_equal(mask[:, 0], expected["availability"][i])
        center, scale = location_scale(x, spec.scaler, mask)
        windows = normalize(x, center, scale, spec.scaler)
        np.testing.assert_allclose(windows[:, 0], expected["windows"][i], atol=5e-6, rtol=1e-6)


@pytest.mark.parametrize("name", ["MLP", "NBEATS", "NHITS"])
def test_sampled_training(name, monkeypatch):
    """Replay the upstream optimizer steps for architectures without random dropout."""
    from zukunft.models.neural import training

    expected = CASES[name]
    spec = reference_model(name)
    batches = list(reference_batches(spec, expected))
    monkeypatch.setattr(training, "training_batches", lambda *args: iter(batches))
    monkeypatch.setattr(
        training.ForecastModule,
        "init",
        lambda *args: {"params": {"net": WEIGHTS[name]["params"]}},
    )
    df = pl.DataFrame(expected["train"])
    future = df.group_by("unique_id").agg(pl.col("ds").max() + pl.int_ranges(1, 5)).explode("ds")
    p = zk.Panel(
        pl.concat([df, future], how="diagonal_relaxed"),
        keys="unique_id",
        time="ds",
        target="y",
        freq="1i",
    )
    fitted = spec.fit(p, 4)
    pred = fitted.predict(p, 4).sort("unique_id", "ds")
    np.testing.assert_allclose(pred["pred"], expected["forecast"], atol=1e-5, rtol=1e-5)
