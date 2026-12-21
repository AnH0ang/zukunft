"""Check loss and normalization tensors independently of neural network training."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
pytest.importorskip("optax")

from zukunft.models.neural.losses import location_scale, normalize, training_loss  # noqa: E402

DATA = Path(__file__).with_name("data")


@pytest.mark.parametrize(
    "row",
    pl.read_parquet(DATA / "neural_scalers.parquet").to_dicts(),
    ids=lambda r: r["name"] + ("_masked" if r["masked"] else ""),
)
def test_temporal_normalization(row: dict) -> None:
    method = {"std": "standard", "identity": None}.get(row["name"], row["name"])
    x = jnp.asarray(row["past"])
    mask = jnp.asarray(row["mask"]) if row["masked"] else None
    center, scale = location_scale(x, method, mask)
    result = normalize(x, center, scale, method)
    np.testing.assert_allclose(result, jnp.asarray(row["expected"]), rtol=1e-6, atol=0)


@pytest.mark.parametrize(
    "row",
    pl.read_parquet(DATA / "neural_losses.parquet").to_dicts(),
    ids=lambda r: r["name"] + ("_masked" if r["masked"] else ""),
)
def test_neural_objective(row: dict) -> None:
    forecast = jnp.asarray(row["forecast"])
    mask = jnp.asarray(row["mask"]) if row["masked"] else None
    result, grad = jax.value_and_grad(
        lambda f: training_loss(
            row["name"],
            f,
            jnp.asarray(row["y"]),
            jnp.asarray(row["past"]),
            jnp.asarray(row["levels"]),
            mask,
        )
    )(forecast)
    np.testing.assert_allclose(result, jnp.asarray(row["expected"]), rtol=1e-6, atol=0)
    assert jnp.isfinite(grad).all()
    if mask is not None:
        assert not grad[mask == 0].any()


@pytest.mark.parametrize("loss", ["mae", "rmse", "mape", "smape", "mase"])
def test_exact_fit_has_zero_gradient(loss):
    y = jnp.ones((2, 1, 3))
    mask = jnp.ones_like(y).at[0].set(0)
    value, grad = jax.value_and_grad(training_loss, argnums=1)(
        loss, y[..., None], y, y, jnp.asarray([0.5]), mask
    )
    assert value == 0
    np.testing.assert_array_equal(grad, 0)
