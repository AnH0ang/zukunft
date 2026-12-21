"""Check loss and normalization tensors independently of neural network training."""

from pathlib import Path

import polars as pl
import pytest

torch = pytest.importorskip("torch")

from zukunft.models.neural.losses import location_scale, normalize, training_loss  # noqa: E402

DATA = Path(__file__).with_name("data")


@pytest.mark.parametrize(
    "row",
    pl.read_parquet(DATA / "neural_scalers.parquet").to_dicts(),
    ids=lambda r: r["name"] + ("_masked" if r["masked"] else ""),
)
def test_temporal_normalization(row: dict) -> None:
    method = {"std": "standard", "identity": None}.get(row["name"], row["name"])
    x = torch.tensor(row["past"])
    mask = torch.tensor(row["mask"]) if row["masked"] else None
    center, scale = location_scale(x, method, mask)
    result = normalize(x, center, scale, method)
    torch.testing.assert_close(result, torch.tensor(row["expected"]), rtol=1e-6, atol=0)


@pytest.mark.parametrize(
    "row",
    pl.read_parquet(DATA / "neural_losses.parquet").to_dicts(),
    ids=lambda r: r["name"] + ("_masked" if r["masked"] else ""),
)
def test_neural_objective(row: dict) -> None:
    forecast = torch.tensor(row["forecast"], requires_grad=True)
    mask = torch.tensor(row["mask"]) if row["masked"] else None
    result = training_loss(
        row["name"],
        forecast,
        torch.tensor(row["y"]),
        torch.tensor(row["past"]),
        torch.tensor(row["levels"]),
        mask,
    )
    torch.testing.assert_close(result, torch.tensor(row["expected"]), rtol=1e-6, atol=0)
    result.backward()
    assert torch.isfinite(forecast.grad).all()
    if mask is not None:
        assert not forecast.grad[mask == 0].any()
