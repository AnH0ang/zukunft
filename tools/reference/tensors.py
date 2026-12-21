"""NeuralForecast loss and temporal scaler outputs on fixed, masked tensors."""

from importlib.metadata import version
from pathlib import Path

import polars as pl
import torch
from neuralforecast.common import _scalers
from neuralforecast.losses import pytorch as losses

DATA = Path(__file__).resolve().parents[2] / "tests/reference/data"
SEED = 82


def main() -> None:
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(SEED)
    past = torch.tensor(
        [
            [[7.0, 7.0, 7.0, 7.0, 7.0], [-1.0, 2.0, 3.0, 5.0, 9.0]],
            [[3.0, 1.0, 1.0, 1.0, 1.0], [2.0, 2.0, 5.0, 6.0, 8.0]],
        ]
    )
    mask = torch.ones_like(past)
    mask[0, 1, :2] = 0
    mask[1, 1, :] = 0
    rows = []
    for name in ("std", "robust", "invariant", "minmax", "minmax1", "identity"):
        for masked in (False, True):
            args = getattr(_scalers, f"{name}_statistics")(
                past, mask if masked else torch.ones_like(past)
            )
            expected = getattr(_scalers, f"{name}_scaler")(past, *args)
            rows.append(
                dict(
                    name=name,
                    masked=masked,
                    past=past.tolist(),
                    mask=mask.tolist(),
                    expected=expected.tolist(),
                )
            )
    pl.DataFrame(rows).write_parquet(DATA / "neural_scalers.parquet")

    y = torch.randint(0, 7, (2, 2, 4), generator=rng).float()
    mask = torch.ones_like(y)
    mask[0, 0, 1:] = 0
    mask[1, 1, :] = 0
    levels = [0.1, 0.5, 0.9]
    x = torch.rand((*y.shape, 9), generator=rng) * 5 + 0.1
    f = x.transpose(1, 2)
    a, b, c = f[..., 0], f[..., 1], f[..., 2]
    w, mu, sigma = f[..., :3].softmax(-1), f[..., 3:6], f[..., 6:]
    points = {
        "mae": losses.MAE(),
        "mse": losses.MSE(),
        "rmse": losses.RMSE(),
        "mape": losses.MAPE(),
        "smape": losses.SMAPE(),
        "mase": losses.MASE(1),
        "huber": losses.HuberLoss(),
        "tukey": losses.TukeyLoss(),
    }
    quantiles = {
        "quantile": losses.MQLoss(quantiles=levels),
        "huber_quantile": losses.HuberMQLoss(quantiles=levels),
    }
    distributions = {
        "normal": (2, losses.DistributionLoss("Normal"), (a, b)),
        "student_t": (3, losses.DistributionLoss("StudentT"), (c, a, b)),
        "negative_binomial": (2, losses.DistributionLoss("NegativeBinomial"), (b, a / (a + b))),
        "poisson": (1, losses.DistributionLoss("Poisson"), (a,)),
        "tweedie": (1, losses.DistributionLoss("Tweedie", rho=1.5), (a.log(), 1.5)),
        "gmm": (9, losses.GMM(3, weighted=True), (mu, sigma, w)),
        "pmm": (6, losses.PMM(3, weighted=True), (mu, w)),
        "nbmm": (9, losses.NBMM(3, weighted=True), (sigma, mu / (mu + sigma), w)),
    }
    rows = []
    for masked in (False, True):
        inputs = dict(
            y=y.transpose(1, 2), mask=(mask if masked else torch.ones_like(y)).transpose(1, 2)
        )
        for name, loss in {**points, **quantiles}.items():
            d = 3 if name in quantiles else 1
            expected = loss(
                y_hat=f[..., :d] if d > 1 else a, y_insample=past.transpose(1, 2), **inputs
            )
            rows.append((name, masked, d, expected.item()))
        for name, (d, loss, args) in distributions.items():
            rows.append((name, masked, d, loss(distr_args=args, **inputs).item()))
    pl.DataFrame(
        [
            dict(
                name=name,
                masked=m,
                past=past.tolist(),
                y=y.tolist(),
                mask=mask.tolist(),
                forecast=x[..., :d].tolist(),
                levels=levels,
                expected=value,
                seed=SEED,
                torch=version("torch"),
                neuralforecast=version("neuralforecast"),
            )
            for name, m, d, value in rows
        ]
    ).write_parquet(DATA / "neural_losses.parquet")


if __name__ == "__main__":
    main()
