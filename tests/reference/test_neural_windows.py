"""NeuralForecast parity for independent initialization and sampled training windows."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

import zukunft as zk
from tools.reference.neural_fixture import fixture_stem
from zukunft.models import neural

torch = pytest.importorskip("torch")
pytest.importorskip("lightning")

CASES = {
    row["name"]: row
    for row in pl.read_parquet(
        Path(__file__).parent / "data" / f"{fixture_stem()}.parquet"
    ).to_dicts()
}


@pytest.fixture(params=CASES)
def pair(request):
    name = request.param
    kw = (
        dict(n_layers=2, n_heads=4, linear_hidden_size=32, patch_len=4, stride=2)
        if name == "PatchTST"
        else {}
    )
    model = getattr(neural, name)(
        context=12,
        hidden_size=16,
        max_updates=5,
        batch_size=5,
        series_batch_size=3,
        seed=23,
        device="cpu",
        **kw,
    )
    return model, CASES[name]


def test_fixed_forward(pair):
    from zukunft.models.neural.base import NetworkShape

    spec, expected = pair
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(spec.seed)
        recurrent = isinstance(spec, neural.DeepAR)
        network = spec.build_network(
            NetworkShape(12, 4, 3 if recurrent else 1, 1, (0, 0, 0))
        ).eval()
        assert (
            sum(p.numel() for p in network.parameters() if p.requires_grad) == expected["n_params"]
        )
        x = torch.tensor(expected["past"])[:, None]
        mask = torch.tensor(expected["mask"])[:, None]
        raw = network(x, mask)
    values = raw[:, 0, 0] if recurrent else raw[:, 0, :, 0]
    np.testing.assert_allclose(values, expected["raw"], atol=1e-6, rtol=1e-6)


def test_sampled_training(pair):
    spec, expected = pair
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


def test_sampled_windows(pair):
    from zukunft.models.neural.module import ForecastModule
    from zukunft.models.neural.windows import collect_series, prepare_frames

    spec, expected = pair
    p = zk.Panel(
        pl.DataFrame(expected["train"]), keys="unique_id", time="ds", target="y", freq="1i"
    )
    frame, cols = prepare_frames(spec, p, 4, True)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(spec.seed)
        module = ForecastModule(spec, 12, 4, 1, 0, ())
        draws = []

        def capture(_, args):
            draws.append((args[0][:, 0].tolist(), args[3][:, 0].tolist()))

        module.register_forward_pre_hook(capture)
        windows = []
        module.net.register_forward_pre_hook(
            lambda _, x: windows.append(x[0].detach()[:, 0].tolist())
        )
        loader = torch.utils.data.DataLoader(
            collect_series(frame, p, cols, {}, 4), batch_size=spec.series_batch_size, shuffle=True
        )
        module.on_fit_start()
        settings = module.configure_optimizers()
        optimizer = settings["optimizer"] if isinstance(settings, dict) else settings
        losses = []
        while len(losses) < spec.max_updates:
            for i, batch in enumerate(loader):
                optimizer.zero_grad()
                loss = module.training_step(batch, i)
                losses.append(loss.item())
                loss.backward()
                optimizer.step()
                if isinstance(settings, dict):
                    settings["lr_scheduler"]["scheduler"].step()
                if len(losses) == spec.max_updates:
                    break
    values, masks = zip(*draws)
    np.testing.assert_array_equal(values, expected["values"])
    np.testing.assert_array_equal(masks, expected["availability"])
    np.testing.assert_allclose(windows, expected["windows"], atol=0, rtol=1e-6)
    np.testing.assert_allclose(losses, expected["losses"], atol=0, rtol=1e-6)
