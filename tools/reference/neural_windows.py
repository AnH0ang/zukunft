"""Generate deterministic window, forward-pass and short fit checks with NeuralForecast."""

from __future__ import annotations

import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import polars as pl
import torch
from neuralforecast import NeuralForecast, models

if __package__:
    from .neural_fixture import fixture_stem
else:
    from neural_fixture import fixture_stem

DATA = Path(__file__).resolve().parents[2] / "tests/reference/data"

CONFIG = {
    "MLP": dict(hidden_size=16, num_lr_decays=1, scaler_type="standard"),
    "TiDE": dict(hidden_size=16, num_lr_decays=1, scaler_type="standard"),
    "DeepAR": dict(lstm_hidden_size=16, scaler_type="standard"),
    "NHITS": {"mlp_units": [[16, 16]] * 3},
    "NBEATS": {"mlp_units": [[16, 16]] * 3},
    "PatchTST": dict(
        hidden_size=16,
        encoder_layers=2,
        n_heads=4,
        linear_hidden_size=32,
        patch_len=4,
        stride=2,
        num_lr_decays=1,
    ),
    "TFT": dict(hidden_size=16, num_lr_decays=1),
}


def generate() -> dict:
    torch.set_num_threads(1)
    rng = np.random.default_rng(42)
    pulse = torch.tensor(rng.normal(size=(5, 12, 1)), dtype=torch.float32)
    mask = torch.ones_like(pulse)
    mask[0, :3] = 0
    pulse *= mask
    train = pl.DataFrame(
        [
            (str(i), j, float(2 * i + np.sin(j * 0.7) + rng.normal(scale=0.5)))
            for i in range(8)
            for j in range(16 + 2 * i)
        ],
        orient="row",
        schema=["unique_id", "ds", "y"],
    )
    out: dict = dict(
        torch=str(torch.__version__),
        neuralforecast=version("neuralforecast"),
        train=train.to_dict(as_series=False),
        past=pulse.squeeze(-1).tolist(),
        mask=mask.squeeze(-1).tolist(),
        networks={},
    )
    for name, cfg in CONFIG.items():
        values, availability = [], []

        class Capture:
            def _normalization(self, windows, y_idx):
                if self.training:
                    data = windows["temporal"]
                    mask_idx = windows["temporal_cols"].get_loc("available_mask")
                    values.append(data[:, :12, y_idx, 0].tolist())
                    availability.append(data[:, :12, mask_idx, 0].tolist())
                return super()._normalization(windows, y_idx)

        # Preserve the upstream name, which determines the forecast column.
        network = type(name, (Capture, getattr(models, name)), {})
        m = network(
            h=4,
            # Recurrent models add an extra time step for the shifted input.
            input_size=11 if name == "DeepAR" else 12,
            batch_size=3,
            windows_batch_size=5,
            random_seed=23,
            max_steps=5,
            accelerator="cpu",
            devices=1,
            logger=False,
            enable_model_summary=False,
            enable_progress_bar=False,
            **cfg,
        )
        with torch.no_grad():
            raw = m.eval()(
                dict(
                    insample_y=pulse,
                    insample_mask=mask,
                    futr_exog=None,
                    hist_exog=None,
                    stat_exog=None,
                )
            )
        windows = []

        def record(module, args):
            if module.training:
                windows.append(args[0]["insample_y"].squeeze(-1).tolist())

        m.train()
        m.register_forward_pre_hook(record)
        nf = NeuralForecast(models=[m], freq=1)
        nf.fit(df=train)
        result = nf.predict().sort(["unique_id", "ds"])
        out["networks"][name] = dict(
            n_params=sum(p.numel() for p in m.parameters() if p.requires_grad),
            # The recurrent head produces one conditional distribution at
            # each input time. Its last triple starts autoregressive decoding.
            raw=raw[:, -1].tolist() if name == "DeepAR" else raw.reshape(5, 4).tolist(),
            values=values,
            availability=availability,
            windows=windows,
            losses=[float(v) for _, v in nf.models[0].train_trajectories],
            forecast=result[name].to_list(),
        )
    return out


def write(data: dict) -> None:
    stem = fixture_stem()
    networks = data["networks"]
    common = {k: data[k] for k in ("past", "mask", "train")}
    pl.DataFrame([dict(name=k, **common, **v) for k, v in networks.items()]).write_parquet(
        DATA / f"{stem}.parquet"
    )
    meta = dict(
        torch=data["torch"],
        neuralforecast=data["neuralforecast"],
        seed=23,
        input_seed=42,
        context=12,
        h=4,
        max_updates=5,
        series_batch_size=3,
        batch_size=5,
    )
    (DATA / f"{stem}_manifest.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    write(generate())
