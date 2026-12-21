"""Adapter tests without downloading weights."""

import pickle
import sys
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

import zukunft as zk
from zukunft.models import pretrained as p
from zukunft.models.pretrained.outputs import prediction_frame


def panel():
    return zk.Panel(
        pl.DataFrame(
            {
                "id": ["B"] * 10 + ["A"] * 10,
                "day": list(range(10)) * 2,
                "y": list(range(10)) * 2,
            }
        ),
        keys="id",
        target="y",
        freq="1i",
        time="day",
    ).as_of(7)


def test_interpolation_and_limits():
    values = prediction_frame([9], [[1, 5, 9]], [0.1, 0.5, 0.9], [0.25, 0.5, 0.75])
    np.testing.assert_allclose(values.row(0), [9, 2.5, 5, 7.5])
    with pytest.raises(ValueError, match="outside checkpoint"):
        prediction_frame([9], [[1, 5, 9]], [0.1, 0.5, 0.9], [0.95])


@pytest.fixture
def timesfm_checkpoint(monkeypatch):
    pytest.importorskip("torch")
    horizons = []

    class Checkpoint:
        @classmethod
        def from_pretrained(cls, checkpoint, *, revision, torch_compile):
            assert (checkpoint, revision, torch_compile) == ("local", "pinned", False)
            return cls()

        def compile(self, config):
            horizons.append(config.max_horizon)
            self.forecast_config = config

        def forecast(self, inputs, horizon):
            assert horizon <= self.forecast_config.max_horizon
            np.testing.assert_equal(inputs, [np.array([5, 6, 7])] * 2)
            return np.ones((2, horizon)), np.zeros((2, horizon, 10))

    backend = SimpleNamespace(TimesFM_2p5_200M_torch=Checkpoint, ForecastConfig=SimpleNamespace)
    monkeypatch.setitem(sys.modules, "timesfm", backend)
    return p.TimesFM("local", context=3, revision="pinned"), horizons


def test_timesfm_compiled_horizon_is_per_fit(timesfm_checkpoint):
    spec, horizons = timesfm_checkpoint
    data = panel()
    short = spec.fit(data, 1)
    long = spec.fit(data, 2)
    assert horizons == [1, 2]
    assert long.predict(data, 1).height == 2
    assert short.predict(data, 2).height == 4
    assert short.predict(data, 1).height == 2
    assert horizons == [1, 2, 2]


def test_saved_forecaster_reloads_checkpoint_on_prediction(timesfm_checkpoint):
    spec, horizons = timesfm_checkpoint
    fitted = zk.Forecaster({"timesfm": spec}).fit(panel(), 2)
    restored = pickle.loads(pickle.dumps(fitted))
    assert restored.report()["revision"].unique().to_list() == ["pinned"]
    assert horizons == [2]
    assert restored.predict()["pred"].to_list() == [1.0] * 4
    assert horizons == [2, 2]


def test_chronos_bolt_local_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    hf = pytest.importorskip("transformers")
    chronos = pytest.importorskip("chronos")
    from chronos.chronos_bolt import ChronosBoltModelForForecasting

    config = hf.T5Config(
        d_model=16,
        d_ff=32,
        num_layers=1,
        num_decoder_layers=1,
        num_heads=2,
        d_kv=8,
        decoder_start_token_id=0,
        chronos_pipeline_class="ChronosBoltPipeline",
        chronos_config={
            "context_length": 8,
            "prediction_length": 4,
            "input_patch_size": 2,
            "input_patch_stride": 2,
            "quantiles": [0.1, 0.5, 0.9],
        },
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        ChronosBoltModelForForecasting(config).save_pretrained(tmp_path)
    spec = p.Chronos(tmp_path, context=8)
    payload = spec.fit(panel(), 2, [0.1, 0.5, 0.9])
    pred = payload.predict(panel(), 2, [0.1, 0.5, 0.9])
    pipeline = chronos.BaseChronosPipeline.from_pretrained(tmp_path)
    expected, point = pipeline.predict_quantiles(
        [torch.arange(8, dtype=torch.float)] * 2,
        prediction_length=2,
        quantile_levels=[0.1, 0.5, 0.9],
    )
    np.testing.assert_allclose(pred["pred"].to_numpy(), point.numpy().reshape(-1), rtol=1e-5)
    np.testing.assert_allclose(
        pred.select("q0.1", "q0.5", "q0.9").to_numpy(), expected.numpy().reshape(-1, 3), rtol=1e-5
    )
    with pytest.raises(ValueError, match="forecast length"):
        payload.predict(panel(), 3)


def test_checkpoint_options():
    with pytest.raises(ValueError, match="checkpoint"):
        p.Chronos("")
    with pytest.raises(ValueError, match="context"):
        p.TimesFM("local", context=0)


@pytest.mark.parametrize("name", p.__all__)
def test_missing_optional_backend(monkeypatch, name):
    def missing(module):
        raise ImportError(module)

    spec = getattr(p, name)("local")
    monkeypatch.setattr(sys.modules[type(spec).__module__], "import_module", missing)
    with pytest.raises(ImportError, match=rf"zukunft\[{name.lower()}\]"):
        spec.fit(panel(), 2)
