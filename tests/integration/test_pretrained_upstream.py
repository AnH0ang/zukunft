"""Numerical parity against the optional packages using local miniature checkpoints."""

from copy import replace

import numpy as np
import polars as pl
import pytest

import zukunft as zk

torch = pytest.importorskip("torch")
QS = [0.1, 0.5, 0.9]


@pytest.fixture(autouse=True)
def checkpoint_seed():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        yield


@pytest.fixture
def series():
    data = pl.DataFrame(
        {
            "id": ["A"] * 10,
            "t": range(10),
            "y": range(10),
            "plan": range(10, 20),
            "visits": range(20, 30),
        }
    )
    return zk.Panel(
        data, keys="id", time="t", target="y", freq="1i", known="plan", observed="visits"
    ).as_of(7)


def assert_predictions(actual, point, quantiles):
    assert actual["t"].to_list() == [8, 9]
    assert actual["pred"].is_finite().all()
    np.testing.assert_allclose(actual["pred"], np.asarray(point).reshape(-1), rtol=1e-5, atol=1e-6)
    assert np.isfinite(quantiles).all()
    np.testing.assert_allclose(
        actual.select("q0.1", "q0.5", "q0.9"),
        np.asarray(quantiles).reshape(2, 3),
        rtol=1e-5,
        atol=1e-6,
    )


@pytest.fixture
def tiny_timesfm(monkeypatch, tmp_path):
    pytest.importorskip("jax")
    pytest.importorskip("sklearn")
    timesfm = pytest.importorskip("timesfm")
    from timesfm.timesfm_2p5.timesfm_2p5_torch import TimesFM_2p5_200M_torch_module as Module

    config = Module.config
    layers = config.stacked_transformers
    tiny = replace(
        config,
        tokenizer=replace(config.tokenizer, output_dims=16, hidden_dims=16),
        stacked_transformers=replace(
            layers,
            num_layers=1,
            transformer=replace(layers.transformer, model_dims=16, hidden_dims=16, num_heads=2),
        ),
        output_projection_point=replace(
            config.output_projection_point, input_dims=16, hidden_dims=16
        ),
        output_projection_quantiles=replace(
            config.output_projection_quantiles, input_dims=16, hidden_dims=16
        ),
    )
    monkeypatch.setattr(Module, "config", tiny)
    native = timesfm.TimesFM_2p5_200M_torch(torch_compile=False)
    native.model.eval()
    native.save_pretrained(tmp_path)
    native.compile(
        timesfm.ForecastConfig(
            max_context=8,
            max_horizon=2,
            return_backcast=True,
            normalize_inputs=True,
            use_continuous_quantile_head=True,
            fix_quantile_crossing=True,
        )
    )
    return native, zk.models.TimesFM(tmp_path, context=8)


def test_timesfm_with_covariates(series, tiny_timesfm):
    native, model = tiny_timesfm
    point, quantiles = native.forecast_with_covariates(
        inputs=[np.arange(8, dtype=np.float32)],
        dynamic_numerical_covariates={"plan": [list(range(10, 20))]},
    )

    pred = model.fit(series, 2).predict(series, 2, QS)

    assert_predictions(pred, point, np.asarray(quantiles)[..., [1, 5, 9]])


@pytest.fixture
def tiny_chronos2(tmp_path):
    chronos = pytest.importorskip("chronos")
    config_module = pytest.importorskip("chronos.chronos2.config")
    from chronos.chronos2.model import Chronos2Model

    config = config_module.Chronos2CoreConfig(
        d_model=16,
        d_ff=32,
        d_kv=8,
        num_layers=1,
        num_heads=2,
        chronos_pipeline_class="Chronos2Pipeline",
        chronos_config={
            "context_length": 8,
            "input_patch_size": 2,
            "input_patch_stride": 2,
            "output_patch_size": 2,
            "use_reg_token": True,
            "quantiles": [q / 10 for q in range(1, 10)],
        },
    )
    Chronos2Model(config).save_pretrained(tmp_path)
    native = chronos.BaseChronosPipeline.from_pretrained(tmp_path)
    return native, zk.models.Chronos(tmp_path, context=8)


def test_chronos2_renamed_checkpoint(series, tiny_chronos2):
    native, model = tiny_chronos2
    inputs = [
        {
            "target": np.arange(8, dtype=np.float32),
            "past_covariates": {"plan": np.arange(10, 18), "visits": np.arange(20, 28)},
            "future_covariates": {"plan": np.arange(18, 20)},
        }
    ]
    quantiles, point = native.predict_quantiles(inputs, prediction_length=2, quantile_levels=QS)

    pred = model.fit(series, 2).predict(series, 2, QS)

    assert_predictions(pred, point[0].numpy(), quantiles[0].numpy())


@pytest.fixture
def tiny_chronos_bolt(tmp_path):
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
            "quantiles": QS,
        },
    )
    ChronosBoltModelForForecasting(config).save_pretrained(tmp_path)
    native = chronos.BaseChronosPipeline.from_pretrained(tmp_path)
    return native, zk.models.Chronos(tmp_path, context=8)


def test_chronos_bolt(series, tiny_chronos_bolt):
    native, model = tiny_chronos_bolt
    quantiles, point = native.predict_quantiles(
        [torch.arange(8, dtype=torch.float)], prediction_length=2, quantile_levels=QS
    )

    pred = model.fit(series, 2).predict(series, 2, QS)

    assert_predictions(pred, point.numpy(), quantiles.numpy())
