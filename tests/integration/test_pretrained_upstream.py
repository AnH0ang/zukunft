"""Compare the adapters to local miniature TimesFM and Chronos checkpoints."""

from copy import replace

import numpy as np
import polars as pl
import pytest

import zukunft as zk
from zukunft.models.pretrained import Chronos, TimesFM

torch = pytest.importorskip("torch")

LEVELS = [0.1, 0.5, 0.9]
DECILES = [q / 10 for q in range(1, 10)]


@pytest.fixture(autouse=True)
def checkpoint_seed():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        yield


@pytest.fixture
def series():
    data = pl.DataFrame(
        {"id": "A", "t": range(10), "y": range(10), "plan": range(10, 20), "visits": range(20, 30)}
    )
    panel = zk.Panel(
        data, keys="id", time="t", target="y", freq="1i", known="plan", observed="visits"
    )
    return panel.as_of(7)


def assert_forecast(actual, point, quantiles):
    assert actual.select("id", "t").rows() == [("A", 8), ("A", 9)]
    expected = np.column_stack((np.asarray(point).ravel(), np.asarray(quantiles).reshape(2, 3)))
    values = actual.select("pred", "q0.1", "q0.5", "q0.9").to_numpy()

    assert np.isfinite(values).all()
    np.testing.assert_allclose(values, expected, rtol=1e-5, atol=1e-6)


@pytest.fixture
def timesfm_checkpoint(monkeypatch, tmp_path):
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
    return native


def test_timesfm_known_covariates(timesfm_checkpoint, series, tmp_path):
    point, quantiles = timesfm_checkpoint.forecast_with_covariates(
        inputs=[np.arange(8, dtype=np.float32)],
        dynamic_numerical_covariates={"plan": [list(range(10, 20))]},
    )
    fitted = TimesFM(tmp_path, context=8).fit(series, h=2)

    # TimesFM puts its point forecast before the nine deciles.
    assert_forecast(fitted.predict(series, 2, LEVELS), point, np.asarray(quantiles)[..., [1, 5, 9]])


@pytest.fixture
def chronos2_checkpoint(tmp_path):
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
            "quantiles": DECILES,
        },
    )
    Chronos2Model(config).save_pretrained(tmp_path)
    return chronos.BaseChronosPipeline.from_pretrained(tmp_path)


def test_renamed_chronos2_checkpoint_uses_past_and_future_covariates(
    chronos2_checkpoint, series, tmp_path
):
    inputs = {
        "target": np.arange(8, dtype=np.float32),
        "past_covariates": {"plan": np.arange(10, 18), "visits": np.arange(20, 28)},
        "future_covariates": {"plan": np.arange(18, 20)},
    }
    quantiles, point = chronos2_checkpoint.predict_quantiles(
        [inputs], prediction_length=2, quantile_levels=LEVELS
    )
    fitted = Chronos(tmp_path, context=8).fit(series, h=2)

    assert_forecast(fitted.predict(series, 2, LEVELS), point[0].numpy(), quantiles[0].numpy())


@pytest.fixture
def bolt_checkpoint(tmp_path):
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
            "quantiles": LEVELS,
        },
    )
    ChronosBoltModelForForecasting(config).save_pretrained(tmp_path)
    return chronos.BaseChronosPipeline.from_pretrained(tmp_path)


def test_chronos_bolt_only_uses_target(bolt_checkpoint, series, tmp_path):
    quantiles, point = bolt_checkpoint.predict_quantiles(
        [torch.arange(8, dtype=torch.float)], prediction_length=2, quantile_levels=LEVELS
    )
    fitted = Chronos(tmp_path, context=8).fit(series, h=2)

    assert_forecast(fitted.predict(series, 2, LEVELS), point.numpy(), quantiles.numpy())
