"""Numerical parity against the optional packages using local miniature checkpoints."""

import json
import shutil
from dataclasses import replace

import numpy as np
import polars as pl
import pytest

import zukunft as zk

torch = pytest.importorskip("torch")
QS = [0.1, 0.5, 0.9]


@pytest.fixture
def series():
    data = pl.DataFrame(
        {
            "id": ["A"] * 10,
            "t": list(range(10)),
            "y": list(range(10)),
            "plan": list(range(10, 20)),
            "visits": list(range(20, 30)),
        }
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        yield zk.Panel(
            data, keys="id", time="t", target="y", freq="1i", known="plan", observed="visits"
        ).as_of(7)


def _check(actual, point, quantiles=None):
    assert actual["t"].to_list() == [8, 9]
    assert actual["pred"].is_finite().all()
    np.testing.assert_allclose(actual["pred"], np.asarray(point).reshape(-1), rtol=1e-5, atol=1e-6)
    if quantiles is not None:
        assert np.isfinite(quantiles).all()
        np.testing.assert_allclose(
            actual.select("q0.1", "q0.5", "q0.9"),
            np.asarray(quantiles).reshape(2, 3),
            rtol=1e-5,
            atol=1e-6,
        )


def _cached(spec, repo_id, tmp_path, monkeypatch):
    """Make an offline Hugging Face snapshot with only the requested revision."""
    from huggingface_hub import constants

    cache = tmp_path / "hub"
    revision = "a" * 40
    snapshot = cache / ("models--" + repo_id.replace("/", "--")) / "snapshots" / revision
    snapshot.mkdir(parents=True)
    for path in tmp_path.iterdir():
        if path.is_file():
            shutil.copyfile(path, snapshot / path.name)
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(cache))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    return spec.replace(checkpoint=repo_id, revision=revision)


def test_tirex(series, tmp_path, monkeypatch):
    tirex = pytest.importorskip("tirex")
    args = {
        "train_ctx_len": 8,
        "model_config": {
            "input_patch_size": 2,
            "output_patch_size": 2,
            "quantiles": QS,
            "input_ff_dim": 16,
            "block_kwargs": {"embedding_dim": 16, "num_blocks": 1, "num_heads": 2},
        },
    }
    native = tirex.TiRexZero(backend="torch", **args)
    for param in native.parameters():
        torch.nn.init.uniform_(param, -0.1, 0.1)
    torch.save(
        {"hyper_parameters": args, "state_dict": native.state_dict()}, tmp_path / "model.ckpt"
    )
    quantiles, point = native.forecast(
        context=torch.arange(8).float(), prediction_length=2, output_type="numpy"
    )
    spec = zk.models.TiRex(tmp_path, context=8)
    assert spec.inputs(series) == ("y",)
    fitted = spec.fit(series, 2)
    _check(fitted.predict(series, 2, QS), point, quantiles)
    with pytest.raises(ValueError, match="forecast length"):
        fitted.predict(series, 3)
    cached = _cached(spec, "offline/TiRex", tmp_path, monkeypatch)
    _check(cached.fit(series, 2).predict(series, 2, QS), point, quantiles)
    with pytest.raises(FileNotFoundError, match="model.ckpt"):
        spec.replace(checkpoint=tmp_path / "hub").fit(series, 2)


def test_timesfm(monkeypatch, series, tmp_path):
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
            normalize_inputs=True,
            use_continuous_quantile_head=True,
            fix_quantile_crossing=True,
        )
    )
    point, quantiles = native.forecast(horizon=2, inputs=[np.arange(8, dtype=np.float32)])
    spec = zk.models.TimesFM(tmp_path, context=8)
    target_only = series.replace(known=())
    assert spec.inputs(target_only) == ("y",)
    _check(spec.fit(target_only, 2).predict(target_only, 2, QS), point, quantiles[..., [1, 5, 9]])
    if spec.capabilities.known:
        assert spec.inputs(series) == ("y", "plan")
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
        point, quantiles = native.forecast_with_covariates(
            inputs=[np.arange(8, dtype=np.float32)],
            dynamic_numerical_covariates={"plan": [list(range(10, 20))]},
        )
        _check(
            spec.fit(series, 2).predict(series, 2, QS), point, np.asarray(quantiles)[..., [1, 5, 9]]
        )


def test_ttm(series, tmp_path, monkeypatch):
    tsfm = pytest.importorskip("tsfm_public")
    config = tsfm.TinyTimeMixerConfig(
        context_length=8,
        patch_length=2,
        patch_stride=2,
        prediction_length=2,
        d_model=8,
        num_layers=1,
        decoder_num_layers=1,
    )
    native = tsfm.TinyTimeMixerForPrediction(config).eval()
    native.save_pretrained(tmp_path)
    with torch.inference_mode():
        point = native(
            past_values=torch.arange(8).float()[None, :, None]
        ).prediction_outputs.numpy()
    spec = zk.models.TTM(tmp_path, context=8)
    payload = spec.fit(series, 2)
    _check(payload.predict(series, 2), point)
    assert not spec.capabilities.quantiles
    with pytest.raises(ValueError, match="no native quantiles"):
        _cached(spec, "offline/TinyTimeMixer", tmp_path, monkeypatch).fit(series, 2, QS)
    with pytest.raises(ValueError, match="history rows"):
        spec.replace(context=4).fit(series, 2).predict(series, 2)
    with pytest.raises(ValueError, match="cover h"):
        payload.predict(series.extend(3), 3)


def test_flowstate(series, tmp_path):
    tsfm = pytest.importorskip("tsfm_public")
    config = tsfm.FlowStateConfig(
        context_length=8,
        prediction_length=2,
        embedding_feature_dim=16,
        encoder_num_layers=1,
        encoder_state_dim=16,
        encoder_num_hippo_blocks=2,
        decoder_patch_len=4,
        decoder_dim=8,
        quantiles=QS,
    )
    native = tsfm.FlowStateForPrediction(config).eval()
    native.save_pretrained(tmp_path)
    with torch.inference_mode():
        output = native(
            past_values=torch.arange(8).float()[None, :, None],
            prediction_length=2,
            return_dict=True,
        )
    spec = zk.models.FlowState(tmp_path, context=8)
    _check(
        spec.fit(series, 2).predict(series, 2, QS),
        output.prediction_outputs.numpy(),
        output.quantile_outputs.numpy().reshape(3, 2).T,
    )


@pytest.mark.parametrize("version", ["", "2"])
def test_moirai(series, tmp_path, version):
    module = pytest.importorskip("uni2ts.model.moirai" + version)
    args = dict(d_model=64, num_layers=1, max_seq_len=64, attn_dropout_p=0.0, dropout_p=0.0)
    if version == "2":
        native = module.Moirai2Module(**args, patch_size=2, d_ff=64, quantile_levels=tuple(QS))
        forecast = module.Moirai2Forecast
        opts = {}
    else:
        from uni2ts.distribution import StudentTOutput

        native = module.MoiraiModule(**args, patch_sizes=(2,), distr_output=StudentTOutput())
        forecast = module.MoiraiForecast
        opts = {"patch_size": 2, "num_samples": 128}
    native.save_pretrained(tmp_path)
    net = forecast(
        module=native,
        prediction_length=2,
        context_length=8,
        target_dim=1,
        feat_dynamic_real_dim=1,
        past_feat_dynamic_real_dim=1,
        **opts,
    ).eval()
    known = torch.arange(10, 20).float()[None, :, None]
    observed = torch.arange(20, 28).float()[None, :, None]
    y = torch.arange(8).float()[None, :, None]
    with torch.inference_mode():
        torch.manual_seed(42)
        out = (
            net(
                y,
                y.isfinite(),
                torch.zeros(1, 8, dtype=torch.bool),
                known,
                known.isfinite(),
                observed,
                observed.isfinite(),
            )
            .numpy()
            .reshape(-1, 2)
        )
    if version:
        point, quantiles = out[1], out.T
    else:
        point, quantiles = out.mean(0), np.quantile(out, QS, axis=0).T
    spec = zk.models.Moirai(tmp_path, context=8, seed=42)
    assert spec.inputs(series) == ("y", "plan", "visits")
    _check(spec.fit(series, 2).predict(series, 2, QS), point, quantiles)


def test_toto(series, tmp_path, monkeypatch):
    toto = pytest.importorskip("toto.model.toto")
    from safetensors.torch import save_file
    from toto.data.util.dataset import MaskedTimeseries
    from toto.inference.forecaster import TotoForecaster

    config = dict(
        patch_size=2,
        stride=2,
        embed_dim=32,
        num_layers=2,
        num_heads=2,
        mlp_hidden_dim=64,
        dropout=0.0,
        spacewise_every_n_layers=2,
        scaler_cls="<class 'model.scaler.StdMeanScaler'>",
        output_distribution_classes=["<class 'model.distribution.StudentTOutput'>"],
        use_memory_efficient_attention=False,
    )
    native = toto.Toto(**config)
    (tmp_path / "config.json").write_text(json.dumps(config))
    save_file(native.state_dict(), tmp_path / "model.safetensors")
    values = torch.stack([torch.arange(i, i + 8) for i in [0, 20, 10]])[None].float()
    data = MaskedTimeseries(
        series=values,
        padding_mask=values.isfinite(),
        id_mask=torch.zeros_like(values, dtype=torch.long),
        timestamp_seconds=torch.arange(8).expand_as(values),
        time_interval_seconds=torch.ones(1, 3, dtype=torch.long),
        num_exogenous_variables=1,
    )
    with torch.inference_mode():
        torch.manual_seed(42)
        output = TotoForecaster(native.model.eval()).forecast(
            data,
            prediction_length=2,
            num_samples=100,
            future_exogenous_variables=torch.tensor([[[18.0, 19.0]]]),
        )
    quantiles = torch.stack([output.quantile(q)[0, 0] for q in QS], -1)
    spec = zk.models.Toto(tmp_path, context=8, seed=42)
    assert spec.inputs(series) == ("y", "plan", "visits")
    _check(spec.fit(series, 2).predict(series, 2, QS), output.mean[0, 0].numpy(), quantiles.numpy())
    cached = _cached(spec, "offline/Toto", tmp_path, monkeypatch)
    _check(
        cached.fit(series, 2).predict(series, 2, QS), output.mean[0, 0].numpy(), quantiles.numpy()
    )


def test_chronos2_renamed_checkpoint(series, tmp_path):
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
    inputs = [
        {
            "target": np.arange(8, dtype=np.float32),
            "past_covariates": {"plan": np.arange(10, 18), "visits": np.arange(20, 28)},
            "future_covariates": {"plan": np.arange(18, 20)},
        }
    ]
    expected, point = native.predict_quantiles(inputs, prediction_length=2, quantile_levels=QS)
    spec = zk.models.Chronos(tmp_path, context=8)
    assert spec.inputs(series) == ("y", "plan", "visits")
    _check(spec.fit(series, 2).predict(series, 2, QS), point[0].numpy(), expected[0].numpy())


def test_ttm_quantile_head(series, tmp_path):
    tsfm = pytest.importorskip("tsfm_public")
    config = tsfm.TinyTimeMixerConfig(
        context_length=8,
        patch_length=2,
        patch_stride=2,
        prediction_length=4,
        d_model=8,
        num_layers=1,
        decoder_num_layers=1,
        multi_quantile_head=True,
        quantile_levels=QS,
    )
    native = tsfm.TinyTimeMixerForPrediction(config).eval()
    native.save_pretrained(tmp_path)
    with torch.inference_mode():
        out = native(past_values=torch.arange(8).float()[None, :, None])
    expected = out.quantile_outputs[0, :, :2, 0].T.numpy()
    spec = zk.models.TTM(tmp_path, context=8)
    assert spec.capabilities.quantiles
    fitted = spec.fit(series, 2, QS)
    _check(fitted.predict(series, 2, QS), out.prediction_outputs[0, :2].numpy(), expected)
    interp = fitted.predict(series, 2, [0.3])
    np.testing.assert_allclose(interp["q0.3"], expected[:, :2].mean(1), rtol=1e-5)
    with pytest.raises(ValueError, match="outside checkpoint"):
        fitted.predict(series, 2, [0.95])
