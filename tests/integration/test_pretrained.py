"""Adapter tests without downloading weights or transmitting data."""

import pickle
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

import zukunft as zk
from zukunft.models import pretrained as p


def panel():
    return zk.Panel(
        pl.DataFrame(
            {
                "id": ["B"] * 10 + ["A"] * 10,
                "day": list(range(10)) * 2,
                "y": list(range(10)) * 2,
                "secret": ["private"] * 20,
            }
        ),
        keys="id",
        target="y",
        freq="1i",
        time="day",
    ).as_of(7)


def test_interpolation_and_limits():
    values = p._values([9], [[1, 5, 9]], [0.1, 0.5, 0.9], [0.25, 0.5, 0.75])
    np.testing.assert_allclose(values.row(0), [9, 2.5, 5, 7.5])
    with pytest.raises(ValueError, match="outside checkpoint"):
        p._values([9], [[1, 5, 9]], [0.1, 0.5, 0.9], [0.95])


def test_timegpt(monkeypatch):
    class Service:
        def __init__(self, api_key):
            assert api_key == "unit-test-key"

        def forecast(self, df, id_col, h, quantiles, **kwargs):
            assert df.columns == ["day", "y", id_col]
            assert df.height == 8
            assert h == 2
            assert quantiles == [0.1]
            return pl.DataFrame(
                {
                    id_col: ["1", "1", "0", "0"],
                    "day": [8, 9, 8, 9],
                    "TimeGPT": [1, 2, 3, 4],
                    "TimeGPT-q-10": [0, 1, 2, 3],
                }
            )

    monkeypatch.setattr(p, "import_module", lambda _: SimpleNamespace(NixtlaClient=Service))
    spec = p.TimeGPT(context=4, api_key="unit-test-key")
    fitted = zk.Forecaster({"hosted": spec}).fit(panel(), 2, [0.1])
    out = fitted.predict()
    assert out["pred"].to_list() == [3, 4, 1, 2]
    assert out["q0.1"].to_list() == [2, 3, 0, 1]
    assert "unit-test-key" not in repr(spec)
    assert b"unit-test-key" not in pickle.dumps(fitted)


def test_timegpt_missing_key(monkeypatch):
    monkeypatch.delenv("NIXTLA_API_KEY", raising=False)
    with pytest.raises(ValueError, match="NIXTLA_API_KEY"):
        p.TimeGPT().fit(panel(), 2)


def test_timesfm_compiled_horizon_is_per_fit(monkeypatch):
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
    monkeypatch.setattr(p, "import_module", lambda name: backend)
    spec = p.TimesFM("local", context=3, revision="pinned")
    data = panel()
    short = spec.fit(data, 1)
    long = spec.fit(data, 2)
    assert horizons == [1, 2]
    assert long.predict(data, 1).height == 2
    assert short.predict(data, 2).height == 4
    assert short.predict(data, 1).height == 2
    assert horizons == [1, 2, 2]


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


def test_checkpoint_options_and_native_quantiles():
    with pytest.raises(ValueError, match="checkpoint"):
        p.Chronos("")
    with pytest.raises(ValueError, match="context"):
        p.TiRex("NX-AI/TiRex", context=0)
    with pytest.raises(ValueError, match="no native quantiles"):
        p.TTM("local").fit(panel(), 2, [0.25, 0.75])
    with pytest.raises(ValueError, match="does not emit quantiles"):
        p._values([9], None, (), [0.5])


@pytest.mark.parametrize("name", p.__all__)
def test_missing_optional_backend(monkeypatch, name):
    def missing(module):
        raise ImportError(module)

    monkeypatch.setattr(p, "import_module", missing)
    spec = p.TimeGPT(api_key="test-key") if name == "TimeGPT" else getattr(p, name)("local")
    with pytest.raises(ImportError, match=rf"zukunft\[{name.lower()}\]") as error:
        spec.fit(panel(), 2)
    if name in {"Moirai", "Toto"}:
        assert "moirai-and-toto" in str(error.value)


@pytest.mark.parametrize("invalid", [False, True])
def test_timegpt_roles_and_reply_alignment(monkeypatch, invalid):
    calls = []

    class Service:
        def __init__(self, api_key):
            assert api_key == "offline"

        def forecast(self, df, id_col, model, freq, X_df, hist_exog_list, **kwargs):
            calls.append(1)
            assert freq == 1
            assert model == "pinned"
            assert hist_exog_list == ["observed"]
            assert df.columns == ["day", "y", "known", "observed", id_col]
            assert df["day"].min() == 5
            assert df["day"].max() == 7
            assert X_df.columns == [id_col, "day", "known"]
            assert X_df["known"].to_list() == [18, 19, 18, 19]
            return X_df.reverse().with_columns(
                pl.col("known").alias("TimeGPT"),
                (pl.col("day") + int(invalid)).alias("day"),
            )

    monkeypatch.setattr(p, "import_module", lambda _: SimpleNamespace(NixtlaClient=Service))
    monkeypatch.setenv("NIXTLA_API_KEY", "offline")
    data = panel()
    data = data.replace(
        frame=data.frame.with_columns(
            (pl.col("day") + 10).alias("known"), pl.col("day").alias("observed")
        ),
        known="known",
        observed="observed",
    )
    spec = p.TimeGPT(revision="pinned", context=3)
    state = zk.Forecaster({"service": spec}).fit(data, 2)
    assert not calls
    assert state.report()["revision"].unique().to_list() == ["pinned"]
    if invalid:
        with pytest.raises(ValueError, match="timestamps"):
            state.predict()
    else:
        copy = pickle.loads(pickle.dumps(state))
        assert copy.predict()["pred"].to_list() == [18.0, 19.0, 18.0, 19.0]
    assert len(calls) == 1
