"""Small CPU exercises for every local architecture and training objective."""

import pickle

import numpy as np
import polars as pl
import pytest

import zukunft as zk
from zukunft.models import neural as n

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
pytest.importorskip("flax")
pytest.importorskip("optax")


def panel():
    return zk.Panel(
        pl.DataFrame(
            {
                "id": ["B"] * 18 + ["A"] * 18,
                "t": list(range(18)) * 2,
                "y": list(range(18)) * 2,
                "cat": ["b"] * 18 + ["a"] * 18,
            }
        ),
        keys="id",
        target="y",
        freq="1i",
        time="t",
        static=["cat"],
    ).as_of(15)


def model(name="MLP", **options):
    return getattr(n, name)(
        context=6, hidden_size=8, batch_size=4, max_updates=2, device="cpu", **options
    )


@pytest.mark.parametrize("name", sorted(set(n.__all__) - {"TimeLLM"}))
def test_network(name):
    p = panel()
    spec = model(name)
    state = spec.fit(p, 2)
    # HINT delegates to its configured model, which defaults to MLP.
    architecture = n.MLP if name == "HINT" else type(spec)
    assert type(state.network.net).__module__ == architecture.__module__
    pred = state.predict(p, 2)
    assert pred.shape == (4, 3)
    assert pred["pred"].is_finite().all()
    assert state.insample().height == 18


@pytest.mark.parametrize("base", [n.DeepNPTS, n.GRU, n.SOFTSSharp, n.iTransformer, n.Autoformer])
def test_subclass_inherits_network_behavior(base):
    class Variant(base):
        pass

    p = panel()
    options = dict(context=6, hidden_size=8, batch_size=4, max_updates=2, device="cpu")
    expected = base(**options).fit(p, 2).predict(p, 2)
    actual = Variant(**options).fit(p, 2).predict(p, 2)
    assert actual.equals(expected)


def test_custom_network_controls_its_inputs_and_training_horizon():
    from zukunft.models.neural.module import build_module
    from zukunft.models.neural.network import Network

    class CopyPlan(Network):
        handles_covariates = True

        def horizon(self, training):
            return 1 if training else self.h

        def __call__(self, x, mask=None, cov=None, *, training=False):
            return cov[..., x.shape[-1] : x.shape[-1] + self.horizon(training), :]

    class Custom(n.Neural):
        def build_network(self, shape):
            return CopyPlan(shape)

    spec = Custom(context=3, scaler=None)
    module = build_module(spec, 3, 2, 1, (0, 1, 0), ())
    past = jnp.zeros((1, 1, 3))
    plan = jnp.arange(5.0).reshape(1, 1, 5, 1)
    variables = module.init(jax.random.key(42), past, plan)
    np.testing.assert_array_equal(
        module.apply(variables, past, plan, training=True), plan[..., 3:4, :]
    )
    np.testing.assert_array_equal(module.apply(variables, past, plan), plan[..., 3:, :])


@pytest.mark.parametrize("loss", sorted(n._QUANTILE | n._DIST | n._POINT))
def test_objective(loss):
    p = panel()
    qs = None if loss in n._POINT else [0.1, 0.5, 0.9]
    state = model(loss=loss).fit(p, 2, qs)
    pred = state.predict(p, 2, qs)
    assert np.isfinite(pred.select(pl.selectors.float()).to_numpy()).all()
    if qs:
        assert "q0.1" in pred
    if loss in n._DIST:
        assert state.predict(p, 2)["pred"].equals(pred["pred"])
        assert state.draw(p, 2, 123).equals(state.draw(p, 2, 123))


def test_validation_and_roundtrip():
    p = panel()
    m = model(early_stopping=zk.splits.holdout(h=3))
    state = m.fit(p, 2)
    copy = pickle.loads(pickle.dumps(state))
    assert state.predict(p, 2).equals(copy.predict(p, 2))
    assert state.predict(p, 2).equals(m.fit(p, 2).predict(p, 2))


def test_pickle_preserves_quantile_levels_and_weights():
    p = panel()
    state = model("XLinear", loss="quantile").fit(p, 2, [0.25, 0.75])
    expected = state.predict(p, 2, [0.25, 0.75])
    restored = pickle.loads(pickle.dumps(state))
    assert restored.predict(p, 2, [0.25, 0.75]).equals(expected)
    assert all(isinstance(v, jax.Array) for v in jax.tree.leaves(restored.variables))


def test_time_llm(gpt2_checkpoint):
    p = panel()
    fitted = model("TimeLLM", checkpoint=str(gpt2_checkpoint)).fit(p, 2)
    assert type(fitted.network.net).__module__ == n.TimeLLM.__module__
    assert "frozen" in fitted.variables
    expected = fitted.predict(p, 2)
    assert expected["pred"].is_finite().all()
    # Restoring a fitted model must work offline without the original files.
    (gpt2_checkpoint / "model.safetensors").unlink()
    assert pickle.loads(pickle.dumps(fitted)).predict(p, 2).equals(expected)


@pytest.mark.parametrize("refit", [True, False])
def test_training_reserves_validation_and_gap(monkeypatch, refit):
    from zukunft.models.neural import training

    batches = training.training_batches
    prepared = training.Windows.batches
    seen, validation = [], []

    def record(module, windows, indices, series, limits, rng):
        available = series[:, :, 1].astype(bool)
        seen.append((len(indices), series[:, :, 0][available].max()))
        yield from batches(module, windows, indices, series, limits, rng)

    def validate(windows, indices, size):
        validation.append((len(indices), windows.target[indices].min()))
        yield from prepared(windows, indices, size)

    monkeypatch.setattr(training, "training_batches", record)
    monkeypatch.setattr(training.Windows, "batches", validate)
    spec = model(early_stopping=zk.splits.holdout(h=3, gap=2), refit_full=refit)
    state = spec.fit(panel(), 2)
    assert validation == [(4, 13)] * 2
    assert seen[:2] == [(8, 10)] * 2
    assert seen[2:] == ([(18, 15)] * 2 if refit else [])
    assert state.predict(panel(), 1).height == 2


def test_early_stopping_restores_best_weights_after_five_worse_checks(monkeypatch):
    from zukunft.models.neural import training

    # With one input timestep NLinear learns a single change from the last
    # value. Each update raises it, while the three validation targets fall.
    p = panel()
    p = p.replace(
        frame=p.frame.with_columns(
            pl.when(pl.col("t") > 12).then(24 - pl.col("t")).otherwise(pl.col("t")).alias("y")
        )
    )
    spec = n.NLinear(
        context=1,
        scaler=None,
        max_updates=20,
        batch_size=64,
        learning_rate=0.1,
        device="cpu",
        early_stopping=zk.splits.holdout(h=3),
        refit_full=False,
    )
    batches = training.training_batches
    epochs = 0

    def record(*args):
        nonlocal epochs
        epochs += 1
        yield from batches(*args)

    monkeypatch.setattr(training, "training_batches", record)
    fitted = spec.fit(p, 1)
    assert epochs == 6
    np.testing.assert_allclose(fitted.predict(p, 1)["pred"], 9.1, atol=1e-5)


def test_timesnet_single_observation_has_no_nonzero_frequency():
    p = panel()
    fitted = model("TimesNet").replace(context=1).fit(p, 2)
    assert fitted.predict(p, 2)["pred"].is_finite().all()


def test_empty_series_batch_cannot_produce_masked_targets():
    from zukunft.models.neural.windows import draw_windows

    series = np.zeros((2, 8, 2), dtype=np.float32)
    series[:, :1, 1] = 1
    with pytest.raises(ValueError, match="No available neural windows"):
        draw_windows(series, 6, 2, 1, (), np.random.default_rng(42))


def test_time_llm_hub_revision_and_checkpoint_validation(gpt2_checkpoint, monkeypatch):
    from zukunft.models.neural.time_llm import _encode_gpt2, _load_gpt2

    hub = pytest.importorskip("huggingface_hub")
    calls = []

    def download(repo, filename, revision):
        calls.append((repo, filename, revision))
        return str(gpt2_checkpoint / filename)

    monkeypatch.setattr(hub, "hf_hub_download", download)
    weights = _load_gpt2("owner/model", "pinned")
    assert calls == [
        ("owner/model", "config.json", "pinned"),
        ("owner/model", "model.safetensors", "pinned"),
    ]
    assert weights["wte.weight"].shape == (4, 16)
    with pytest.raises(ValueError, match="maximum sequence length"):
        _encode_gpt2(jnp.ones((1, 65, 16)), weights)
    (gpt2_checkpoint / "config.json").write_text('{"model_type": "unsupported"}')
    with pytest.raises(ValueError, match="GPT-2 checkpoint"):
        _load_gpt2(str(gpt2_checkpoint), None)


@pytest.mark.parametrize(
    "scaler", [None, "minmax", "minmax1", "robust", "standard", "invariant", "revin"]
)
def test_scalers_with_constant_history(scaler):
    p = panel()
    p = p.replace(frame=p.frame.with_columns(pl.lit(1.0).alias("y")))
    state = model(scaler=scaler).fit(p, 2)
    assert state.predict(p, 2)["pred"].is_finite().all()


def test_neural_role_availability_and_forecast_updates():
    p = panel()
    p = p.replace(
        frame=p.frame.with_columns(
            pl.col("t").alias("demand_index"),
            pl.col("t").alias("plan"),
        ),
        observed="demand_index",
        known="plan",
        lead={"plan": 1},
        delay={"demand_index": 2},
    )
    spec = model()
    assert spec.inputs(p) == ("y", "cat", "plan", "demand_index")
    assert model("NBEATS").inputs(p) == ("y",)
    state = spec.fit(p, 2)
    baseline = state.predict(p, 2)
    unavailable = p.replace(
        frame=p.frame.with_columns(
            pl.when(pl.col("t") > 13)
            .then(10000)
            .otherwise(pl.col("demand_index"))
            .alias("demand_index"),
            pl.when(pl.col("t") > 16).then(10000).otherwise(pl.col("plan")).alias("plan"),
        )
    )
    assert baseline.equals(state.predict(unavailable, 2))
    changed = p.replace(
        frame=p.frame.with_columns(
            pl.when(pl.col("t") == 16).then(10000).otherwise(pl.col("plan")).alias("plan")
        )
    )
    assert not baseline.equals(state.predict(changed, 2))


def test_neural_sampling_and_validation_errors():
    p = panel()
    with pytest.raises(ValueError, match="context"):
        model().replace(context=50).fit(p, 2)
    with pytest.raises(ValueError, match="holdout"):
        model(early_stopping=zk.splits.holdout(h=1)).fit(p, 2)
    with pytest.raises(ValueError, match="non-negative"):
        model(loss="poisson").fit(p.replace(frame=p.frame.with_columns(-pl.col("y"))), 2)
    with pytest.raises(ValueError, match="quantile"):
        model().fit(p, 2, [0.1])
    state = model(loss="quantile").fit(p, 2, [0.25, 0.75])
    with pytest.raises(ValueError, match="distribution"):
        state.draw(p, 2, 123)
    with pytest.raises(ValueError, match="horizon"):
        state.predict(p, 3)
    with pytest.raises(ValueError, match="levels"):
        state.predict(p, 2, [0.15])


def test_multivariate_alignment_and_projection():
    p = panel()
    model_spec = model("HINT", reconciliation=[[0.5, 0.5], [0.5, 0.5]])
    misaligned = p.replace(frame=p.frame.filter((pl.col("id") != "A") | (pl.col("t") > 1)))
    with pytest.raises(ValueError, match="aligned"):
        model_spec.fit(misaligned, 2)
    state = model_spec.fit(p, 2)
    with pytest.raises(ValueError, match="exactly"):
        state.predict(p.replace(frame=p.frame.filter(pl.col("id") == "A")), 2)
    out = state.draw(p, 2, 17).sort("id", "t")
    np.testing.assert_array_equal(out["pred"].head(2), out["pred"].tail(2))


@pytest.mark.parametrize(
    "kwargs,error",
    [
        ({"loss": "invalid"}, "loss"),
        ({"scaler": "invalid"}, "scaler"),
        ({"context": 0}, "context"),
        ({"max_updates": 0}, "positive"),
        ({"dropout": 1}, "dropout"),
    ],
)
def test_network_options(kwargs, error):
    with pytest.raises(ValueError, match=error):
        n.PatchTST(**kwargs)


@pytest.mark.parametrize(
    "architecture",
    [n.VanillaTransformer, n.Informer, n.iTransformer, n.TimeXer, n.TFT, n.PatchTST],
)
def test_attention_heads_must_divide_hidden_size(architecture):
    with pytest.raises(ValueError, match="multiple of n_heads"):
        architecture(hidden_size=7, n_heads=2)


def test_neural_invalid_training_data_and_intervals():
    p = panel()
    gapped = p.replace(
        frame=p.frame.with_columns(pl.when(pl.col("t") % 3 != 0).then(pl.col("y")).alias("y"))
    )
    with pytest.raises(ValueError, match="No complete neural windows"):
        model().fit(gapped, 2)
    # NaN covariates in the validation period cannot produce a finite best checkpoint.
    bad = p.replace(
        frame=p.frame.with_columns(
            pl.when(pl.col("t") >= 13).then(float("nan")).otherwise(1.0).alias("plan")
        ),
        known="plan",
    )
    with pytest.raises(ValueError, match="finite validation"):
        model(early_stopping=zk.splits.holdout(3)).fit(bad, 2)
    with pytest.raises(ValueError, match="Point losses"):
        model().fit(p, 2).predict(p, 2, [0.25, 0.75])
    assert model(loss="normal").capabilities.sampling
    assert model(loss="quantile").capabilities.requires_quantiles
    with pytest.raises(ValueError, match="whole number"):
        model().replace(context="3d").inputs(p)


def test_missing_training_dependencies(monkeypatch):
    import sys

    # Load the actual training module from a cold import with Optax absent.
    with monkeypatch.context() as env:
        env.delitem(sys.modules, "zukunft.models.neural.training", raising=False)
        env.setitem(sys.modules, "optax", None)
        with pytest.raises(ImportError, match=r"zukunft\[jax\]"):
            model().fit(panel(), 2)

    with monkeypatch.context() as env:
        env.setitem(sys.modules, "safetensors", None)
        with pytest.raises(ImportError, match="safetensors"):
            model("TimeLLM").fit(panel(), 2)


@pytest.mark.parametrize(
    "kind,kwargs",
    [
        ("NHITS", {"pool_sizes": ()}),
        ("NHITS", {"downsample": (1, 2)}),
        ("PatchTST", {"stride": 0}),
        ("TiDE", {"temporal_width": 0}),
        ("NBEATS", {"num_lr_decays": -1}),
    ],
)
def test_network_dimensions(kind, kwargs):
    with pytest.raises(ValueError):
        model(kind, **kwargs)


@pytest.mark.parametrize("kind", ["MLP", "TiDE", "DeepAR", "TFT", "NHITS"])
def test_temporal_covariates_on_short_panel(kind):
    p = panel()
    p = p.replace(
        frame=p.frame.with_columns(
            pl.col("t").alias("observed"),
            pl.col("t").alias("known"),
        ),
        observed="observed",
        known="known",
        lead={"known": 1},
        delay={"observed": 2},
    )
    s = model(kind, loss="implicit_quantile").replace(batch_size=64)
    state = s.fit(p, 2, [0.25, 0.5, 0.75])
    original = state.predict(p, 2, [0.25, 0.75])
    changed = p.replace(
        frame=p.frame.with_columns(
            pl.when(pl.col("t") > 13).then(-100).otherwise(pl.col("observed")).alias("observed"),
            pl.when(pl.col("t") > 16).then(-100).otherwise(pl.col("known")).alias("known"),
        )
    )
    assert original.equals(state.predict(changed, 2, [0.25, 0.75]))
    assert original["pred"].is_finite().all()


@pytest.mark.parametrize("kind", ["MLP", "TiDE", "DeepAR", "TFT", "NHITS", "NBEATS", "PatchTST"])
def test_neural_save_load_preserves_roles_and_fitted_values(kind, tmp_path):
    p = panel()
    p = p.replace(
        frame=p.frame.with_columns(
            pl.col("t").alias("weather"),
            pl.col("t").alias("promotion"),
        ),
        observed="weather",
        known="promotion",
        lead={"promotion": 1},
        delay={"weather": 2},
    )
    result = zk.Forecaster({"model": model(kind)}).fit(p, h=2)
    result.save(tmp_path)
    assert list((tmp_path / "models").rglob("*.msgpack"))
    restored = zk.load(tmp_path)
    assert result.predict().equals(restored.predict())
    assert result.insample().equals(restored.insample())
