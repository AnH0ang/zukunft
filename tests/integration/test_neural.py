"""Small CPU exercises for every local architecture and training objective."""

import pickle

import numpy as np
import polars as pl
import pytest

import zukunft as zk
from zukunft.models import neural as n

torch = pytest.importorskip("torch")
pytest.importorskip("lightning")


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
    from zukunft.models.neural.module import ForecastModule
    from zukunft.models.neural.network import Network

    class CopyPlan(Network):
        handles_covariates = True

        @property
        def horizon(self):
            return 1 if self.training else self.h

        def forward(self, x, mask=None, cov=None):
            return cov[..., x.size(-1) : x.size(-1) + self.horizon, :]

    class Custom(n.Neural):
        def build_network(self, shape):
            return CopyPlan(shape)

    spec = Custom(context=3, scaler=None)
    module = ForecastModule(spec, 3, 2, 1, 1, (), roles=(0, 1, 0))
    past = torch.zeros(1, 1, 3)
    plan = torch.arange(5.0).reshape(1, 1, 5, 1)
    torch.testing.assert_close(module(past, plan), plan[..., 3:4, :])
    torch.testing.assert_close(module.eval()(past, plan), plan[..., 3:, :])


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


def test_restore_obsolete_encoder_from_nested_weights():
    p = panel()
    state = model("XLinear", loss="quantile").fit(p, 2, [0.25, 0.75])
    expected = state.predict(p, 2, [0.25, 0.75])
    # Older nested forecasts leave the reader a bare module containing the learned layers.
    state.network.net.__class__ = torch.nn.Module
    before = torch.get_rng_state()
    restored = object.__new__(type(state))
    restored.__setstate__(vars(state))
    assert torch.equal(before, torch.get_rng_state())
    assert restored.predict(p, 2, [0.25, 0.75]).equals(expected)


def test_time_llm(tmp_path):
    hf = pytest.importorskip("transformers")
    config = hf.GPT2Config(n_embd=16, n_layer=1, n_head=2, n_positions=64, vocab_size=512)
    hf.GPT2Model(config).save_pretrained(tmp_path)
    p = panel()
    fitted = model("TimeLLM", checkpoint=str(tmp_path)).fit(p, 2)
    assert type(fitted.network.net).__module__ == n.TimeLLM.__module__
    assert fitted.predict(p, 2)["pred"].is_finite().all()


@pytest.mark.parametrize("refit", [True, False])
def test_training_reserves_validation_and_gap(monkeypatch, refit):
    import lightning.pytorch as lightning

    original_fit = lightning.Trainer.fit
    seen = []

    def record(trainer, network, train, valid):
        original_fit(trainer, network, train, valid)
        # The sampler now batches series and draws windows inside training_step.
        # Count eligible complete windows and check the raw split boundaries too.
        series = train.dataset.tensors[0]
        available = series[:, :, 1].bool()
        full = available.unfold(1, network.c + network.h, 1).all(-1).sum().item()
        assert series[:, :, 0][available].max().item() == (10 if valid else 15)
        if valid:
            assert valid.dataset.tensors[2].min().item() == 13
        seen.append((full, len(valid.dataset) if valid else 0, trainer.global_step))

    monkeypatch.setattr(lightning.Trainer, "fit", record)
    spec = model(early_stopping=zk.splits.holdout(h=3, gap=2), refit_full=refit)
    state = spec.fit(panel(), 2)
    assert seen == ([(8, 4, 2), (18, 0, 2)] if refit else [(8, 4, 2)])
    assert state.predict(panel(), 1).height == 2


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

    # Load the actual training module from a cold import with Lightning absent.
    with monkeypatch.context() as env:
        env.delitem(sys.modules, "zukunft.models.neural.training", raising=False)
        env.setitem(sys.modules, "lightning.pytorch", None)
        with pytest.raises(ImportError, match=r"zukunft\[torch\]"):
            model().fit(panel(), 2)

    with monkeypatch.context() as env:
        env.setitem(sys.modules, "transformers", None)
        with pytest.raises(ImportError, match="transformers"):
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
    assert list((tmp_path / "models").rglob("*.pt"))
    restored = zk.load(tmp_path)
    assert result.predict().equals(restored.predict())
    assert result.insample().equals(restored.insample())
