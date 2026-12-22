"""CPU forecasts, uncertainty and training boundaries."""

import pickle
import sys

import numpy as np
import polars as pl
import pytest

import zukunft as zk
from zukunft.models import neural as n

pytest.importorskip("torch")
pytest.importorskip("lightning")

pytestmark = pytest.mark.usefixtures("lightning_warnings")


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


@pytest.fixture
def panel_with_covariates():
    p = panel()
    return p.replace(
        frame=p.frame.with_columns(plan=pl.col("t"), visits=pl.col("t")),
        known="plan",
        observed="visits",
        lead={"plan": 1},
        delay={"visits": 2},
    )


def model(kind=n.MLP, *, max_updates=2, **options):
    return kind(
        context=6, hidden_size=8, batch_size=4, max_updates=max_updates, device="cpu", **options
    )


# These models already forecast against saved NeuralForecast results.
REFERENCE_MODELS = {"DeepAR", "MLP", "NBEATS", "NHITS", "PatchTST", "TFT", "TiDE"}


@pytest.mark.parametrize("name", sorted(set(n.__all__) - REFERENCE_MODELS - {"TimeLLM", "HINT"}))
def test_network(name):
    p = panel()
    state = model(getattr(n, name)).fit(p, 2)

    pred = state.predict(p, 2)

    assert pred.shape == (4, 3)
    assert pred["pred"].is_finite().all()


@pytest.mark.parametrize(
    "loss", ["isqf", "normal", "student_t", "poisson", "negative_binomial", "tweedie", "nbmm"]
)
def test_quantile_forecast(loss):
    p = panel()
    qs = [0.1, 0.5, 0.9]
    state = model(loss=loss).fit(p, 2, qs)

    pred = state.predict(p, 2, qs)

    assert np.isfinite(pred.select("pred", "q0.1", "q0.5", "q0.9").to_numpy()).all()


def test_forecaster_samples_a_distribution_on_short_history():
    spec = model(loss="tweedie").replace(batch_size=64)
    fit = zk.Forecaster({"mlp": spec}).fit(panel(), 2)

    draws = fit.sample(3, seed=5)

    assert draws.height == 12
    assert draws["pred"].is_finite().all()
    assert draws.equals(fit.sample(3, seed=5))


def test_pickle_preserves_predictions():
    p = panel()
    state = model().fit(p, 2)
    copy = pickle.loads(pickle.dumps(state))
    assert state.predict(p, 2).equals(copy.predict(p, 2))


# The pretrained language model stays frozen while the forecast layers train.
@pytest.mark.filterwarnings(
    r"ignore:Found \d+ module\(s\) in eval mode at the start of training"
    r":UserWarning:lightning\.pytorch\.loops\.fit_loop$"
)
def test_time_llm(tmp_path):
    hf = pytest.importorskip("transformers")
    config = hf.GPT2Config(n_embd=16, n_layer=1, n_head=2, n_positions=64, vocab_size=512)
    hf.GPT2Model(config).save_pretrained(tmp_path)
    p = panel()
    fitted = model(n.TimeLLM, checkpoint=str(tmp_path)).fit(p, 2)
    assert not any(param.requires_grad for param in fitted.network.net.language.parameters())
    assert fitted.predict(p, 2)["pred"].is_finite().all()


@pytest.mark.parametrize("refit,cutoff", [(False, 10), (True, 15)])
@pytest.mark.filterwarnings("error:You defined a `validation_step` but have no `val_dataloader`")
def test_training_reserves_validation_and_gap_until_refit(refit, cutoff):
    data = panel()
    p = data.replace(frame=data.frame.with_columns(y=pl.col("t") % 3))
    # With one update, early stopping has exactly one checkpoint to choose from.
    base = model(max_updates=1)
    spec = base.replace(early_stopping=zk.splits.holdout(h=3, gap=2), refit_full=refit)
    expected = base.fit(p.as_of(cutoff), 2).predict(p, 2)

    pred = spec.fit(p, 2).predict(p, 2)

    assert pred.equals(expected)


@pytest.mark.parametrize("scaler", ["minmax1", "invariant", "revin"])
def test_scalers_with_constant_history(scaler):
    p = panel()
    p = p.replace(frame=p.frame.with_columns(pl.lit(1.0).alias("y")))
    state = model(scaler=scaler).fit(p, 2)
    assert state.predict(p, 2)["pred"].is_finite().all()


def test_unavailable_covariates_do_not_change_predictions(panel_with_covariates):
    p = panel_with_covariates
    qs = [0.25, 0.75]
    state = model(n.TFT, loss="implicit_quantile").fit(p, 2, qs)
    changed = p.replace(
        frame=p.frame.with_columns(
            visits=pl.when(pl.col("t") > 13).then(-100).otherwise("visits"),
            plan=pl.when(pl.col("t") > 16).then(-100).otherwise("plan"),
        )
    )

    assert state.predict(p, 2, qs).equals(state.predict(changed, 2, qs))


@pytest.mark.parametrize(
    "spec,error",
    [
        (n.MLP(context=50), "context"),
        (model(early_stopping=zk.splits.holdout(h=1)), "holdout"),
    ],
)
def test_invalid_training_window(spec, error):
    with pytest.raises(ValueError, match=error):
        spec.fit(panel(), 2)


def test_poisson_rejects_negative_targets():
    p = panel()
    negative = p.replace(frame=p.frame.with_columns(-pl.col("y")))
    with pytest.raises(ValueError, match="non-negative"):
        model(loss="poisson").fit(negative, 2)


def test_point_loss_rejects_quantiles():
    p = panel()
    with pytest.raises(ValueError, match="quantile"):
        model().fit(p, 2, [0.1])
    with pytest.raises(ValueError, match="Point losses"):
        model().fit(p, 2).predict(p, 2, [0.25, 0.75])


def test_quantile_forecasts_require_trained_levels_and_horizon():
    p = panel()
    state = model(loss="quantile").fit(p, 2, [0.25, 0.75])
    with pytest.raises(ValueError, match="distribution"):
        state.draw(p, 2, 123)
    with pytest.raises(ValueError, match="horizon"):
        state.predict(p, 3)
    with pytest.raises(ValueError, match="levels"):
        state.predict(p, 2, [0.15])


def test_multivariate_models_require_aligned_series():
    p = panel()
    misaligned = p.replace(frame=p.frame.filter((pl.col("id") != "A") | (pl.col("t") > 1)))
    with pytest.raises(ValueError, match="aligned"):
        model(n.HINT).fit(misaligned, 2)


def test_multivariate_predictions_require_all_training_series():
    p = panel()
    state = model(n.HINT).fit(p, 2)
    single = p.replace(frame=p.frame.filter(pl.col("id") == "A"))
    with pytest.raises(ValueError, match="exactly"):
        state.predict(single, 2)


def test_averaging_projection_gives_both_series_the_same_draw():
    p = panel()
    state = model(n.HINT, reconciliation=[[0.5, 0.5], [0.5, 0.5]]).fit(p, 2)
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
        ({"num_lr_decays": -1}, "num_lr_decays"),
        ({"hidden_size": 7, "n_heads": 2}, "multiple of n_heads"),
    ],
)
def test_network_options(kwargs, error):
    with pytest.raises(ValueError, match=error):
        n.PatchTST(**kwargs)


def test_training_requires_a_complete_window():
    p = panel()
    gapped = p.replace(frame=p.frame.with_columns(y=pl.when(pl.col("t") % 3 != 0).then("y")))
    with pytest.raises(ValueError, match="No complete neural windows"):
        model().fit(gapped, 2)


def test_early_stopping_requires_finite_validation_loss():
    p = panel()
    bad = p.replace(
        frame=p.frame.with_columns(
            plan=pl.when(pl.col("t") >= 13).then(float("nan")).otherwise(1.0)
        ),
        known="plan",
    )
    with pytest.raises(ValueError, match="finite validation"):
        model(early_stopping=zk.splits.holdout(3)).fit(bad, 2)


def test_training_requires_lightning(monkeypatch):
    monkeypatch.delitem(sys.modules, "zukunft.models.neural.training", raising=False)
    monkeypatch.setitem(sys.modules, "lightning.pytorch", None)
    with pytest.raises(ImportError, match=r"zukunft\[torch\]"):
        model().fit(panel(), 2)


def test_time_llm_requires_transformers(monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(ImportError, match="transformers"):
        model(n.TimeLLM).fit(panel(), 2)


@pytest.mark.parametrize("kwargs", [{"pool_sizes": ()}, {"downsample": (1, 2)}])
def test_nhits_rejects_invalid_pooling(kwargs):
    with pytest.raises(ValueError, match="pool"):
        n.NHITS(**kwargs)


def test_save_load_preserves_covariates_and_fitted_values(panel_with_covariates, tmp_path):
    result = zk.Forecaster({"model": model()}).fit(panel_with_covariates, h=2)

    result.save(tmp_path)
    restored = zk.load(tmp_path)

    assert result.predict().equals(restored.predict())
    assert result.insample().equals(restored.insample())
