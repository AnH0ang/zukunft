"""CPU forecasts, uncertainty and training boundaries."""

import pickle
import sys

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal, assert_series_equal

import zukunft as zk
from zukunft.models import neural as n

pytest.importorskip("torch")
pytest.importorskip("lightning")

# These models already forecast against saved NeuralForecast results.
REFERENCE_MODELS = {"DeepAR", "MLP", "NBEATS", "NHITS", "PatchTST", "TFT", "TiDE"}


@pytest.fixture(scope="module")
def panel():
    times = list(range(18)) * 2
    return zk.Panel(
        pl.DataFrame(
            {
                "id": ["B"] * 18 + ["A"] * 18,
                "t": times,
                "y": times,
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
def panel_with_covariates(panel):
    return panel.replace(
        frame=panel.frame.with_columns(plan=pl.col("t"), visits=pl.col("t")),
        known="plan",
        observed="visits",
        lead={"plan": 1},
        delay={"visits": 2},
    )


def model(kind=n.MLP, *, max_updates=2, **options):
    return kind(
        context=6, hidden_size=8, batch_size=4, max_updates=max_updates, device="cpu", **options
    )


@pytest.fixture(params=sorted(set(n.__all__) - REFERENCE_MODELS - {"TimeLLM", "HINT"}))
def network(request):
    return model(getattr(n, request.param))


def test_network_predicts_each_series_and_step(panel, network):
    state = network.fit(panel, 2)

    pred = state.predict(panel, 2)

    assert pred.shape == (4, 3)
    assert pred["pred"].is_finite().all(ignore_nulls=False)


@pytest.mark.parametrize(
    "loss", ["isqf", "normal", "student_t", "poisson", "negative_binomial", "tweedie", "nbmm"]
)
def test_quantile_forecast(panel, loss):
    qs = [0.1, 0.5, 0.9]
    state = model(loss=loss).fit(panel, 2, qs)

    pred = state.predict(panel, 2, qs)

    assert np.isfinite(pred.select("pred", "q0.1", "q0.5", "q0.9").to_numpy()).all()


def test_forecaster_samples_a_distribution_on_short_history(panel):
    spec = model(loss="tweedie").replace(batch_size=64)
    fit = zk.Forecaster({"mlp": spec}).fit(panel, 2)

    draws = fit.sample(3, seed=5)

    assert draws.height == 12
    assert draws["pred"].is_finite().all(ignore_nulls=False)
    assert_frame_equal(draws, fit.sample(3, seed=5), check_exact=True)


def test_pickle_preserves_predictions(panel):
    state = model().fit(panel, 2)

    restored = pickle.loads(pickle.dumps(state))

    assert_frame_equal(restored.predict(panel, 2), state.predict(panel, 2), check_exact=True)


@pytest.fixture
def gpt2_checkpoint(tmp_path):
    hf = pytest.importorskip("transformers")
    config = hf.GPT2Config(n_embd=16, n_layer=1, n_head=2, n_positions=64, vocab_size=512)
    hf.GPT2Model(config).save_pretrained(tmp_path)
    return str(tmp_path)


def test_time_llm(panel, gpt2_checkpoint):
    fitted = model(n.TimeLLM, checkpoint=gpt2_checkpoint).fit(panel, 2)

    pred = fitted.predict(panel, 2)

    assert pred["pred"].is_finite().all(ignore_nulls=False)


@pytest.mark.parametrize("refit,cutoff", [(False, 10), (True, 15)], ids=["holdout", "refit"])
def test_training_reserves_validation_and_gap_until_refit(panel, refit, cutoff):
    panel = panel.replace(frame=panel.frame.with_columns(y=pl.col("t") % 3))
    # With one update, early stopping has exactly one checkpoint to choose from.
    base = model(max_updates=1)
    spec = base.replace(early_stopping=zk.splits.holdout(h=3, gap=2), refit_full=refit)
    expected = base.fit(panel.as_of(cutoff), 2).predict(panel, 2)

    pred = spec.fit(panel, 2).predict(panel, 2)

    assert_frame_equal(pred, expected, check_exact=True)


@pytest.mark.parametrize("scaler", ["minmax1", "invariant", "revin"])
def test_scalers_with_constant_history(panel, scaler):
    constant = panel.replace(frame=panel.frame.with_columns(y=pl.lit(1.0)))
    state = model(scaler=scaler).fit(constant, 2)

    pred = state.predict(constant, 2)

    assert pred["pred"].is_finite().all(ignore_nulls=False)


def test_unavailable_covariates_do_not_change_predictions(panel_with_covariates):
    panel = panel_with_covariates
    qs = [0.25, 0.75]
    state = model(n.TFT, loss="implicit_quantile").fit(panel, 2, qs)
    changed = panel.replace(
        frame=panel.frame.with_columns(
            visits=pl.when(pl.col("t") > 13).then(-100).otherwise("visits"),
            plan=pl.when(pl.col("t") > 16).then(-100).otherwise("plan"),
        )
    )

    pred = state.predict(changed, 2, qs)

    assert_frame_equal(pred, state.predict(panel, 2, qs), check_exact=True)


@pytest.mark.parametrize(
    "spec,error",
    [
        pytest.param(n.MLP(context=50), "context", id="long-context"),
        pytest.param(model(early_stopping=zk.splits.holdout(h=1)), "holdout", id="short-holdout"),
    ],
)
def test_invalid_training_window(panel, spec, error):
    with pytest.raises(ValueError, match=error):
        spec.fit(panel, 2)


def test_poisson_rejects_negative_targets(panel):
    negative = panel.replace(frame=panel.frame.with_columns(-pl.col("y")))

    with pytest.raises(ValueError, match="non-negative"):
        model(loss="poisson").fit(negative, 2)


def test_point_loss_rejects_quantile_training(panel):
    with pytest.raises(ValueError, match="quantile"):
        model().fit(panel, 2, [0.1])


def test_point_loss_rejects_quantile_predictions(panel):
    state = model().fit(panel, 2)

    with pytest.raises(ValueError, match="Point losses"):
        state.predict(panel, 2, [0.25, 0.75])


@pytest.fixture(scope="module")
def quantile_model(panel):
    return model(loss="quantile").fit(panel, 2, [0.25, 0.75])


def test_quantile_loss_does_not_support_draws(panel, quantile_model):
    with pytest.raises(ValueError, match="distribution"):
        quantile_model.draw(panel, 2, 123)


@pytest.mark.parametrize(
    "h, levels, error",
    [
        pytest.param(3, None, "horizon", id="longer-horizon"),
        pytest.param(2, [0.15], "levels", id="untrained-level"),
    ],
)
def test_quantile_model_rejects_untrained_requests(panel, quantile_model, h, levels, error):
    with pytest.raises(ValueError, match=error):
        quantile_model.predict(panel, h, levels)


def test_multivariate_models_require_aligned_series(panel):
    misaligned = panel.replace(frame=panel.frame.filter((pl.col("id") != "A") | (pl.col("t") > 1)))

    with pytest.raises(ValueError, match="aligned"):
        model(n.HINT).fit(misaligned, 2)


def test_multivariate_predictions_require_all_training_series(panel):
    state = model(n.HINT).fit(panel, 2)
    single = panel.replace(frame=panel.frame.filter(pl.col("id") == "A"))

    with pytest.raises(ValueError, match="exactly"):
        state.predict(single, 2)


def test_averaging_projection_gives_both_series_the_same_draw(panel):
    state = model(n.HINT, reconciliation=[[0.5, 0.5], [0.5, 0.5]]).fit(panel, 2)

    draws = state.draw(panel, 2, 17).sort("id", "t")

    assert_series_equal(draws["pred"].head(2), draws["pred"].tail(2), check_exact=True)


@pytest.mark.parametrize(
    "kwargs,error",
    [
        pytest.param({"loss": "invalid"}, "loss", id="unknown-loss"),
        pytest.param({"scaler": "invalid"}, "scaler", id="unknown-scaler"),
        pytest.param({"context": 0}, "context", id="empty-context"),
        pytest.param({"max_updates": 0}, "positive", id="zero-updates"),
        pytest.param({"dropout": 1}, "dropout", id="full-dropout"),
        pytest.param({"num_lr_decays": -1}, "num_lr_decays", id="negative-decays"),
        pytest.param({"hidden_size": 7, "n_heads": 2}, "multiple of n_heads", id="uneven-heads"),
    ],
)
def test_patchtst_rejects_invalid_options(kwargs, error):
    with pytest.raises(ValueError, match=error):
        n.PatchTST(**kwargs)


def test_training_requires_a_complete_window(panel):
    gapped = panel.replace(
        frame=panel.frame.with_columns(y=pl.when(pl.col("t") % 3 != 0).then("y"))
    )

    with pytest.raises(ValueError, match="No complete neural windows"):
        model().fit(gapped, 2)


def test_early_stopping_requires_finite_validation_loss(panel):
    bad = panel.replace(
        frame=panel.frame.with_columns(
            plan=pl.when(pl.col("t") >= 13).then(float("nan")).otherwise(1.0)
        ),
        known="plan",
    )
    with pytest.raises(ValueError, match="finite validation"):
        model(early_stopping=zk.splits.holdout(3)).fit(bad, 2)


def test_training_requires_lightning(panel, monkeypatch):
    monkeypatch.delitem(sys.modules, "zukunft.models.neural.training", raising=False)
    monkeypatch.setitem(sys.modules, "lightning.pytorch", None)
    with pytest.raises(ImportError, match=r"zukunft\[torch\]"):
        model().fit(panel, 2)


def test_time_llm_requires_transformers(panel, monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(ImportError, match="transformers"):
        model(n.TimeLLM).fit(panel, 2)


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"pool_sizes": ()}, id="empty-pool"),
        pytest.param({"downsample": (1, 2)}, id="unequal-lengths"),
    ],
)
def test_nhits_rejects_invalid_pooling(kwargs):
    with pytest.raises(ValueError, match="pool"):
        n.NHITS(**kwargs)


def test_save_load_preserves_covariates_and_fitted_values(panel_with_covariates, tmp_path):
    result = zk.Forecaster({"model": model()}).fit(panel_with_covariates, h=2)

    result.save(tmp_path)
    restored = zk.load(tmp_path)

    assert_frame_equal(restored.predict(), result.predict(), check_exact=True)
    assert_frame_equal(restored.insample(), result.insample(), check_exact=True)
