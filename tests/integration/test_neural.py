"""Small CPU networks trained on two series with a two-step holdout."""

import pickle
import sys

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal, assert_series_equal

import zukunft as zk
from zukunft.models import neural

pytest.importorskip("torch")
pytest.importorskip("lightning")

CPU = dict(context=6, hidden_size=8, batch_size=4, max_updates=2, device="cpu")
# The reference suite compares these architectures with saved NeuralForecast values.
REFERENCE_MODELS = {"DLinear", "DeepAR", "MLP", "NBEATS", "NHITS", "PatchTST", "TFT", "TiDE"}
NETWORKS = sorted(set(neural.__all__) - REFERENCE_MODELS - {"TimeLLM", "HINT"})
FUTURE = [("A", 16), ("A", 17), ("B", 16), ("B", 17)]


@pytest.fixture
def panel():
    series = pl.DataFrame({"id": ["B", "A"], "cat": ["b", "a"]})
    time = pl.DataFrame({"t": range(18), "y": range(18)})
    frame = series.join(time, how="cross")
    return zk.Panel(frame, keys="id", time="t", target="y", freq="1i", static="cat").as_of(15)


@pytest.fixture
def covariates(panel):
    return panel.replace(
        frame=panel.frame.with_columns(plan=pl.col("t"), visits=pl.col("t")),
        known="plan",
        observed="visits",
        lead={"plan": 1},
        delay={"visits": 2},
    )


@pytest.fixture(params=NETWORKS)
def network(request):
    return getattr(neural, request.param)(**CPU)


@pytest.fixture
def mlp():
    return neural.MLP(**CPU)


def test_network_forecast(network, panel):
    fitted = network.fit(panel, h=2)
    forecast = fitted.predict(panel, h=2)

    assert forecast.columns == ["id", "t", "pred"]
    assert forecast.select("id", "t").rows() == FUTURE
    assert forecast["pred"].is_finite().all(ignore_nulls=False)


@pytest.mark.parametrize("name", sorted(set(neural.__all__) - {"TimeLLM"}))
def test_search_space_configures_network(name):
    optuna = pytest.importorskip("optuna")
    params = dict(context=24, learning_rate=0.005)
    if name == "DLinear":
        params.update(moving_avg_window=7)
    elif name != "Linear":
        params.update(hidden_size=64, dropout=0.25)
    trial = optuna.trial.FixedTrial(params)
    space = getattr(zk.spaces, name.lower())

    model = space(trial)

    assert isinstance(model, getattr(neural, name))
    assert trial.params == params
    assert {key: getattr(model, key) for key in params} == params


@pytest.mark.parametrize(
    "loss", ["isqf", "normal", "student_t", "poisson", "negative_binomial", "tweedie", "nbmm"]
)
def test_forecast_quantiles(mlp, panel, loss):
    levels = [0.1, 0.5, 0.9]
    fitted = mlp.replace(loss=loss).fit(panel, 2, levels)
    forecast = fitted.predict(panel, 2, levels)

    assert forecast.select("id", "t").rows() == FUTURE
    assert np.isfinite(forecast.select("pred", "q0.1", "q0.5", "q0.9").to_numpy()).all()


def test_seeded_draws_when_batch_exceeds_history(mlp, panel):
    model = mlp.replace(loss="tweedie", batch_size=64)
    fitted = zk.Forecaster({"mlp": model}).fit(panel, h=2)

    draws = fitted.sample(3, seed=5)

    assert draws.height == 3 * len(FUTURE)
    assert draws["pred"].is_finite().all(ignore_nulls=False)
    assert_frame_equal(draws, fitted.sample(3, seed=5), check_exact=True)


def test_pickle_preserves_network_predictions(mlp, panel):
    fitted = mlp.fit(panel, h=2)
    restored = pickle.loads(pickle.dumps(fitted))

    assert_frame_equal(restored.predict(panel, 2), fitted.predict(panel, 2), check_exact=True)


def test_save_load_preserves_covariates_and_fitted_values(mlp, covariates, tmp_path):
    fitted = zk.Forecaster({"mlp": mlp}).fit(covariates, h=2)
    fitted.save(tmp_path)
    restored = zk.load(tmp_path)

    assert_frame_equal(restored.predict(), fitted.predict(), check_exact=True)
    assert_frame_equal(restored.insample(), fitted.insample(), check_exact=True)


@pytest.mark.parametrize("architecture", [neural.Linear, neural.DLinear, neural.RBF, neural.SCINet])
def test_target_only_quantiles_survive_save_load(architecture, covariates, tmp_path):
    model = architecture(**CPU, loss="quantile")
    assert model.inputs(covariates) == ("y",)
    levels = [0.1, 0.5, 0.9]
    fitted = zk.Forecaster({"net": model}).fit(covariates, h=2, quantiles=levels)
    forecast = fitted.predict()
    assert np.isfinite(forecast.select("pred", "q0.1", "q0.5", "q0.9").to_numpy()).all()

    fitted.save(tmp_path)
    changed = pl.when(pl.col("t") > 15).then(-1000).otherwise("y")
    data = covariates.replace(frame=covariates.frame.with_columns(changed.alias("y")).reverse())
    assert_frame_equal(zk.load(tmp_path).predict(data=data), forecast, check_exact=True)


@pytest.fixture
def gpt2_checkpoint(tmp_path):
    hf = pytest.importorskip("transformers")
    config = hf.GPT2Config(n_embd=16, n_layer=1, n_head=2, n_positions=64, vocab_size=512)
    hf.GPT2Model(config).save_pretrained(tmp_path)
    return str(tmp_path)


def test_time_llm_local_checkpoint(panel, gpt2_checkpoint):
    fitted = neural.TimeLLM(**CPU, checkpoint=gpt2_checkpoint).fit(panel, h=2)
    forecast = fitted.predict(panel, h=2)

    assert forecast.select("id", "t").rows() == FUTURE
    assert forecast["pred"].is_finite().all(ignore_nulls=False)


@pytest.mark.parametrize("refit,cutoff", [(False, 10), (True, 15)], ids=["holdout", "refit"])
def test_early_stopping_training_cutoff(mlp, panel, refit, cutoff):
    panel = panel.replace(frame=panel.frame.with_columns(y=pl.col("t") % 3))
    # A single update leaves exactly one checkpoint. A five-step holdout ends at 15.
    model = mlp.replace(max_updates=1)
    split = zk.splits.holdout(h=3, gap=2)
    fitted = model.replace(early_stopping=split, refit_full=refit).fit(panel, h=2)
    expected = model.fit(panel.as_of(cutoff), h=2).predict(panel, h=2)

    assert_frame_equal(fitted.predict(panel, h=2), expected, check_exact=True)


@pytest.mark.parametrize("scaler", ["minmax1", "invariant", "revin"])
def test_constant_history(mlp, panel, scaler):
    constant = panel.replace(frame=panel.frame.with_columns(y=pl.lit(1.0)))
    fitted = mlp.replace(scaler=scaler).fit(constant, h=2)
    forecast = fitted.predict(constant, h=2)

    assert forecast.select("id", "t").rows() == FUTURE
    assert forecast["pred"].is_finite().all(ignore_nulls=False)


@pytest.mark.parametrize("column,last_known", [("visits", 13), ("plan", 16)])
def test_tft_ignores_unavailable_covariates(covariates, column, last_known):
    levels = [0.25, 0.75]
    model = neural.TFT(**CPU, loss="implicit_quantile")
    fitted = model.fit(covariates, 2, levels)
    replacement = pl.when(pl.col("t") > last_known).then(-100).otherwise(column)
    changed = covariates.replace(frame=covariates.frame.with_columns(replacement.alias(column)))

    expected = fitted.predict(covariates, 2, levels)
    assert_frame_equal(fitted.predict(changed, 2, levels), expected, check_exact=True)


def test_multivariate_averaging_reconciles_draws(panel):
    model = neural.HINT(**CPU, reconciliation=[[0.5, 0.5], [0.5, 0.5]])
    draws = model.fit(panel, 2).draw(panel, h=2, seed=17)

    assert draws.select("id", "t").rows() == FUTURE
    assert_series_equal(
        draws.filter(id="A")["pred"], draws.filter(id="B")["pred"], check_exact=True
    )


def test_multivariate_training_requires_aligned_series(panel):
    frame = panel.frame.filter((pl.col("id") != "A") | (pl.col("t") > 1))

    with pytest.raises(ValueError, match="aligned"):
        neural.HINT(**CPU).fit(panel.replace(frame=frame), h=2)


def test_multivariate_prediction_requires_all_training_series(panel):
    fitted = neural.HINT(**CPU).fit(panel, h=2)
    single = panel.replace(frame=panel.frame.filter(id="A"))

    with pytest.raises(ValueError, match="exactly"):
        fitted.predict(single, h=2)


@pytest.mark.parametrize(
    "options,error",
    [
        ({"context": 50}, "context"),
        ({"early_stopping": zk.splits.holdout(h=1)}, "holdout"),
    ],
    ids=["short-history", "short-validation"],
)
def test_invalid_training_window(mlp, panel, options, error):
    with pytest.raises(ValueError, match=error):
        mlp.replace(**options).fit(panel, h=2)


def test_training_requires_a_complete_window(mlp, panel):
    values = pl.when(pl.col("t") % 3 != 0).then("y")
    gapped = panel.replace(frame=panel.frame.with_columns(y=values))

    with pytest.raises(ValueError, match="No complete neural windows"):
        mlp.fit(gapped, h=2)


def test_early_stopping_requires_finite_validation_loss(mlp, panel):
    plan = pl.when(pl.col("t") >= 13).then(float("nan")).otherwise(1.0)
    invalid = panel.replace(frame=panel.frame.with_columns(plan=plan), known="plan")
    model = mlp.replace(early_stopping=zk.splits.holdout(3))

    with pytest.raises(ValueError, match="finite validation"):
        model.fit(invalid, h=2)


def test_poisson_requires_nonnegative_targets(mlp, panel):
    negative = panel.replace(frame=panel.frame.with_columns(-pl.col("y")))

    with pytest.raises(ValueError, match="non-negative"):
        mlp.replace(loss="poisson").fit(negative, h=2)


def test_point_loss_rejects_quantile_training(mlp, panel):
    with pytest.raises(ValueError, match="quantile"):
        mlp.fit(panel, 2, [0.1])


def test_point_loss_rejects_quantile_predictions(mlp, panel):
    fitted = mlp.fit(panel, h=2)

    with pytest.raises(ValueError, match="Point losses"):
        fitted.predict(panel, 2, [0.25, 0.75])


@pytest.fixture
def quantile_fit(mlp, panel):
    return mlp.replace(loss="quantile").fit(panel, 2, [0.25, 0.75])


def test_quantile_loss_cannot_sample_paths(quantile_fit, panel):
    with pytest.raises(ValueError, match="distribution"):
        quantile_fit.draw(panel, h=2, seed=123)


@pytest.mark.parametrize(
    "h,levels,error", [(3, None, "horizon"), (2, [0.15], "levels")], ids=["longer", "untrained"]
)
def test_quantile_forecast_requires_fitted_horizon_and_levels(
    quantile_fit, panel, h, levels, error
):
    with pytest.raises(ValueError, match=error):
        quantile_fit.predict(panel, h, levels)


@pytest.mark.parametrize(
    "options,error",
    [
        ({"loss": "invalid"}, "loss"),
        ({"scaler": "invalid"}, "scaler"),
        ({"context": 0}, "context"),
        ({"max_updates": 0}, "positive"),
        ({"dropout": 1}, "dropout"),
        ({"num_lr_decays": -1}, "num_lr_decays"),
        ({"hidden_size": 7, "n_heads": 2}, "multiple of n_heads"),
    ],
    ids=["loss", "scaler", "context", "updates", "dropout", "lr-decay", "head-width"],
)
def test_patchtst_invalid_options(options, error):
    with pytest.raises(ValueError, match=error):
        neural.PatchTST(**options)


@pytest.mark.parametrize(
    "options", [{"pool_sizes": ()}, {"downsample": (1, 2)}], ids=["empty", "mismatch"]
)
def test_nhits_invalid_pooling(options):
    with pytest.raises(ValueError, match="pool"):
        neural.NHITS(**options)


def test_missing_lightning_suggests_torch_extra(monkeypatch, mlp, panel):
    monkeypatch.delitem(sys.modules, "zukunft.models.neural.training", raising=False)
    monkeypatch.setitem(sys.modules, "lightning.pytorch", None)

    with pytest.raises(ImportError, match=r"zukunft\[torch\]"):
        mlp.fit(panel, h=2)


def test_time_llm_requires_transformers(monkeypatch, panel):
    monkeypatch.setitem(sys.modules, "transformers", None)

    with pytest.raises(ImportError, match="transformers"):
        neural.TimeLLM(**CPU).fit(panel, h=2)
