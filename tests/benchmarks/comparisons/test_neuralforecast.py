"""Fit a fresh NHITS network for every measurement, including warm-ups."""

import pytest

import zukunft as zk

pytestmark = pytest.mark.parametrize("daily", [10], indirect=True, ids=["10-series"])


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    import torch

    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.benchmark(group="nhits")
def test_zukunft_nhits(benchmark, daily, train, score):
    import lightning.pytorch  # noqa: F401 - exclude the lazy import from the fit

    history = daily.panel.replace(frame=train)
    model = zk.models.NHITS(context=28, max_updates=20, batch_size=32, seed=82, device="cpu")
    fc = zk.Forecaster({"NHITS": model})
    result = benchmark(fc.forecast, history, h=daily.h)
    score(result)


@pytest.mark.benchmark(group="nhits")
def test_neuralforecast_nhits(benchmark, daily, train, score):
    from neuralforecast import NeuralForecast
    from neuralforecast.models import NHITS

    def fit_predict():
        model = NHITS(
            h=daily.h,
            input_size=28,
            max_steps=20,
            val_check_steps=20,
            windows_batch_size=32,
            random_seed=82,
            accelerator="cpu",
            logger=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        fc = NeuralForecast(models=[model], freq=daily.panel.freq)
        fc.fit(df=train, id_col="id", time_col="time")
        return fc.predict()

    result = benchmark(fit_predict)
    score(result, "NHITS")
