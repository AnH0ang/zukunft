"""Fit NHITS on ten daily series and forecast the next two weeks on CPU."""

import pytest

import zukunft as zk


@pytest.mark.parametrize("library", ["zukunft", "NeuralForecast"])
def test_nhits(benchmark, library):
    import torch

    torch.set_num_threads(1)
    data = zk.datasets.synthetic(n_series=10, length=365, h=14, seed=82)

    def setup():
        if library == "zukunft":
            import lightning.pytorch  # noqa: F401 - exclude the lazy import from the first fit

            model = zk.models.NHITS(
                context=28, max_updates=20, batch_size=32, seed=82, device="cpu"
            )
            return (zk.Forecaster({"NHITS": model}), data.train), {}

        from neuralforecast import NeuralForecast
        from neuralforecast.models import NHITS

        model = NHITS(
            h=data.h,
            input_size=28,
            max_steps=20,
            windows_batch_size=32,
            random_seed=82,
            accelerator="cpu",
            logger=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        fc = NeuralForecast(models=[model], freq=data.train.freq)
        return (fc, data.train.frame.drop_nulls("y").collect()), {}

    def forecast(fc, train):
        if library == "zukunft":
            return fc.forecast(train, h=data.h)
        fc.fit(df=train, id_col="id", time_col="time")
        return fc.predict()

    # Each training round needs a fresh model, including the untimed warmup.
    result = benchmark.pedantic(forecast, setup=setup, warmup_rounds=1, rounds=5)
    assert len(result) == len(data.test)
