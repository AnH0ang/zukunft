"""Fit NHITS on ten daily series and forecast the next two weeks on CPU."""

import pytest

import zukunft as zk


@pytest.mark.parametrize("series", [10])
@pytest.mark.parametrize("library", ["zukunft", "NeuralForecast"])
def test_nhits(benchmark, data, library):
    import torch

    torch.set_num_threads(1)
    if library == "zukunft":
        import lightning.pytorch  # noqa: F401 - exclude the lazy import from the first fit

        def setup():
            model = zk.models.NHITS(
                context=28, max_updates=20, batch_size=32, seed=82, device="cpu"
            )
            return (zk.Forecaster({"NHITS": model}),), {}

        def forecast(fc):
            return fc.forecast(data.train, h=data.h)

    else:
        from neuralforecast import NeuralForecast
        from neuralforecast.models import NHITS

        train = data.train.frame.drop_nulls("y").collect()

        def setup():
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
            return (NeuralForecast(models=[model], freq=data.train.freq),), {}

        def forecast(fc):
            fc.fit(df=train, id_col="id", time_col="time")
            return fc.predict()

    # Each warmup and measurement needs a fresh, untrained model.
    result = benchmark.pedantic(forecast, setup=setup)
    assert len(result) == len(data.test)
