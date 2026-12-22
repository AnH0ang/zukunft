"""Fit NHITS on ten daily series and forecast the next two weeks on CPU."""

import zukunft as zk


class Neural:
    params = ("zukunft", "NeuralForecast")
    param_names = ("library",)
    number = 1  # Start each fit with a fresh model from setup.
    timeout = 180

    def setup(self, library):
        import torch

        torch.set_num_threads(1)
        data = zk.datasets.synthetic(n_series=10, length=365, h=14, seed=82)
        self.h = data.h
        if library == "zukunft":
            import lightning.pytorch  # noqa: F401 - exclude the lazy import from the first fit

            model = zk.models.NHITS(
                context=28, max_updates=20, batch_size=32, seed=82, device="cpu"
            )
            self.fc = zk.Forecaster({"NHITS": model})
            self.train = data.train
        else:
            from neuralforecast import NeuralForecast
            from neuralforecast.models import NHITS

            model = NHITS(
                h=self.h,
                input_size=28,
                max_steps=20,
                windows_batch_size=32,
                random_seed=82,
                accelerator="cpu",
                logger=False,
                enable_progress_bar=False,
                enable_model_summary=False,
            )
            self.fc = NeuralForecast(models=[model], freq=data.train.freq)
            self.train = data.train.frame.drop_nulls("y").collect()

    def time_forecast(self, library):
        if library == "zukunft":
            return self.fc.forecast(self.train, h=self.h)
        self.fc.fit(df=self.train, id_col="id", time_col="time")
        return self.fc.predict()
