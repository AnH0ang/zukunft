"""NeuralForecast CPU comparison with fixed update count."""

from neuralforecast import NeuralForecast, models

from ..suites import Cell
from .common import Data, Timed, time_call


def run(cell: Cell, data: Data) -> Timed:
    network = getattr(models, cell.model)(
        h=data.h,
        input_size=data.h * 2,
        max_steps=100,
        windows_batch_size=32,
        random_seed=82,
        accelerator="cpu",
        logger=False,
        enable_progress_bar=False,
        alias="pred",
        # PyTorch requires an integer StepLR interval. Both configurations
        # keep the initial rate through all 100 training updates.
        num_lr_decays=1 if cell.model in ("PatchTST", "TFT") else 3,
    )
    fc = NeuralForecast(models=[network], freq=1)
    train = data.train.drop("calendar")
    return time_call(lambda: fc.fit(df=train), lambda _: fc.predict())
