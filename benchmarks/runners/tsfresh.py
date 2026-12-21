"""tsfresh benchmark with its efficient parameter preset."""

from tsfresh import extract_features
from tsfresh.feature_extraction import EfficientFCParameters

from ..suites import Cell
from .common import Data, Timed, time_call


def run(cell: Cell, data: Data) -> Timed:
    source = data.train.drop("calendar").to_pandas()
    settings = EfficientFCParameters()
    return time_call(
        lambda: extract_features(
            source,
            column_id="unique_id",
            column_sort="ds",
            default_fc_parameters=settings,
            n_jobs=cell.threads,
            disable_progressbar=True,
        ),
        features=True,
    )
