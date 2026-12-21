"""tsfresh benchmark with its efficient parameter preset."""

from tsfresh import extract_features
from tsfresh.feature_extraction import EfficientFCParameters

from ..suites import Cell
from .common import Data, Workload


def prepare(cell: Cell, data: Data) -> Workload:
    source = data.train.drop("calendar").to_pandas()
    settings = EfficientFCParameters()
    return lambda: extract_features(
        source,
        column_id="unique_id",
        column_sort="ds",
        default_fc_parameters=settings,
        n_jobs=cell.threads,
        disable_progressbar=True,
    )
