"""Test settings for optional numerical backends."""

import os
import warnings

import pytest

# The macOS wheels of Torch, sklearn and XGBoost can load distinct OpenMP
# runtimes. Running their worker pools together can crash the Python process.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")


@pytest.fixture
def lightning_warnings():
    with warnings.catch_warnings():
        # Spawning workers costs more than loading these tiny in-memory batches.
        warnings.filterwarnings(
            "ignore",
            message=r"The '(train|val)_dataloader' does not have many workers",
            category=UserWarning,
            module=r"lightning\.pytorch\.trainer\.connectors\.data_connector$",
        )
        # Lightning 2.6 still constructs Torch's deprecated LeafSpec.
        warnings.filterwarnings(
            "ignore",
            message=r"`isinstance\(treespec, LeafSpec\)` is deprecated",
            category=FutureWarning,
            module=r"lightning\.pytorch\.utilities\._pytree$",
        )
        yield
