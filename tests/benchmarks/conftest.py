"""Use the same seeded inputs for each library."""

import pytest

import zukunft as zk


@pytest.fixture
def data(series):
    return zk.datasets.synthetic(n_series=series, length=365, h=14, seed=82)
