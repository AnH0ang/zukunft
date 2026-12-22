"""Forecasting inputs shared across integration tests."""

import pytest

import zukunft as zk


@pytest.fixture
def naive_forecaster():
    return zk.Forecaster({"last": zk.models.Naive()})


@pytest.fixture(scope="module")
def single_series():
    return zk.datasets.synthetic(n_series=1, length=12, h=2)


@pytest.fixture(scope="module")
def two_series():
    return zk.datasets.synthetic(n_series=2, length=30, h=2)


@pytest.fixture(scope="module")
def three_series():
    return zk.datasets.synthetic(n_series=3, length=30, h=2)
