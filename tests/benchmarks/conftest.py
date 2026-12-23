"""Deterministic panels, materialized before the timed operation."""

import pytest

import zukunft as zk


@pytest.fixture(scope="module", params=[10, 100], ids=lambda n: f"{n}-series")
def daily(request):
    return zk.datasets.synthetic(n_series=request.param, length=365, h=14, season=7, seed=82)


@pytest.fixture(scope="module", params=[10, 1000], ids=lambda n: f"{n}-series")
def panel(request):
    return zk.datasets.synthetic(n_series=request.param, length=365, seed=82).panel
