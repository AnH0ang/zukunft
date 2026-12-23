"""Compute ten summary statistics per series."""

import numpy as np
import polars as pl
import pytest

import zukunft as zk


@pytest.fixture(scope="module")
def values(panel):
    return panel.frame.select("id", "y").collect()


def check_summaries(result, values):
    expected = values.group_by("id").agg(pl.mean("y")).sort("id")
    assert result.shape == (len(expected), 10)
    assert np.isfinite(result.to_numpy()).all()
    np.testing.assert_allclose(result["y__mean"], expected["y"])


@pytest.mark.benchmark(group="minimal")
def test_zukunft_minimal(benchmark, values):
    features = zk.ts.minimal("y")
    result = benchmark(lambda: values.group_by("id").agg(features))
    check_summaries(result.sort("id").drop("id"), values)


@pytest.mark.benchmark(group="minimal")
def test_tsfresh_minimal(benchmark, values):
    from tsfresh import extract_features
    from tsfresh.feature_extraction import MinimalFCParameters

    result = benchmark(
        extract_features,
        values.to_pandas(),
        column_id="id",
        default_fc_parameters=MinimalFCParameters(),
        n_jobs=0,
        disable_progressbar=True,
    )
    check_summaries(result.sort_index(), values)
