"""Shared training rows and out-of-sample checks for paired benchmarks."""

import pytest
from polars.testing import assert_frame_equal


@pytest.fixture(scope="module")
def train(daily):
    return daily.train.frame.drop_nulls("y").collect()


@pytest.fixture
def score(benchmark, daily):
    """Match predictions to the holdout without depending on another test's results."""

    def check(result, column="pred", *, actual=daily.test):
        predicted = result.sort("id", "time")
        observed = actual.sort("id", "time")
        assert_frame_equal(predicted.select("id", "time"), observed.select("id", "time"))
        error = predicted[column] - observed["y"]
        assert error.is_finite().all(ignore_nulls=False)
        benchmark.extra_info.update(mae=error.abs().mean(), rmse=error.pow(2).mean() ** 0.5)

    return check
