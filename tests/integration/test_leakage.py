"""Only information available at the cutoff can affect a feature."""

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import zukunft as zk


@pytest.fixture
def delayed_panel():
    panel = zk.datasets.synthetic(2, length=12, h=2, freq="1i").panel
    return panel.replace(
        frame=panel.frame.with_columns(visits=pl.col("y"), price=pl.col("time")),
        observed="visits",
        delay={"visits": 2},
        known="price",
        lead={"price": 1},
    )


@pytest.mark.parametrize(
    "column, last_visible",
    [("y", 8), ("visits", 6), ("price", 9)],
)
def test_unavailable_values_do_not_change_features(delayed_panel, column, last_visible):
    features = [zk.lag("y", 1), zk.lag("visits", 2), pl.col("price").shift(-1).alias("tomorrow")]
    expected = delayed_panel.as_of(8).featurize(features).collect()
    replacement = pl.when(pl.col("time") > last_visible).then(999).otherwise(column)
    shuffled = delayed_panel.frame.reverse().with_columns(replacement.alias(column))

    result = delayed_panel.replace(frame=shuffled).as_of(8).featurize(features).collect()

    assert_frame_equal(result, expected)


def test_lagged_target_is_available(naive, demand, mean_regressor):
    direct = zk.models.Direct(mean_regressor, features=[zk.lag("y", 1)])
    models = {**naive.models, "direct": direct}

    zk.testing.check_leakage(zk.Forecaster(models), demand, h=2)


def test_shifted_lag_exposes_future_targets(demand, mean_regressor):
    leak = zk.lag("y", 1).shift(-1).alias("leak")
    model = zk.models.Direct(mean_regressor, features=[leak])

    with pytest.raises(AssertionError, match="leakage"):
        zk.testing.check_leakage(zk.Forecaster({"direct": model}), demand, h=2)
