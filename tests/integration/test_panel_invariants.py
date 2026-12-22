"""Features at the cutoff must ignore unavailable observations."""

import polars as pl
from polars.testing import assert_frame_equal

import zukunft as zk


def test_shuffling_and_changing_unavailable_values_preserves_features():
    panel = zk.datasets.synthetic(2, length=12, h=2, freq="1i").panel
    panel = panel.replace(
        frame=panel.frame.with_columns(visits=pl.col("y"), price=pl.col("time")),
        observed="visits",
        delay={"visits": 2},
        known="price",
        lead={"price": 1},
    )
    changed = panel.frame.reverse().with_columns(
        y=pl.when(pl.col("time") > 8).then(999).otherwise("y"),
        visits=pl.when(pl.col("time") > 6).then(999).otherwise("visits"),
        price=pl.when(pl.col("time") > 9).then(999).otherwise("price"),
    )
    features = [zk.lag("y", 1), zk.lag("visits", 2), pl.col("price").shift(-1).alias("tomorrow")]
    expected = panel.as_of(8).featurize(features).collect()

    actual = panel.replace(frame=changed).as_of(8).featurize(features).collect()

    assert_frame_equal(actual, expected)
