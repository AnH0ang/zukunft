"""Keep feature matrices aligned when horizons share one ordered panel."""

import numpy as np
import polars as pl
import pytest

import zukunft as zk
from zukunft.models.tabular.frames import shared_features, validate_finite


class Record:
    def fit(self, X, y):
        self.X = X
        self.y = y

    def predict(self, X):
        if self.y.ndim == 2:
            return X[:, :1] + np.arange(1, self.y.shape[1] + 1)
        return X.sum(axis=1)


@pytest.fixture
def panel():
    frame = pl.DataFrame(
        {
            "id": ["b"] * 16 + ["a"] * 16,
            "t": list(range(16)) * 2,
            "y": range(1, 33),
            "obs": range(100, 132),
        }
    ).sample(fraction=1, shuffle=True, seed=18)
    return zk.Panel(
        frame, keys="id", time="t", target="y", freq="1i", observed="obs", delay={"obs": 1}
    ).as_of(11)


def test_direct_reuses_only_fixed_lags_and_their_dependents(panel):
    model = zk.models.Direct(
        Record(),
        block=2,
        features=[
            zk.lags("y", 1, 4),
            zk.lags("obs", 4, 5),
            (pl.col("t") % 7).alias("day"),
            (pl.col("day") + zk.lag("y", 4)).alias("fixed"),
            (pl.col("fixed") + zk.lag("obs", 4)).alias("changing"),
            pl.col("changing").rolling_mean(2).alias("rolling"),
        ],
    )
    fit = model.fit(panel, 4)
    for clamp in (2, 4):
        # A standalone matrix evaluates all expressions at this clamp.
        reference = model.training_frame(panel, step=clamp, h=4).collect()
        learner = fit.models[clamp, ()].point
        np.testing.assert_array_equal(learner.X, reference.select(fit.names).to_numpy())
        np.testing.assert_array_equal(learner.y, reference["y"].to_numpy())

    # A shorter requested horizon can end partway through a fitted block.
    full = fit.predict(panel, 4)
    assert full["pred"].to_list() == [640.5, 653.5, 637, 646.5, 496.5, 509.5, 493, 502.5]
    assert fit.predict(panel, 3).equals(full.filter(pl.col("t") < 15))


def test_direct_does_not_cache_random_excluded_or_scoped_expressions(panel):
    model = zk.models.Direct(
        Record(),
        features=[
            zk.lags("y", 1, 4),
            pl.col("t").shuffle().alias("random"),
            (pl.col("random") + 1).alias("derived"),
            (pl.col("t") * 2).alias("excluded"),
            zk.history(zk.lag("y", 1).mean().alias("average")),
        ],
        exclude=["excluded"],
    )
    columns = shared_features(panel, model.features, model.inputs(panel), model.plan(panel, 4))
    assert columns.columns == ["y_lag4"]
    assert not model.fit(panel, 4).future_rows


def test_direct_rolling_scale_recomputes_even_long_lags(panel):
    stage = zk.transforms.scale("mean_abs", window=3)
    scaled, _ = zk.transforms.fit_transforms([stage], panel)
    model = zk.models.Direct(Record(), features=[zk.lag("y", 5)])
    fit = model.fit(scaled, 4)
    assert not fit.future_rows
    for step in (1, 4):
        reference = model.training_frame(scaled, step=step, h=4).collect()
        learner = fit.models[step, ()].point
        np.testing.assert_allclose(learner.X[:, 0], reference["y_lag5"].to_numpy())


def test_multioutput_shifts_respect_null_keys_and_sparse_futures(panel):
    grid = panel.frame.with_columns(
        pl.lit("same").alias("store"),
        pl.when(pl.col("id") == "b").then(pl.col("id")).alias("id"),
    ).filter(~((pl.col("id") == "b").fill_null(False) & (pl.col("t") == 13)))
    p = panel.replace(frame=grid.reverse(), keys=["store", "id"])
    model = zk.models.MultiOutput(Record(), features=[zk.lag("y", 1)], history=4, by="id")
    fit = model.fit(p, 3)
    assert fit.models[1, (None,)].point.y.tolist() == [[25, 26, 27], [26, 27, 28]]
    assert fit.models[1, ("b",)].point.y.tolist() == [[9, 10, 11], [10, 11, 12]]
    assert fit.predict(p, 3).select("id", "t", "pred").rows() == [
        (None, 12, 29),
        (None, 13, 30),
        (None, 14, 31),
        ("b", 12, 13),
        ("b", 14, 15),
    ]


def test_chunked_validation_accepts_null_but_rejects_nonfinite_values():
    frame = pl.DataFrame({"n": [1], "x": [1.0], "y": [2.0]})
    chunk = pl.DataFrame({"n": [2], "x": [None], "y": [float("inf")]}, schema=frame.schema)
    inputs = pl.concat([frame, chunk])
    validate_finite(inputs, ["n", "x"])
    with pytest.raises(ValueError, match="not finite"):
        validate_finite(inputs, ["n", "x", "y"])
