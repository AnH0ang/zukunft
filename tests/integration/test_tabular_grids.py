"""Keep feature matrices aligned when horizons share one ordered panel."""

import numpy as np
import polars as pl
import pytest

import zukunft as zk
from zukunft.features.plan import shared_features
from zukunft.models.tabular.frames import validate_finite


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


def test_direct_scans_once_across_blocks_and_reuses_future_rows(panel):
    rows = panel.frame.collect()
    future = rows.filter(pl.col("t") > panel.cutoff)
    scanned = []

    def count_rows(batch):
        scanned.append(batch.height)
        return batch

    training = panel.replace(frame=rows.lazy().map_batches(count_rows))
    model = zk.models.Direct(
        Record(), features=[zk.window(zk.lag("y", 4).mean().alias("week"), 7), zk.lag("y", 1)]
    )
    fitted = model.fit(training, 4)
    assert sum(scanned) == rows.height
    result = fitted.predict(training, 4)
    assert fitted.covers_future(training, 4, future)
    assert result.select("id", "t").equals(future.select("id", "t"))
    assert sum(scanned) == rows.height


def test_direct_does_not_cache_random_excluded_or_changing_expressions(panel):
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


@pytest.mark.parametrize("weighted", [False, True])
def test_multioutput_drops_incomplete_windows_even_when_inputs_allow_nulls(panel, weighted):
    rows = panel.frame.filter((pl.col("id") == "b") | (pl.col("t") < 2))
    # A weight reduction sees both series before incomplete target windows are dropped.
    weight = pl.col("_zk_target_1").count() if weighted else None
    model = zk.models.MultiOutput(Record(), features=[zk.lag("y", 1)], dropna=False, weight=weight)
    frame = model.training_frame(panel.replace(frame=rows), h=4).collect()
    assert frame["id"].to_list() == ["b"] * 9
    assert frame.select(model.targets(panel, 4)).rows() == [
        tuple(range(i, i + 4)) for i in range(1, 10)
    ]
    if weighted:
        assert frame["_zk_weight"].to_list() == [1 + 11] * 9


def test_chunked_validation_accepts_null_but_rejects_nonfinite_values():
    frame = pl.DataFrame({"n": [1], "x": [1.0], "y": [2.0]})
    chunk = pl.DataFrame({"n": [2], "x": [None], "y": [float("inf")]}, schema=frame.schema)
    inputs = pl.concat([frame, chunk])
    validate_finite(inputs, ["n", "x"])
    with pytest.raises(ValueError, match="not finite"):
        validate_finite(inputs, ["n", "x", "y"])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_one_hot_matrix_keeps_column_order_and_distinguishes_unseen_from_null(panel, dtype):
    rows = panel.frame.with_columns(
        event=(pl.col("t") % 2 == 0),
        empty=pl.lit(None, dtype=pl.String),
        price=pl.col("t") * 2,
        region=pl.col("id").cast(pl.Categorical),
    )
    labeled = panel.replace(frame=rows, known=["event", "empty", "price", "region"])
    spec = zk.models.Direct(Record(), dropna=False, dtype=dtype)
    fitted = spec.fit(labeled, 1)
    model = fitted.models[1, ()]
    assert model.encoder.columns == ["event", "event", "price", "region", "region"]
    assert model.point.X[0].tolist() == [0, 1, 0, 1, 0]

    frame = pl.DataFrame(
        {
            "event": [None, False, True],
            "empty": [None, "new", None],
            "price": [4, 5, 6],
            "region": ["b", None, "c"],
        }
    ).with_columns(pl.col("region").cast(pl.Categorical))
    X, unseen = model.encoder.encode(frame)
    assert X.dtype == dtype and X.flags.c_contiguous
    np.testing.assert_array_equal(
        X, [[np.nan, np.nan, 4, 0, 1], [1, 0, 5, np.nan, np.nan], [0, 1, 6, np.nan, np.nan]]
    )
    assert unseen.to_list() == [0, 1, 1]


def test_direct_shares_only_complete_invariant_scopes(panel):
    lag = zk.lag("y", 4)
    model = zk.models.Direct(
        Record(),
        features=[
            zk.window([lag.mean().alias("mean"), lag.max().alias("peak")], 3),
            zk.across(pl.col("peak").mean().alias("market")),
            zk.history(pl.col("mean").last().alias("baseline")),
            (pl.col("market") - pl.col("baseline")).alias("contrast"),
            zk.window([lag.min().alias("low"), zk.lag("y", 1).sum().alias("dynamic")], 2),
            zk.history([lag.sum().alias("sum"), lag.count().alias("unused")]),
        ],
        exclude=["unused"],
    )
    fit = model.fit(panel, 4)
    shared = shared_features(panel, model.features, fit.names, fit.plan)
    assert shared.columns == ["mean", "peak", "market", "baseline", "contrast"]
    for step in (1, 4):
        rows = model.training_frame(panel, step=step, h=4).collect()
        np.testing.assert_array_equal(
            fit.models[step, ()].point.X, rows.select(fit.names).to_numpy().astype(np.float32)
        )


def test_custom_scope_keeps_labels_aligned_and_skips_horizon_cache(panel):
    class Reverse(zk.features.Scope):
        def reduce(self, frame, panel):
            return frame.with_columns(self.expressions).reverse()

    spec = zk.models.Direct(
        Record(),
        features=[
            zk.lag("y", 4),
            Reverse(pl.col("t").alias("time_copy")),
            pl.col("time_copy").shift(1).alias("prior"),
        ],
    )
    fit = spec.fit(panel, 4)
    assert not fit.future_rows
    for step in (1, 4):
        model = fit.models[step, ()].point
        np.testing.assert_array_equal(model.X[:, 0], model.y - 4)
        np.testing.assert_array_equal(model.X[:, 1], np.tile(np.arange(4, 12), 2))
        np.testing.assert_array_equal(model.X[:, 2], model.X[:, 1] - 1)


def test_python_callback_runs_in_each_series_in_time_order(panel):
    expr = pl.col("t").map_batches(lambda s: s - s.first(), return_dtype=pl.Int64).alias("age")
    shuffled = panel.replace(frame=panel.frame.reverse().collect())
    values = shuffled.featurize([expr]).collect()
    assert values["age"].to_list() == list(range(16)) * 2
    fit = zk.models.Direct(Record(), features=[expr]).fit(shuffled, 4)
    assert not fit.future_rows
    np.testing.assert_array_equal(fit.models[4, ()].point.X[:, 0], np.tile(np.arange(12), 2))
