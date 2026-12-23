"""Forecast-row lag gathers and feedback match the full recursive feature plan."""

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import zukunft as zk
from zukunft.features import RecursiveFeatures, feature_names, featurize


@pytest.fixture
def panel():
    rows = pl.DataFrame(
        {
            "store": [1] * 16 + [2] * 9,
            "item": [None] * 7 + ["a"] * 9 + ["a"] * 9,
            "time": [*range(3, 10), *range(1, 10), *range(1, 10)],
            "y": [float(x) for x in range(25)],
            "meter": range(100, 125),
        }
    ).sample(fraction=1, shuffle=True, seed=2)
    # Two short series exercise both negative indices and crossing a key boundary.
    rows = rows.filter((pl.col("store") != 1) | (pl.col("time") >= 3))
    return zk.Panel(
        rows,
        keys=["store", "item"],
        time="time",
        target="y",
        observed="meter",
        delay={"meter": 1},
        freq="1i",
    ).as_of(5)


@pytest.mark.parametrize("lookback", [None, 4])
def test_forecast_rows_respect_held_inputs_and_short_series(panel, lookback):
    features = [
        zk.lags("y", 1, 4),
        zk.lags("meter", 1, 4),
        (zk.lag("y", 1) - zk.lag("meter", 1)).alias("diff"),
        (pl.col("diff") * 2).alias("twice"),
    ]
    lagged = compare_with_full_plan(panel, features, lookback)
    assert lagged.frame.height == 3 * 4


@pytest.mark.parametrize("rolling", [False, True])
def test_calendar_features_keep_their_full_series_context(panel, rolling):
    value = zk.lag("y", 1)
    if rolling:
        value = value.rolling_mean(2)
    features = [
        *zk.fourier("time", 4, 1),
        (pl.col("time_sin1") + pl.col("time_cos1")).alias("calendar"),
        (value + pl.col("calendar")).alias("combined"),
        (pl.col("combined") * 2).alias("twice"),
    ]
    compare_with_full_plan(panel, features)


def test_scoped_reductions_see_each_new_prediction(panel):
    value = zk.lag("y", 1)
    features = [
        zk.window([value.mean().alias("mean"), value.sum().alias("total")], 3),
        zk.across(pl.col("mean").mean().alias("market"), by="store"),
        (pl.col("total") - pl.col("market")).alias("contrast"),
    ]
    compare_with_full_plan(panel, features)


def test_chained_windows_retain_only_rows_needed_by_the_first_forecast(panel):
    features = [
        zk.window(zk.lag("y", 2).mean().alias("mean"), 3),
        (pl.col("mean") * 2).alias("twice"),
        zk.window(pl.col("twice").sum().alias("total"), "3i"),
    ]
    lagged = compare_with_full_plan(panel, features)
    # Two trailing windows of length three require four preceding lag rows.
    # The first two series only have three historical rows each.
    assert lagged.frame.height == 3 * 4 + 3 + 3 + 4


def test_across_needs_only_one_step_for_a_common_cutoff(panel):
    features = [zk.across(zk.lag("y", 1).mean().alias("market"), by="store")]
    lagged = compare_with_full_plan(panel, features)
    assert lagged.frame.height == 3 * 4


def test_staggered_origins_keep_other_series_history_in_cross_section(panel):
    frame = panel.frame.with_columns(
        y=pl.when((pl.col("time") < 5) | (pl.col("store") == 2)).then("y")
    )
    staggered = panel.replace(frame=frame, cutoff="series")
    features = [zk.across(zk.lag("y", 1).mean().alias("market"))]
    compare_with_full_plan(staggered, features)


@pytest.mark.parametrize("kind", ["missing-series", "duplicate-step"])
def test_incomplete_grids_cannot_use_contiguous_lag_offsets(panel, kind):
    grid = panel.indexed().drop("cutoff").collect()
    if kind == "missing-series":
        grid = grid.filter((pl.col("store") == 2) | (pl.col("__step") <= 0))
    else:
        grid = grid.with_columns(pl.col("__step").replace(3, 2))
    assert RecursiveFeatures.prepare(panel, grid, [zk.lag("y", 1)], 4) is None


def compare_with_full_plan(panel, features, lookback=None):
    grid = panel.indexed().filter(pl.col("__step") <= 4).drop("cutoff").collect()
    lagged = RecursiveFeatures.prepare(panel, grid, features, 4, lookback)
    assert lagged is not None

    names = [*panel.keys, panel.time, *feature_names(features)]
    for step in range(1, 5):
        indices = (grid["__step"] == step).arg_true()
        expected = (
            featurize(panel.replace(frame=grid), features, observed_step=step, ordered=True)
            .gather(indices)
            .select(names)
            .collect()
        )
        assert_frame_equal(lagged.rows(names, step), expected)
        predictions = pl.Series("pred", [step * 1.0, step * 2.0, step * 3.0])
        lagged.update(step, 4, predictions)
        grid = grid.with_columns(grid["y"].scatter(indices, predictions))
    return lagged


def test_held_rolling_observations_keep_the_original_cutoff(panel):
    class FirstFeature:
        def fit(self, X, y):
            pass

        def predict(self, X):
            return X[:, 0]

    model = zk.models.Recursive(
        FirstFeature(),
        features=[zk.lag("meter", 1).rolling_mean(2).alias("recent")],
        observed="hold",
        lookback=3,
    )

    result = model.fit(panel, 4).predict(panel, 4)

    assert result["pred"].to_list() == [100.5] * 4 + [109.5] * 4 + [118.5] * 4


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_numeric_feedback_preserves_nulls_dtype_and_column_order(panel, dtype):
    class Predict:
        def fit(self, X, y):
            pass

        def predict(self, X):
            assert X.dtype == dtype
            assert X.flags.c_contiguous
            return np.nan_to_num(X[:, 0], nan=10.0) + X[:, 1]

    model = zk.models.Recursive(Predict(), features=zk.lags("y", 4, 1), dtype=dtype, dropna=False)
    result = model.fit(panel, 4).predict(panel, 4)
    # First series has only three observations. Lag 4 is null at the
    # first step, then reads 0, 1 and 2 as lag 1 feeds back predictions.
    assert result["pred"].head(4).to_list() == [12, 12, 13, 15]


@pytest.mark.filterwarnings("error:invalid value encountered in cast")
def test_integer_matrix_converts_only_known_lags(panel):
    class Predict:
        def fit(self, X, y):
            pass

        def predict(self, X):
            assert X.dtype == np.int32
            return X[:, 0] + 1

    model = zk.models.Recursive(Predict(), features=zk.lags("y", 1), dtype=np.int32)
    result = model.fit(panel, 4).predict(panel, 4)
    assert result["pred"].head(4).to_list() == [3, 4, 5, 6]


def test_nonfinite_feedback_is_rejected(panel):
    class Nonfinite:
        def fit(self, X, y):
            pass

        def predict(self, X):
            return np.full(len(X), np.nan)

    fitted = zk.models.Recursive(Nonfinite(), features=zk.lags("y", 1)).fit(panel, 4)
    with pytest.raises(ValueError, match="not finite"):
        fitted.predict(panel, 4)


def test_volatile_features_and_rolling_scales_use_the_full_plan(panel):
    grid = panel.indexed().drop("cutoff").collect()
    random = pl.col("time").shuffle().alias("random")
    assert RecursiveFeatures.prepare(panel, grid, [random], 4) is None
    average = zk.lag("y", 1).mean().alias("avg")
    assert RecursiveFeatures.prepare(panel, grid, [zk.history(average)], 4) is None
    assert RecursiveFeatures.prepare(panel, grid, [zk.window(average, 2)], 4, 3) is None

    stage = zk.transforms.scale("mean_abs", window=2)
    scaled, _ = zk.transforms.fit_transforms([stage], panel)
    grid = scaled.indexed().drop("cutoff").collect()
    assert RecursiveFeatures.prepare(scaled, grid, zk.lags("y", 1), 4) is None
