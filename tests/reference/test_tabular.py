"""MLForecast 1.1.0, CoreForecast 0.0.20 and LightGBM 4.7.0 reference values."""

from __future__ import annotations

from math import nan

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import zukunft as zk

ID = ["unique_id", "ds"]
M4_DAILY_HORIZON = 14


def sample_panel(series) -> zk.Panel:
    rows = pl.concat(
        pl.DataFrame({"unique_id": i, "ds": range(100 - len(y), 100), "y": np.asarray(y, float)})
        for i, y in enumerate(series)
    ).sample(fraction=1, shuffle=True, seed=12)
    return zk.Panel(rows, keys="unique_id", time="ds", target="y", freq="1i")


@pytest.fixture
def panel():
    return sample_panel([[4, 2, 7, 5, 8, 2, 9, 5, 8], [12, 11, 8, 12, 16, 19, 7, 13, 16, 17]])


def make_features(direct: bool = False) -> list[pl.Expr]:
    lag = zk.lag("y", 1)
    features = [lag.alias("lag1")]
    if not direct:
        features.extend(
            [
                zk.lag("y", 7).alias("lag7"),
                (lag.cum_sum() / lag.cum_count()).alias("expanding_mean"),
            ]
        )
    return [
        *features,
        lag.rolling_mean(7).alias("rolling_mean"),
        lag.rolling_std(7).alias("rolling_std"),
    ]


def test_mlforecast_features(panel) -> None:
    # MLForecast.preprocess(dropna=False) keeps warm-up rows for both series.
    gap = [nan] * 7
    expected = {
        "lag1": [nan, 4, 2, 7, 5, 8, 2, 9, 5, nan, 12, 11, 8, 12, 16, 19, 7, 13, 16],
        "lag7": [*gap, 4, 2, *gap, 12, 11, 8],
        "expanding_mean": [
            nan, 4, 3, 13 / 3, 4.5, 5.2, 14 / 3, 37 / 7, 5.25,
            nan, 12, 11.5, 31 / 3, 10.75, 11.8, 13, 85 / 7, 12.25, 38 / 3,
        ],
        "rolling_mean": [*gap, 37 / 7, 38 / 7, *gap, 85 / 7, 86 / 7, 13],
        "rolling_std": [
            *gap,
            2.81154084174,
            2.76026223737,
            *gap,
            4.22013315069,
            4.2314018841,
            4.39696865276,
        ],
    }  # fmt: skip
    actual = panel.featurize(make_features()).sort(ID).select(*expected).collect()
    assert_frame_equal(actual, pl.DataFrame(expected).fill_nan(None), rel_tol=1e-10, abs_tol=0)


@pytest.mark.parametrize(
    "stage, expected",
    [
        (
            zk.transforms.scale("standard", by="unique_id"),
            [
                -0.633750222298, -1.44857193668, 0.588482349276, -0.226339365106,
                0.995893206468, -1.44857193668, 1.40330406366, -0.226339365106, 0.995893206468,
                -11 / 37, -21 / 37, -51 / 37, -11 / 37, 29 / 37,
                59 / 37, -61 / 37, -1 / 37, 29 / 37, 39 / 37,
            ],
        ),
        (
            zk.transforms.scale("minmax", by="unique_id"),
            [
                2 / 7, 0, 5 / 7, 3 / 7, 6 / 7, 0, 1, 3 / 7, 6 / 7,
                5 / 12, 1 / 3, 1 / 12, 5 / 12, 0.75, 1, 0, 0.5, 0.75, 5 / 6,
            ],
        ),
        (zk.transforms.diff(7), [nan] * 7 + [1, 6] + [nan] * 7 + [1, 5, 9]),
    ],
    ids=["standard", "minmax", "diff-7"],
)  # fmt: skip
def test_mlforecast_transforms(panel, stage, expected) -> None:
    scaled, _ = zk.transforms.fit_transforms([stage], panel)
    actual = scaled.frame.select(*ID, "y").sort(ID).collect()
    np.testing.assert_allclose(actual["y"], expected, rtol=1e-10, atol=0, equal_nan=True)


@pytest.fixture(scope="module")
def signals():
    rng = np.random.default_rng(137)
    return [rng.integers(1, 20, size=44 + i) + 3 * i for i in range(2)]


@pytest.fixture
def weekly_panel():
    rng = np.random.default_rng(137)
    histories = []
    for i in range(3):
        t = np.arange(44 + i)
        y = (i + 1) * np.sin(2 * np.pi * t / 7) + rng.normal(size=len(t)) + 0.08 * t + 5 * i
        histories.append(y)
    return sample_panel(histories)


@pytest.mark.parametrize(
    "strategy, expected",
    [
        (
            zk.models.Recursive,
            [
                [3.947412, 4.824800, 4.225072, 4.056431, 4.056431, 3.783409, 4.056431],
                [9.447689, 8.587556, 6.279747, 8.127665, 8.127665, 9.138823, 9.447689],
                [13.603313, 13.603313, 11.215604, 13.603313, 13.603313, 13.603313, 13.603313],
            ],
        ),
        (
            zk.models.Direct,
            [
                [3.275603, 3.497613, 4.837666, 5.140188, 3.790278, 2.965021, 3.541397],
                [8.647222, 7.895349, 7.583625, 7.89147, 7.895223, 9.173902, 8.618637],
                [12.882912, 12.327476, 11.893207, 11.404265, 11.554556, 12.386727, 12.570371],
            ],
        ),
    ],
    ids=["recursive", "direct"],
)
def test_mlforecast_lightgbm(weekly_panel, strategy, expected) -> None:
    backend = pytest.importorskip("lightgbm")
    estimator = backend.LGBMRegressor(
        n_estimators=25,
        num_leaves=12,
        verbosity=-1,
        random_state=137,
        n_jobs=1,
        force_col_wise=True,
    )
    model = strategy(estimator, features=make_features(direct=strategy is zk.models.Direct))

    actual = zk.Forecaster({strategy.__name__: model}).forecast(weekly_panel, 7).sort(ID)

    assert actual.select(ID).rows() == [(i, t) for i in range(3) for t in range(100, 107)]
    np.testing.assert_allclose(actual["pred"].to_numpy().reshape(3, 7), expected, rtol=1e-6, atol=0)


def test_direct_expanding_mean_stays_at_origin(panel) -> None:
    # MLForecast 1.1.0 adds the last observation again at each prediction
    # step. Zukunft uses MLForecast's first-step value at every horizon.
    class MeanRegressor:
        def fit(self, X, y):
            return self

        def predict(self, X):
            return X[:, 0]

    lag = zk.lag("y", 1)
    feature = (lag.cum_sum() / lag.cum_count()).alias("expanding_mean")
    model = zk.models.Direct(MeanRegressor(), features=[feature])
    actual = zk.Forecaster({"mean": model}).forecast(panel, 4).sort(ID)
    np.testing.assert_array_equal(actual["pred"], np.repeat(np.float32([50 / 9, 13.1]), 4))


@pytest.mark.parametrize(
    "method, intervals",
    [
        (
            "distribution",
            [
                [10, 10.8, 25.2, 26],
                [12, 13.8, 22.2, 24],
                [9.7, 12.8, 23.2, 26.3],
                [12, 12.8, 23.2, 24],
                [-7.1, -3.2, 15.2, 19.1],
                [0.7, 1.8, 10.2, 11.3],
                [-2.4, 1.8, 10.2, 14.4],
                [-3.4, -1.4, 13.4, 15.4],
            ],
        ),
        (
            "error",
            [
                [10, 10.6, 25.4, 26],
                [12, 13.6, 22.4, 24],
                [9.4, 12.6, 23.4, 26.6],
                [12, 12.6, 23.4, 24],
                [-7.2, -3.4, 15.4, 19.2],
                [0.4, 1.6, 10.4, 11.6],
                [-2.8, 1.6, 10.4, 14.8],
                [-3.8, -1.8, 13.8, 15.8],
            ],
        ),
    ],
    ids=["distribution", "error"],
)
def test_mlforecast_conformal(method, intervals, signals) -> None:
    # MLForecast.cross_validation with a lag-one regressor and refit=False.
    errors = [
        [10, 3, -2, 6],
        [0, -3, -5, -2],
        [-5, 1, -5, -3],
        [-3, -5, 11, 3],
        [8, 6, 8, 6],
        [-7, -1, -12, -6],
        [8, -6, -1, -1],
        [-8, 4, 6, -3],
        [5, 13, -1, 5],
        [7, 4, 1, 7],
        [-5, 5, 5, 9],
        [-18, -4, -18, -13],
        [13, 2, -4, 7],
        [-10, 1, -3, -6],
        [1, 8, 12, -6],
        [14, 1, 0, 9],
        [-9, 9, 8, 0],
        [-8, 2, -4, 3],
        [-8, 5, -2, 3],
        [1, 2, 3, -13],
    ]
    method_spec = zk.uncertainty.conformal(cv=10, by="unique_id", method=method)
    fc = zk.Forecaster({"last": zk.models.Naive()}, uncertainty=method_spec)
    fit = fc.fit(sample_panel(signals), 4, quantiles=zk.interval(0.6, 0.8))
    scores = fit.state["conformal"].sort(ID)
    assert scores.select(*ID, "cutoff").rows() == [
        (i, cutoff + step, cutoff)
        for i in range(2)
        for cutoff in range(59, 99, 4)
        for step in range(1, 5)
    ]
    np.testing.assert_allclose(
        scores["error"].to_numpy().reshape(-1, 4), errors, rtol=1e-10, atol=0
    )
    actual = fit.predict().sort(ID)
    assert actual.select(ID).rows() == [(i, t) for i in range(2) for t in range(100, 104)]
    np.testing.assert_allclose(actual["pred"], [18] * 4 + [6] * 4, rtol=1e-8, atol=0)
    bounds = actual.select("q0.1", "q0.2", "q0.8", "q0.9")
    np.testing.assert_allclose(bounds.to_numpy(), intervals, rtol=1e-8, atol=0)


class Capture:
    def fit(self, X, y):
        self.X = X
        self.y = y
        self.future = []

    def predict(self, X):
        self.future.append(X.copy())
        return X[:, 1]


@pytest.fixture(scope="module")
def m4_daily(signals):
    series = [7 * signals[0][:21], 7 * signals[1][:22]]
    grid = sample_panel(series).extend(M4_DAILY_HORIZON)
    calendar = (pl.col("ds") % 7).cast(pl.Float64)
    panel = grid.replace(frame=grid.frame.with_columns(calendar=calendar), known="calendar")
    return series, panel.as_of(99)


@pytest.fixture(scope="module")
def direct_fit(m4_daily):
    _, panel = m4_daily
    first = zk.lag("y", 1)
    rolling = first.rolling_mean(7).alias("rolling_mean_7")
    spec = zk.models.Direct(Capture(), features=[first, first.shift(1).alias("lag2"), rolling])
    fitted = spec.fit(panel, M4_DAILY_HORIZON)
    fitted.predict(panel, M4_DAILY_HORIZON)
    return fitted


def assert_training_inputs(learner, series, step):
    # MLForecast's training matrices share lag columns across horizons.
    # Only the target and its calendar feature advance with the horizon.
    means = [
        [67, 69, 64, 68, 69, 63, 59, 66, 59, 54, 49, 44, 52, 57],
        [92, 96, 106, 98, 101, 92, 93, 97, 90, 73, 85, 73, 86, 90, 78],
    ]
    train = []
    targets = []
    for y, mean in zip(series, means, strict=True):
        target = y[6 + step :]
        n = len(target)
        calendar = np.arange(100 - n, 100) % 7
        train.extend(zip(calendar, y[6 : 6 + n], y[5 : 5 + n], mean[:n], strict=True))
        targets.extend(target)
    np.testing.assert_array_equal(learner.X, train)
    np.testing.assert_array_equal(learner.y, targets)


@pytest.mark.parametrize("step", range(1, M4_DAILY_HORIZON + 1), ids=lambda step: f"step-{step}")
def test_m4_daily_direct_inputs(m4_daily, direct_fit, step) -> None:
    series, _ = m4_daily
    learner = direct_fit.models[step, ()].point
    assert_training_inputs(learner, series, step)

    # MLForecast fixes both lags at the forecast origin for every horizon.
    day = (99 + step) % 7
    expected = [[day, 126, 70, 64], [day, 77, 70, 78]]
    np.testing.assert_array_equal(np.concatenate(learner.future), expected)


def test_m4_daily_recursive_inputs(m4_daily) -> None:
    series, panel = m4_daily
    rolling = zk.lag("y", 1).rolling_mean(7).alias("rolling_mean_7")
    spec = zk.models.Recursive(Capture(), features=[zk.lags("y", 1, 2), rolling], lookback=7)

    fitted = spec.fit(panel, M4_DAILY_HORIZON)
    fitted.predict(panel, M4_DAILY_HORIZON)

    learner = fitted.models[1, ()].point
    assert_training_inputs(learner, series, step=1)
    means = [(64, 78), (77, 84), (88, 79), (102, 84), (118, 78), (118, 76)] + [(126, 77)] * 8
    expected = [
        [(100 + offset) % 7, latest, latest if offset else 70, mean]
        for offset, pair in enumerate(means)
        for latest, mean in zip((126, 77), pair, strict=True)
    ]
    np.testing.assert_array_equal(np.concatenate(learner.future), expected)
