"""Panel availability, transform inversion, and recursive forecasting."""

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import zukunft as zk


def make_example(seed):
    p = zk.datasets.synthetic(n_series=3, length=22, h=5, seed=seed, freq="1i").panel
    return p.replace(
        frame=p.frame.with_columns(observed=pl.col("y") * 3, known=pl.col("time") * 2),
        observed="observed",
        known="known",
        lead={"known": 4},
        delay={"observed": 2},
    )


@pytest.mark.parametrize("seed,cutoff", [(1, 4), (42, 10), (10_000, 17)])
@pytest.mark.parametrize("dt", range(5))
def test_cutoff_composes_and_shuffling_is_inert(seed, cutoff, dt):
    p = make_example(seed)
    shuffled = p.replace(frame=p.frame.collect().sample(fraction=1, shuffle=True, seed=seed))
    early = p.as_of(cutoff)
    twice = shuffled.as_of(cutoff + dt).as_of(cutoff)
    assert_frame_equal(early.frame.collect(), twice.frame.collect())
    features = [zk.lags("y", 1, 3), zk.lag("observed", 2).rolling_mean(3).alias("ma")]
    assert_frame_equal(early.featurize(features).collect(), twice.featurize(features).collect())


@pytest.mark.parametrize("seed,cutoff", [(1, 4), (42, 10), (10_000, 17)])
@pytest.mark.parametrize("step", range(1, 5))
def test_unavailable_values_do_not_change_features(seed, cutoff, step):
    p = make_example(seed)
    f = p.frame.with_columns(
        pl.when(pl.col(p.time) > cutoff + limit).then(100_000_000).otherwise(pl.col(c)).alias(c)
        for c, limit in (("y", 0), ("observed", -2), ("known", 4))
    )
    feats = [zk.lags("y", 1, 3), zk.lag("observed", 1), pl.col("known").shift(-1).alias("tomorrow")]
    actual = p.replace(frame=f).as_of(cutoff).featurize(feats, step).collect()
    assert_frame_equal(actual, p.as_of(cutoff).featurize(feats, step).collect())


@pytest.mark.parametrize("seed", [1, 10_000])
@pytest.mark.parametrize("method", ["standard", "robust", "robust_mad", "mean_abs", "minmax"])
def test_inverse_restores_target_and_quantiles(seed, method):
    p = make_example(seed).as_of(16)
    stages = [zk.transforms.log1p(), zk.transforms.scale(method, by=p.keys)]
    fit, states = zk.transforms.fit_transforms(stages, p)
    raw = p.frame.select(
        "id", "time", pl.col("y").alias("pred"), pl.col("y").alias("q0.1")
    ).collect()
    pred = fit.frame.select(
        "id", "time", pl.col("y").alias("pred"), pl.col("y").alias("q0.1")
    ).collect()
    assert_frame_equal(zk.transforms.invert_transforms(stages, pred, states, p), raw)


@pytest.mark.parametrize("seed", [1, 10_000])
@pytest.mark.parametrize(
    "lag,width,horizon",
    [(1, 1, 2), (4, 1, 3), (2, 3, 4), (3, 2, 5), (4, 4, 6)],
)
def test_recursive_windows_match_recomputing_each_step(seed, lag, width, horizon):
    class Average:
        def fit(self, X, y):
            return self

        def predict(self, X):
            return X.mean(axis=1)

    p = make_example(seed)
    source = (
        p.frame.with_columns(
            known=pl.col("known").cast(pl.Float64),
            group=pl.when(pl.col("id") != pl.col("id").first()).then(1),
        )
        .filter((pl.col("time") > 3) | pl.col("group").is_null())
        .collect()
        .sample(fraction=1, shuffle=True, seed=seed)
    )
    panel = p.replace(frame=source, keys=["group", "id"], lead={}).as_of(15)
    features = [
        zk.lag("y", 1),
        zk.lag("y", lag).rolling_max(width).alias("rolling"),
        (pl.col("rolling") * 0.1).alias("scaled"),
    ]
    model = zk.models.Recursive(Average(), features=features, lookback=lag + width - 1)
    # Force the independent grid rebuild while keeping every estimator input identical.
    full = model.replace(
        features=[*features, zk.lag("observed", 1)],
        observed="hold",
        exclude=["observed_lag1"],
        lookback=None,
    )
    expected = full.fit(panel, horizon).predict(panel, horizon)
    result = model.fit(panel, horizon).predict(panel, horizon)
    assert_frame_equal(result, expected, check_exact=True)
