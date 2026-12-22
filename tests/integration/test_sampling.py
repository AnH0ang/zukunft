"""Residual draws, dependence across series and inverse transformations."""

import numpy as np
import polars as pl
import pytest

import zukunft as zk


def quadratic_panel(n):
    frame = pl.DataFrame(
        {
            "id": ["A"] * n + ["B"] * n,
            "t": list(range(n)) * 2,
            "y": [float(scale * t**2) for scale in (1, 2) for t in range(n)],
        }
    )
    return zk.Panel(frame, keys="id", time="t", target="y", freq="1i")


@pytest.fixture
def quadratic():
    return quadratic_panel(20)


def test_bootstrap_integrates_each_sample_once(quadratic):
    model = zk.models.Naive(transforms=[zk.transforms.diff()])
    forecaster = zk.Forecaster({"diff": model}, uncertainty=zk.uncertainty.bootstrap(10))
    fitted = forecaster.fit(quadratic, 3)

    paths = fitted.sample(2, data=quadratic_panel(22))

    # Constant second differences force each draw to continue the quadratic.
    expected = [484, 529, 576] * 2 + [968, 1058, 1152] * 2
    assert paths.sort("id", "sample", "step")["pred"].to_list() == expected


def test_log_draws_are_inverted_before_clipping():
    # Doubling 1 + y gives the next two values 31 and 63.
    frame = pl.DataFrame({"id": 1, "t": range(4), "y": [1, 3, 7, 15]})
    panel = zk.Panel(frame, keys="id", time="t", target="y", freq="1i")
    forecaster = zk.Forecaster(
        {"last": zk.models.Naive(transforms=[zk.transforms.log1p()])},
        uncertainty=zk.uncertainty.bootstrap(10),
        adjustments=[zk.adjustments.clip(0, 40)],
    )

    path = forecaster.fit(panel, 2).sample(1)

    assert path["pred"].to_list() == pytest.approx([31, 40])


def test_normal_draws_vary_for_each_series(naive, quadratic):
    paths = naive.fit(quadratic, 1).sample(4, errors="normal", seed=3)

    distinct = paths.group_by("id").agg(pl.col("pred").n_unique())
    assert distinct["pred"].to_list() == [4, 4]


def test_constant_history_has_no_sampling_variation(naive, price_panel):
    constant = price_panel.replace(frame=price_panel.frame.with_columns(y=pl.lit(7.0)))

    paths = naive.fit(constant, 2).sample(2, errors="t")

    assert paths["pred"].to_list() == [7.0] * 8


@pytest.mark.parametrize("dependence", ["joint", "independent"])
def test_only_joint_draws_preserve_ratios_on_uneven_history(naive, quadratic, dependence):
    frame = quadratic.frame.filter((pl.col("id") == "A") | (pl.col("t") >= 4))
    fitted = naive.fit(quadratic.replace(frame=frame), 3)

    paths = fitted.sample(7, seed=12, dependence=dependence)

    a, b = paths.sort("id", "sample", "step").partition_by("id")
    assert np.array_equal(a["pred"] * 2, b["pred"]) == (dependence == "joint")


@pytest.fixture
def disjoint_fit(naive, price_panel):
    frame = price_panel.frame.with_columns(t=pl.col("t") + 100 * pl.col("id"))
    panel = price_panel.replace(known=(), frame=frame, cutoff="series")
    return naive.fit(panel, 2)


def test_joint_draws_require_shared_dates(disjoint_fit):
    with pytest.raises(ValueError, match="common residual dates"):
        disjoint_fit.sample(3)


def test_independent_draws_allow_disjoint_dates(disjoint_fit):
    paths = disjoint_fit.sample(3, dependence="independent")

    assert paths.height == 2 * 2 * 3


@pytest.mark.parametrize(
    "n, options, error",
    [(0, {}, "positive n"), (2, {"errors": "abc"}, "distribution")],
    ids=["zero-samples", "unknown-distribution"],
)
def test_invalid_sample_request(naive, trend_panel, n, options, error):
    fitted = naive.fit(trend_panel, 2)

    with pytest.raises(ValueError, match=error):
        fitted.sample(n, **options)


@pytest.mark.parametrize(
    "method, error",
    [
        (zk.uncertainty.native(), "complete backtest"),
        (zk.uncertainty.conformal(cv=4), "lacks conformal"),
    ],
    ids=["native", "conformal"],
)
def test_new_series_needs_error_history(direct_mean, price_panel, method, error):
    new = price_panel.replace(frame=price_panel.frame.with_columns(id=pl.col("id") + 10))
    fitted = direct_mean.replace(uncertainty=method).fit(price_panel, 2)

    with pytest.raises(ValueError, match=error):
        fitted.sample(3, data=new)


@pytest.mark.parametrize(
    "method, error",
    [
        (zk.uncertainty.native(), "complete residual paths"),
        (zk.uncertainty.conformal(cv=4), "one complete error path"),
    ],
    ids=["native", "conformal"],
)
def test_each_residual_path_needs_all_steps(direct_mean, price_panel, method, error):
    # One missing target in each two-step fold.
    available = ~pl.col("t").is_in([6, 9, 10, 13])
    frame = price_panel.frame.with_columns(y=pl.when(available).then("y"))
    fitted = direct_mean.replace(uncertainty=method).fit(price_panel.replace(frame=frame), 2)

    with pytest.raises(ValueError, match=error):
        fitted.sample(3, dependence="independent")


def test_backtest_sampling_needs_history(direct_mean, price_panel):
    fitted = direct_mean.fit(price_panel.as_of(2), 2)

    with pytest.raises(ValueError, match="enough history"):
        fitted.sample(3)


def test_recursive_sampling_requires_residuals_for_new_series(price_panel, mean_regressor):
    model = zk.models.Recursive(mean_regressor, features=[zk.lag("y", 1)])
    forecaster = zk.Forecaster({"recursive": model}, uncertainty=zk.uncertainty.bootstrap(n=5))
    fitted = forecaster.fit(price_panel, 2)
    new = price_panel.replace(frame=price_panel.frame.with_columns(id=pl.col("id") + 10))

    with pytest.raises(ValueError, match="no residuals"):
        fitted.sample(2, data=new)


def test_conformal_interval_tracks_error_at_each_step(naive, trend_panel):
    forecaster = naive.replace(uncertainty=zk.uncertainty.conformal(cv=3))

    result = forecaster.forecast(trend_panel, 2, zk.interval(0.8))

    first = result.filter(id=0).select("q0.1", "pred", "q0.9")
    np.testing.assert_allclose(first, [[27, 28, 29], [26, 28, 30]])


def test_extreme_quantiles_require_more_residuals(naive, quadratic):
    forecaster = naive.replace(uncertainty=zk.uncertainty.conformal(cv=4))
    fitted = forecaster.fit(quadratic, 2)

    with pytest.raises(ValueError, match="residual"):
        fitted.predict(quantiles=[0.01, 0.99])


def test_independent_conformal_samples_obey_constraints(naive, quadratic):
    forecaster = naive.replace(
        uncertainty=zk.uncertainty.conformal(cv=5, by="id"),
        adjustments=[zk.adjustments.clip(0, 400), zk.adjustments.round()],
    )

    paths = forecaster.fit(quadratic, 2).sample(50, dependence="independent", seed=3)

    assert paths.height == 50 * 2 * 2
    assert paths["pred"].is_between(0, 400).all(ignore_nulls=False)
    assert paths["pred"].equals(paths["pred"].round())
