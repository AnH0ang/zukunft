"""Regression cases for distributions, paths and preprocessing."""

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_series_equal

import zukunft as zk


def quadratic_panel(end: int) -> zk.Panel:
    return zk.Panel(
        pl.DataFrame(
            {
                "id": ["A"] * end + ["B"] * end,
                "t": list(range(end)) * 2,
                "y": [float(i**2 * scale) for scale in (1, 2) for i in range(end)],
            }
        ),
        keys="id",
        time="t",
        target="y",
        freq="1i",
    )


@pytest.fixture
def panel():
    return quadratic_panel(20)


def test_bootstrap_integrates_each_sample_once(panel):
    model = zk.models.Naive(transforms=[zk.transforms.diff()])
    fit = zk.Forecaster({"diff": model}, uncertainty=zk.uncertainty.bootstrap(10)).fit(panel, 3)

    paths = fit.sample(2, data=quadratic_panel(22))

    # The second differences of t² are constant, so every path continues the curve.
    assert paths.filter(id="A").sort("sample", "step")["pred"].to_list() == [484, 529, 576] * 2


def test_log_draws_are_inverted_before_clipping():
    # Every step doubles (1 + y), so the next two values are 31 and 63.
    frame = pl.DataFrame({"id": [1] * 4, "t": range(4), "y": [1, 3, 7, 15]})
    panel = zk.Panel(frame, keys="id", time="t", target="y", freq="1i")
    fc = zk.Forecaster(
        {"last": zk.models.Naive(transforms=[zk.transforms.log1p()])},
        uncertainty=zk.uncertainty.bootstrap(10),
        adjustments=[zk.adjustments.clip(0, 40)],
    )

    path = fc.fit(panel, 2).sample(1)

    assert path["pred"].to_list() == pytest.approx([31, 40])


def test_normal_errors_add_variation_to_forecasts(panel, naive_forecaster):
    fit = naive_forecaster.fit(panel, 1)

    paths = fit.sample(4, errors="normal", seed=3)

    assert paths.filter(id="A")["pred"].n_unique() == 4


def test_conformal_intervals_need_enough_residuals(panel, naive_forecaster):
    fc = naive_forecaster.replace(uncertainty=zk.uncertainty.conformal(cv=4))
    fit = fc.fit(panel, 2)

    with pytest.raises(ValueError, match="residual"):
        fit.predict(quantiles=[0.01, 0.99])


def test_conformal_clipping_with_independent_samples(panel):
    fit = zk.Forecaster(
        {"m": zk.models.Naive()},
        uncertainty=zk.uncertainty.conformal(cv=5, by="id"),
        adjustments=[zk.adjustments.clip(0, 400), zk.adjustments.round()],
    ).fit(panel, 2)

    paths = fit.sample(50, dependence="independent", seed=3)

    assert paths.height == 50 * 2 * 2
    assert paths["pred"].is_between(0, 400).all(ignore_nulls=False)
    assert_series_equal(paths["pred"], paths["pred"].round(), check_exact=True)


@pytest.mark.parametrize("dependence, preserves_ratio", [("joint", True), ("independent", False)])
def test_bootstrap_ratios_on_uneven_history(panel, naive_forecaster, dependence, preserves_ratio):
    uneven = panel.replace(frame=panel.frame.filter((pl.col("id") == "A") | (pl.col("t") >= 4)))
    fit = naive_forecaster.fit(uneven, 3)

    paths = fit.sample(7, seed=12, dependence=dependence)
    a, b = paths.sort("id", "sample", "step").partition_by("id")

    assert np.array_equal(a["pred"] * 2, b["pred"]) == preserves_ratio
