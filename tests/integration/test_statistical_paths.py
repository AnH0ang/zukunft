"""Regression cases for distributions, paths and preprocessing."""

import numpy as np
import polars as pl
import pytest

import zukunft as zk


def panel(end: int = 20) -> zk.Panel:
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


def test_bootstrap_integrates_each_sample_once():
    model = zk.models.Naive(transforms=[zk.transforms.diff()])
    fit = zk.Forecaster({"diff": model}, uncertainty=zk.uncertainty.bootstrap(10)).fit(panel(), 3)

    paths = fit.sample(2, data=panel(22))

    # The second differences of t² are constant, so every path continues the curve.
    assert paths.filter(id="A").sort("sample", "step")["pred"].to_list() == [484, 529, 576] * 2


def test_log_draws_are_inverted_before_clipping():
    # Every step doubles (1 + y), so the next two values are 31 and 63.
    frame = pl.DataFrame({"id": [1] * 4, "t": range(4), "y": [1, 3, 7, 15]})
    p = zk.Panel(frame, keys="id", time="t", target="y", freq="1i")
    fc = zk.Forecaster(
        {"last": zk.models.Naive(transforms=[zk.transforms.log1p()])},
        uncertainty=zk.uncertainty.bootstrap(10),
        adjustments=[zk.adjustments.clip(0, 40)],
    )

    path = fc.fit(p, 2).sample(1)

    assert path["pred"].to_list() == pytest.approx([31, 40])


def test_normal_errors_add_variation_to_forecasts():
    fit = zk.Forecaster({"last": zk.models.Naive()}).fit(panel(), 1)

    paths = fit.sample(4, errors="normal", seed=3)

    assert paths.filter(id="A")["pred"].n_unique() == 4


def test_conformal_intervals_need_enough_residuals():
    fc = zk.Forecaster({"last": zk.models.Naive()}, uncertainty=zk.uncertainty.conformal(cv=4))
    fit = fc.fit(panel(), 2)

    with pytest.raises(ValueError, match="residual"):
        fit.predict(quantiles=[0.01, 0.99])


def test_conformal_clipping_with_independent_samples():
    f = zk.Forecaster(
        {"m": zk.models.Naive()},
        uncertainty=zk.uncertainty.conformal(cv=5, by="id"),
        adjustments=[zk.adjustments.clip(0, 400), zk.adjustments.round()],
    ).fit(panel(), 2)
    paths = f.sample(50, dependence="independent", seed=3)
    assert paths["pred"].max() <= 400
    assert paths["pred"].min() >= 0
    assert paths["pred"].equals(paths["pred"].round())


@pytest.mark.parametrize("dependence", ["joint", "independent"])
def test_only_joint_bootstrap_preserves_ratios_on_uneven_history(dependence):
    p = panel()
    uneven = p.replace(frame=p.frame.filter((pl.col("id") == "A") | (pl.col("t") >= 4)))
    fit = zk.Forecaster({"last": zk.models.Naive()}).fit(uneven, 3)

    paths = fit.sample(7, seed=12, dependence=dependence)
    a, b = paths.sort("id", "sample", "step").partition_by("id")

    assert np.array_equal(a["pred"] * 2, b["pred"]) == (dependence == "joint")
