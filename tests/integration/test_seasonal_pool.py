"""Seasonal point forecasts, calibrated bounds and simulated paths."""

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import zukunft as zk
from zukunft.models.statistical import ConformalSeasonalPool


@pytest.mark.parametrize(
    "variant, expected",
    [("adaptive", [1, 3, 3, 5, 5, 5, 7, 7]), ("fixed", [1, 1, 3, 3, 3, 5, 5, 7])],
)
def test_mixture_weight_and_age_decay(variant, expected):
    # Seasonal values 1 and 3 have odds 1:2. The signed errors 2 and 4
    # added to 3 give 5 and 7. The seasonal mixture weight is 0.3 or 0.5.
    model = ConformalSeasonalPool(season=2, variant=variant, decay=np.log(2) / 2)
    u = np.array([0.02, 0.12, 0.19, 0.33, 0.41, 0.58, 0.68, 0.89])
    draws = model._draw(np.array([1, 10, 3, 14]), u[:, None])
    np.testing.assert_array_equal(draws[:, 0], expected)


def test_nonseasonal_adaptive_uses_only_recent_signed_errors():
    model = ConformalSeasonalPool(season=1, calib_frac=0.4)
    draws = model._draw(np.array([1, 8, 2, 1, 4]), np.array([[0.1, 0.8]]))
    np.testing.assert_array_equal(draws, [[3, 7]])


def test_partial_history_repeats_known_positions_and_fills_unseen_ones():
    data = pl.DataFrame({"id": 0, "time": range(3), "y": [1, 3, 9]})
    panel = zk.Panel(data, keys="id", time="time", target="y", freq="1i")
    fitted = zk.Forecaster({"csp": ConformalSeasonalPool(season="5i")}).fit(panel, 7)
    result = fitted.predict(quantiles=[0.1, 0.9])
    for column in ("pred", "q0.1", "q0.9"):
        assert result[column].to_list() == [9, 9, 1, 3, 9, 9, 9]
    assert fitted.insample()["pred"].null_count() == 3
    parts = fitted.components()
    np.testing.assert_allclose(parts["trend"] + parts["seasonal"], result["pred"])


def test_finite_sample_bounds_match_seeded_paths(trend_panel, tmp_path):
    model = ConformalSeasonalPool(season=3, n_samples=16, seed=89)
    fc = zk.Forecaster({"csp": model})
    original = trend_panel.as_of(19)
    changed = trend_panel.replace(
        frame=trend_panel.frame.reverse().with_columns(
            y=pl.when(pl.col("t") > 19).then(999).otherwise("y")
        )
    ).as_of(19)
    fitted = fc.fit(original, h=5)
    levels = [0.01, 0.2, 0.5, 0.8, 0.99]
    pred = fitted.predict(quantiles=levels)
    assert_frame_equal(pred, fc.forecast(changed, h=5, quantiles=levels))
    fitted.save(tmp_path)
    restored = zk.load(tmp_path)
    assert_frame_equal(restored.predict(quantiles=levels), pred)
    expected = zk.Forecaster({"csp": zk.models.SeasonalNaive(season=3)}).forecast(original, h=5)
    assert_frame_equal(pred.select(expected.columns), expected)
    draws = restored.sample(n=16, seed=89)
    # At probabilities .2 and .8, rank outwards from .2 * 17 and .8 * 17.
    for key in range(4):
        samples = draws.filter(id=key).sort("step", "pred")["pred"].to_numpy().reshape(5, 16)
        row = pred.filter(id=key)
        np.testing.assert_array_equal(
            row.select("q0.01", "q0.2", "q0.8", "q0.99"), samples[:, [0, 2, 13, 15]]
        )
        np.testing.assert_array_equal(row["q0.5"], np.median(samples, axis=1))


def test_update_and_bootstrap_apply_inverse_transforms(trend_panel):
    model = ConformalSeasonalPool(season=4, transforms=[zk.transforms.log1p()])
    fc = zk.Forecaster({"csp": model}, uncertainty=zk.uncertainty.bootstrap(n=30))
    old = fc.fit(trend_panel.as_of(13), h=3)
    new = fc.fit(trend_panel, h=3)
    expected = new.sample(10, seed=7, dependence="independent")
    result = old.sample(10, seed=7, data=trend_panel, dependence="independent")
    assert_frame_equal(result, expected)
    forecast = new.predict(quantiles=[0.1, 0.9])
    assert forecast["q0.9"].min() > 20
    assert forecast["q0.1"].min() > 0


@pytest.mark.parametrize(
    "value",
    [
        {"n_samples": 0},
        {"seed": -1},
        {"calib_frac": 1.1},
        {"decay": np.nan},
        {"variant": "invalid"},
    ],
)
def test_invalid_settings(value):
    with pytest.raises(ValueError, match=next(iter(value))):
        ConformalSeasonalPool().replace(**value)


def test_unbound_period_and_invalid_inputs():
    data = pl.DataFrame({"id": 0, "t": range(2), "y": [1, 2]})
    model = ConformalSeasonalPool(season="2i")
    with pytest.raises(ValueError, match="bind"):
        model.fit_frame(data, ["id"], "t", "y")
    model = model.bind("1i")
    with pytest.raises(ValueError, match="finite"):
        model.fit_frame(data.with_columns(y=pl.lit(None)), ["id"], "t", "y")
    state = model.fit_frame(data, ["id"], "t", "y")
    with pytest.raises(ValueError, match="no fitted state"):
        model.predict_frame(state, data.with_columns(id=pl.lit(1)), ["id"], "t")
