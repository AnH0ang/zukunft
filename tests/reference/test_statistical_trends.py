"""Numerical references for deterministic regressions and explicit smoothing forms."""

import numpy as np
import pytest

from zukunft import models

SALES = [3, 9, 7, 8, 7, 13, 11, 9, 11, 16, 14, 15, 14, 17, 21, 19]


@pytest.fixture
def forecast(series_frames, model):
    history, future = series_frames(SALES, h=3)
    state = model.fit_frame(history, ["id"], "t", "y")
    return model.predict_frame(state, future, ["id"], "t")


def test_quadratic_prediction_intervals_match_statsmodels(series_frames):
    # statsmodels 0.15.0 OLS on [1, t, t**2], fit(use_t=False),
    # get_prediction(...).summary_frame(alpha=0.2) with observation limits.
    history, future = series_frames(SALES, h=3)
    model = models.PolynomialTrend(degree=2)
    state = model.fit_frame(history, ["id"], "t", "y")
    result = model.predict_frame(state, future, ["id"], "t", [0.1, 0.9])

    np.testing.assert_allclose(
        result.select("pred", "q0.1", "q0.9"),
        [
            [20.617857, 17.123250, 24.112464],
            [21.738866, 17.833129, 25.644603],
            [22.880182, 18.455887, 27.304477],
        ],
        atol=1e-6,
        rtol=0,
    )


@pytest.mark.parametrize(
    "model, expected",
    [
        (models.SplineTrend(), [20.06198706, 20.06198706, 20.06198706]),
        (
            models.SplineTrend(degree=2, extrapolation="continue"),
            [22.35299327, 24.75046593, 27.45940767],
        ),
        (
            models.SplineTrend(degree=3, extrapolation="linear"),
            [19.88682198, 20.06589588, 20.24496978],
        ),
        (
            models.SplineTrend(degree=3, extrapolation="continue"),
            [19.20649950, 17.02027159, 12.66256279],
        ),
    ],
)
def test_spline_matches_sklearn(forecast, expected):
    # scikit-learn 1.7.2 SplineTransformer(n_knots=5) followed by LinearRegression.
    np.testing.assert_allclose(forecast["pred"], expected, atol=1e-8, rtol=0)


@pytest.mark.parametrize(
    "model, expected",
    [
        (models.AutoCES("N", season=4), [21.79250165, 22.77376338, 24.60988675]),
        (models.AutoCES("S", season=4), [16.44204743, 21.03067783, 21.75158342]),
        (models.AutoCES("P", season=4), [20.40730758, 25.28021730, 25.63820246]),
        (models.AutoCES("F", season=4), [20.27548893, 25.81724388, 25.66378114]),
        (models.Holt(error_type="M"), [19.19783454, 20.04691098, 20.89598741]),
        (models.HoltWinters(error_type="M", season=4), [15.90342177, 26.91937551, 22.83437833]),
    ],
)
def test_smoothing_forms_match_statsforecast(forecast, expected):
    # StatsForecast 2.1.1 forecast(y=..., h=3) with the same model or error_type.
    np.testing.assert_allclose(forecast["pred"], expected, rtol=1e-4)
