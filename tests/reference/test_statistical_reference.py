"""Small forecast and likelihood examples from StatsForecast 2.1.1 and statsmodels 0.15.0."""

import numpy as np
import polars as pl
import pytest

from zukunft import Forecaster, Panel
from zukunft import models as m

DEMAND = [0, 0, 4, 0, 2, 0, 0, 7, 0, 1]
SHORT = [2, 1, 3, 7, 6]

# Half-widths of StatsForecast's symmetric 80% intervals for DEMAND and the single spike.
# fmt: off
HALF_WIDTH = {
    "Naive": (
        [5.03642337, 7.12257824, 8.72334117, 10.07284675,
         11.26178503, 12.3366674, 13.32512375, 14.24515649],
        [3.77908939, 5.34443948, 6.54557484, 7.55817879,
         8.45030078, 9.25684071, 9.99853072, 10.68887895],
    ),
    "SeasonalNaive": (
        [4.50066119] * 4 + [6.36489609] * 4,
        [4.05262189] * 4 + [5.73127283] * 4,
    ),
    "RandomWalkWithDrift": (
        [5.30673411, 7.87115869, 10.06882003, 12.10121563,
         14.04029872, 15.92020232, 17.75972919, 19.57026841],
        [3.86036943, 5.57196333, 6.95937997, 8.18908021,
         9.32367797, 10.39436281, 11.41912678, 12.40935154],
    ),
    "HistoricAverage": ([3.18072734] * 8, [2.66989909] * 8),
}

# Model, eight-step forecast and fitted values on DEMAND, then forecast on a single spike.
STATSFORECAST = {
    "Naive": (m.Naive(), [1] * 8, [np.nan, 0, 0, 4, 0, 2, 0, 0, 7, 0], [0] * 8),
    "SeasonalNaive": (
        m.SeasonalNaive(season=4),
        [0, 7, 0, 1] * 2, [np.nan] * 4 + [0, 0, 4, 0, 2, 0], [0] * 8,
    ),
    "RandomWalkWithDrift": (
        m.RandomWalkWithDrift(),
        [10 / 9, 11 / 9, 12 / 9, 13 / 9, 14 / 9, 15 / 9, 16 / 9, 17 / 9],
        [np.nan, 1 / 9, 1 / 9, 37 / 9, 1 / 9, 19 / 9, 1 / 9, 1 / 9, 64 / 9, 1 / 9], [0] * 8,
    ),
    "HistoricAverage": (m.HistoricAverage(), [1.4] * 8, [1.4] * 10, [5 / 12] * 8),
    "WindowAverage": (m.WindowAverage(window=3), [8 / 3] * 8, None, [0] * 8),
    "SeasonalWindowAverage": (
        m.SeasonalWindowAverage(season=4, window=2),
        [2, 3.5, 1, 0.5] * 2, None, [0] * 8,
    ),
    "SimpleExponentialSmoothing": (
        m.SimpleExponentialSmoothing(alpha=0.4),
        [1.51499776] * 8,
        [np.nan, 0, 0, 1.6, 0.96, 1.376, 0.8256, 0.49536, 3.097216, 1.8583296],
        [0.001128443963] * 8,
    ),
    "SeasonalExponentialSmoothing": (
        m.SeasonalExponentialSmoothing(season=4, alpha=0.4),
        [2.4, 2.8, 1.2, 0.4] * 2,
        [np.nan] * 6 + [4, 0, 2, 0], [0, 0, 0, 0.5184] * 2,
    ),
    "SESOptimized": (
        m.SimpleExponentialSmoothing(),
        [1.1263888784] * 8,
        [np.nan, 0, 0, 0.5054154142, 0.441554229, 0.6384698577, 0.5577967308, 0.4873169643,
         1.310219563, 1.144668272], [0.085145777112] * 8,
    ),
    "SeasonalSESOptimized": (
        m.SeasonalExponentialSmoothing(season=4),
        [2, 3.5, 1, 0.5] * 2,
        [np.nan] * 6 + [4, 0, 2, 0], [0, 0, 0, 0.096059601] * 2,
    ),
    "Croston": (
        m.Croston(),
        [1.350833629] * 8,
        [np.nan, 0, 0, 4 / 3, 4 / 3, 38 / 29, 38 / 29, 38 / 29, 1.41580756, 1.41580756], [1.25] * 8,
    ),
    "CrostonSBA": (
        m.Croston(method="sba"),
        [1.2832919475] * 8,
        [np.nan, 0, 0, 19 / 15, 19 / 15, 1.244827586, 1.244827586, 1.244827586, 1.345017182,
         1.345017182], [1.1875] * 8,
    ),
    "CrostonOptimized": (
        m.Croston(method="optimized"),
        [1.4915785351] * 8,
        [np.nan, 0, 0, 4 / 3, 4 / 3, 9 / 7, 9 / 7, 9 / 7, 1.41580756, 1.41580756], [1.25] * 8,
    ),
    "TSB": (
        m.TSB(alpha_d=0.2, alpha_p=0.4),
        [2.12475641856] * 8,
        [np.nan, 0, 0, 1.6, 0.96, 1.9584, 1.17504, 0.705024, 2.21491712, 1.328950272],
        [0.001128443963] * 8,
    ),
    "ADIDA": (
        m.ADIDA(),
        [1.2378] * 8,
        [np.nan, 0, 0, 4 / 3, 4 / 3, 1.8, 0.72, 1.19, 31 / 15, 103 / 75], [0.6125] * 8,
    ),
    "IMAPA": (
        m.IMAPA(),
        [1.1820944456] * 8,
        [np.nan, 0, 0, 1.3777777778, 0.6977777778, 1.5728069839, 0.8253813065, 0.9381466667,
         1.8279306299, 1.4762238643], [0.36186132799] * 8,
    ),
}
# fmt: on


@pytest.fixture(scope="module")
def demand_panel():
    histories = [DEMAND, [7] * 16, [0] * 24, [0] * 7 + [10] + [0] * 16]
    history = (
        pl.DataFrame({"series": range(4), "y": histories})
        .explode("y")
        .with_columns(t=pl.int_range(pl.len()).over("series"))
    )
    future = (
        history.group_by("series", maintain_order=True)
        .agg(pl.int_ranges(pl.len(), pl.len() + 8).alias("t"))
        .explode("t")
    )
    return history, future


@pytest.fixture
def batch_forecast(demand_panel, name):
    history, future = demand_panel
    model, mean, _, spike = STATSFORECAST[name]
    constant = 6.65 if name == "CrostonSBA" else 7
    expected = mean + [constant] * 8 + [0] * 8 + spike

    state = model.fit_frame(history, ["series"], "t", "y")
    quantiles = [0.1, 0.9] if name in HALF_WIDTH else None
    forecast = model.predict_frame(state, future, ["series"], "t", quantiles)
    return forecast, expected


@pytest.mark.parametrize("name", STATSFORECAST)
def test_forecast_on_intermittent_constant_zero_and_spike_series(batch_forecast):
    forecast, expected = batch_forecast

    np.testing.assert_allclose(forecast["pred"], expected, rtol=1e-8, atol=0)


@pytest.mark.parametrize(
    "name", [name for name, (_, _, fitted, _) in STATSFORECAST.items() if fitted is not None]
)
def test_fitted_values_on_intermittent_demand(demand_panel, name):
    history, _ = demand_panel
    model, _, expected, _ = STATSFORECAST[name]

    state = model.fit_frame(history, ["series"], "t", "y")

    np.testing.assert_allclose(state["fitted"][0], expected, rtol=1e-8, atol=0)


@pytest.mark.parametrize("name", HALF_WIDTH)
def test_central_80_percent_interval(batch_forecast, name):
    forecast, mean = batch_forecast
    demand, spike = HALF_WIDTH[name]
    width = demand + [0] * 16 + spike

    np.testing.assert_allclose(forecast["q0.1"], np.subtract(mean, width), rtol=1e-3)
    np.testing.assert_allclose(forecast["q0.9"], np.add(mean, width), rtol=1e-3)


@pytest.fixture
def padded_panel():
    frame = (
        pl.DataFrame({"series": [0, 1], "y": [SHORT + [None] * 8, DEMAND + [None] * 8]})
        .explode("y")
        .with_columns(t=pl.int_range(pl.len()).over("series"))
        .sample(fraction=1, shuffle=True, seed=82)
    )
    return Panel(frame, keys="series", time="t", target="y", freq="1i", cutoff="series")


def test_seasonal_naive_starts_after_each_last_observation(padded_panel):
    forecaster = Forecaster({"SeasonalNaive": m.SeasonalNaive(season=4)})

    forecast = forecaster.forecast(padded_panel, 8)

    assert forecast["t"].to_list() == [*range(5, 13), *range(10, 18)]
    expected = [1, 3, 7, 6] * 2 + [0, 7, 0, 1] * 2
    np.testing.assert_allclose(forecast["pred"], expected, rtol=1e-8, atol=0)


@pytest.fixture(scope="module")
def arima_frames():
    rng = np.random.default_rng(42)
    x = rng.normal(size=72)
    y = 10 + np.arange(72) * 0.04 + 2 * x + rng.normal(size=72)
    history = pl.DataFrame({"series": 1, "t": range(72), "y": y, "x": x})
    future = pl.DataFrame({"series": 1, "t": range(72, 80), "x": x[:8]})
    return history, future


# css-ml uses StatsForecast's ARIMA. For ml, statsmodels uses its default fit on the
# first four orders and a concentrated-scale Nelder-Mead fit on the higher and seasonal orders.
# fmt: off
ARIMA_CASES = [
    pytest.param(
        m.ARIMA(order=(0, 0, 0), method="ml", known=["x"]),
        [11.3048491], [1.91291954], -120.017074, 246.034149,
        [11.88775, 9.315443, 12.7404, 13.10407, 7.572676, 8.813884, 11.5494, 10.6999],
        [10.24555, 7.67325, 11.09821, 11.46188, 5.930482, 7.171691, 9.907204, 9.057709],
        [13.52994, 10.95764, 14.3826, 14.74627, 9.214869, 10.45608, 13.19159, 12.3421],
        id="ml-000-with-x",
    ),
    pytest.param(
        m.ARIMA(order=(0, 1, 0), method="css-ml"),
        [], [], -162.748205, 327.496409,
        [10.84114] * 8,
        [7.772108, 6.500874, 5.525422, 4.703078, 3.978579, 3.323581, 2.721249, 2.160611],
        [13.91017, 15.1814, 16.15685, 16.9792, 17.7037, 18.35869, 18.96103, 19.52166],
        id="css-ml-010",
    ),
    pytest.param(
        m.ARIMA(order=(1, 0, 0), method="ml"),
        [0.275186664, 11.3360581], [], -148.63045, 303.260899,
        [11.19986, 11.29858, 11.32574, 11.33322, 11.33528, 11.33584, 11.336, 11.33604],
        [8.757671, 8.765604, 8.786026, 8.792992, 8.795011, 8.795574, 8.795729, 8.795772],
        [13.64205, 13.83155, 13.86546, 13.87345, 13.87554, 13.87611, 13.87627, 13.87631],
        id="ml-100",
    ),
    pytest.param(
        m.ARIMA(order=(1, 1, 1), method="css-ml", known=["x"]),
        [0.228592905, -0.857795435], [1.89958869], -99.0830946, 206.166189,
        [13.26392, 10.63895, 14.0239, 14.38135, 8.887656, 10.12002, 12.83643, 11.99284],
        [11.99321, 9.283691, 12.6383, 12.97397, 7.460444, 8.673609, 11.37115, 10.50895],
        [14.53464, 11.9942, 15.40951, 15.78873, 10.31487, 11.56643, 14.30171, 13.47674],
        id="css-ml-111-with-x",
    ),
    pytest.param(
        m.ARIMA(order=(2, 0, 1), method="ml", season=4, seasonal_order=(0, 0, 0)),
        [-0.272464088, 0.100438947, 0.564311162, 11.3409588], [], -148.479485, 306.958969,
        [11.36343, 11.28463, 11.35856, 11.33051, 11.34558, 11.33865, 11.34205, 11.34043],
        [8.926523, 8.746064, 8.81948, 8.790771, 8.805819, 8.798881, 8.802278, 8.800656],
        [13.80034, 13.8232, 13.89764, 13.87024, 13.88533, 13.87842, 13.88182, 13.8802],
        id="ml-201-000",
    ),
    pytest.param(
        m.ARIMA(order=(0, 0, 2), method="css-ml", season=4, seasonal_order=(0, 0, 0), known=["x"]),
        [0.455077453, 0.33605892, 11.3038638], [1.94085874], -106.385322, 222.770643,
        [12.69234, 9.988632, 12.76038, 13.12937, 7.51718, 8.776517, 11.55198, 10.69008],
        [11.29752, 8.456172, 11.15784, 11.52682, 5.914635, 7.173972, 9.949439, 9.087537],
        [14.08716, 11.52109, 14.36293, 14.73191, 9.119725, 10.37906, 13.15453, 12.29263],
        id="css-ml-002-000-with-x",
    ),
    pytest.param(
        m.ARIMA(order=(1, 0, 0), method="css-ml", season=4, seasonal_order=(1, 0, 0)),
        [0.247025616, 0.113701522, 11.3324764], [], -148.230834, 304.461668,
        [11.51737, 11.28564, 10.9537, 11.27337, 11.3527, 11.32695, 11.28936, 11.32574],
        [9.037098, 8.730809, 8.394389, 8.713785, 8.776599, 8.749849, 8.712195, 8.748575],
        [13.99765, 13.84047, 13.51301, 13.83295, 13.9288, 13.90406, 13.86653, 13.90291],
        id="css-ml-100-100",
    ),
    pytest.param(
        m.ARIMA(order=(1, 1, 0), method="ml", season=4, seasonal_order=(0, 1, 1), known=["x"]),
        [-0.426244424, -0.999996868], [1.93097579], -105.204351, 218.408702,
        [12.42921, 10.38625, 13.85789, 14.27835, 8.527443, 9.898638, 12.85989, 11.97664],
        [11.02313, 8.765711, 11.92094, 12.12028, 6.115387, 7.279942, 10.04149, 8.975465],
        [13.83529, 12.00679, 15.79483, 16.43643, 10.9395, 12.51733, 15.67829, 14.97782],
        id="ml-110-011-with-x",
    ),
]
# fmt: on


@pytest.mark.parametrize(
    "model, params, coefficients, loglik, aic, mean, lower, upper", ARIMA_CASES
)
def test_fixed_order_arima(
    arima_frames, model, params, coefficients, loglik, aic, mean, lower, upper
):
    history, future = arima_frames

    state = model.fit_frame(history, ["series"], "t", "y")
    forecast = model.predict_frame(state, future, ["series"], "t", [0.1, 0.9])

    fit = state.row(0, named=True)
    np.testing.assert_allclose(fit["params"], params, rtol=1e-4)
    np.testing.assert_allclose(fit["coefficients"], coefficients, rtol=1e-4)
    np.testing.assert_allclose([fit["loglik"], fit["aic"]], [loglik, aic], rtol=1e-4)
    np.testing.assert_allclose(forecast["pred"], mean, rtol=1e-4)
    np.testing.assert_allclose(
        forecast.select("q0.1", "q0.9"), np.column_stack([lower, upper]), rtol=1e-3
    )
