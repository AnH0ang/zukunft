"""Local statistical models and their grouped Polars expressions."""

from .adida import ADIDA
from .arar import ARAR
from .arch import ARCH
from .arima import ARIMA
from .arps import ArpsExponential, ArpsHarmonic, ArpsHyperbolic
from .auto_arima import AutoARIMA
from .auto_ces import AutoCES
from .auto_ets import AutoETS
from .auto_mfles import AutoMFLES
from .auto_regressive import AutoRegressive
from .auto_tbats import AutoTBATS
from .auto_theta import AutoTheta
from .base import Statistical as Statistical
from .bats import BATS
from .conformal_seasonal_pool import ConformalSeasonalPool
from .constant import Constant
from .croston import Croston
from .curve_fit import CurveFit
from .forecast_known_values import ForecastKnownValues
from .garch import GARCH
from .historic_average import HistoricAverage
from .holt import Holt
from .holt_winters import HoltWinters
from .imapa import IMAPA
from .mapa import MAPA
from .mfles import MFLES
from .mstl import MSTL
from .naive import Naive
from .polynomial_trend import PolynomialTrend
from .prophet import Prophet
from .random_walk_with_drift import RandomWalkWithDrift
from .seasonal_average import SeasonalAverage
from .seasonal_exponential_smoothing import SeasonalExponentialSmoothing
from .seasonal_naive import SeasonalNaive
from .seasonal_window_average import SeasonalWindowAverage
from .simple_exponential_smoothing import SimpleExponentialSmoothing
from .spline_trend import SplineTrend
from .stl_forecaster import STLForecaster
from .tbats import TBATS
from .theta import Theta
from .theta_modular import ThetaModular
from .tsb import TSB
from .window_average import WindowAverage

__all__ = [
    "HistoricAverage",
    "SeasonalAverage",
    "Naive",
    "RandomWalkWithDrift",
    "SeasonalNaive",
    "ConformalSeasonalPool",
    "WindowAverage",
    "SeasonalWindowAverage",
    "PolynomialTrend",
    "SplineTrend",
    "Prophet",
    "CurveFit",
    "ArpsExponential",
    "ArpsHarmonic",
    "ArpsHyperbolic",
    "SimpleExponentialSmoothing",
    "SeasonalExponentialSmoothing",
    "Holt",
    "HoltWinters",
    "AutoARIMA",
    "AutoETS",
    "AutoTheta",
    "AutoCES",
    "AutoMFLES",
    "AutoTBATS",
    "ARIMA",
    "AutoRegressive",
    "ARAR",
    "Theta",
    "ThetaModular",
    "Croston",
    "ADIDA",
    "IMAPA",
    "MAPA",
    "TSB",
    "MSTL",
    "STLForecaster",
    "MFLES",
    "TBATS",
    "BATS",
    "ARCH",
    "GARCH",
    "Constant",
    "ForecastKnownValues",
]
