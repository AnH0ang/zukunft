# Changelog

## 0.2.1

- Added seasonal averages and pooled seasonal intervals, polynomial and
  spline trends, VAR and VECM. Holt and Holt-Winters support multiplicative
  errors, and AutoCES can fit a specified form.
- Added native SARIMAX, UnobservedComponents, VARMAX, DynamicFactor,
  ARDL and STLForecast with Rust kernels.
- Added ARAR, BATS, Prophet, three Arps decline models, MAPA, STLForecaster,
  ThetaModular, CurveFit, ForecastKnownValues and SklearnModel.
- Added Linear, DLinear, RBF and SCINet networks, direct-recursive regression
  and horizon-specific feature selection for direct forecasts.
- Added 19 forecast scores, KPSS, Ljung–Box and Box–Pierce diagnostics,
  covariance and empirical MinT, empirical risk minimization and average
  historical proportions for reconciliation. Hierarchical forecasts now
  support Gaussian, block bootstrap and PERMBU sample paths.
- Preserved nanosecond precision in common forecast cutoffs.
- Excluded masked and censored observations from historical hierarchy shares.
- Reworked the forecasting guides around real datasets, added a tutorial
  on three VN1 competition ensembles and documented the methods behind
  each forecasting model.

**Upgrading from 0.2.0.** Loading a saved model still requires the exact
zukunft and Polars versions used to save it. If you saved a model with
0.2.0, refit and save it again after upgrading.

## 0.2.0

- **Breaking change.** Forecasting types now use attrs. The shared `Spec`
  base class was removed. Loading saved models requires format 2. If you
  saved a model with 0.1.0, refit and save it again with 0.2.0.
- **Breaking change.** Removed the FlowState, Moirai, TimeGPT, TiRex,
  Toto and TTM integrations and their installation extras. Chronos and
  TimesFM remain available.
- Fixed forecast plots that combined series sharing a color. Single-step
  forecasts now show intervals and actuals for each model, and calibration
  plots show the full reference line even for a single quantile.
- Added interactive forecast plots to the guides and tutorials and
  generated the API reference from the package's public exports.

## 0.1.0

- Requires Python 3.13 or newer. The native extension uses the CPython 3.13
  stable ABI. Core dependencies start at Polars 2.2, NumPy 2.1 and SciPy 1.14.1.
- Added [benchmarks](https://anh0ang.github.io/zukunft/benchmarks/results/)
  comparing zukunft with StatsForecast, MLForecast, NeuralForecast and tsfresh.
- Matched tsfresh 0.22.0 spectral kurtosis and absolute maxima. The efficient
  preset now has 784 expressions. Spectral summaries and Welch power
  estimates use fast Fourier transforms.
- Added typed Polars panels, cutoff and availability rules, lag features,
  preprocessing stages, reversible transformations and dataset loaders.
- Added local statistical forecasting with a Rust expression plugin, three
  tabular strategies, neural training, pretrained adapters and combinations.
- Added joint regression and seasonal terms to ARIMA, with StatsForecast
  CSS-ML estimation by default and Gaussian maximum likelihood available
  through `method="ml"`. Both methods support native prediction intervals.
- Added optional fixed starting levels and slopes to Holt and Holt-Winters.
  An explicit `phi` applies geometric trend damping as in R's forecast package.
  Estimated damping follows the StatsForecast convention.
- Added backtesting, scoring, calibration, path sampling, hierarchy
  reconciliation, scenarios, tuning, routing and Altair charts.
- Added fitted model storage, reference fixtures, integration tests and
  executable documentation.
- Stabilized TBATS initialization and inverse Box-Cox intervals across
  platforms. Matched native ARCH and GARCH variance calculations for
  both generations of SciPy's SLSQP solver.
- Reduced the cost of recursive feature updates and repeated backtest
  validation. Direct models can reuse features already computed on
  masked future rows.
- Aligned training windows, scaling, losses and the NHITS, NBEATS,
  PatchTST and TFT training runs with NeuralForecast.
