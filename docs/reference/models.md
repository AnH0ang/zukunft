# Model catalog

Select a class to see its parameters and defaults. Use `fc.inputs(panel)`
to check the columns a model reads from your data. The tables list the
interval methods available in addition to
[conformal calibration](../explanation/uncertainty.md#calibration-pools).
See [installation options](dependencies.md) for required extras or
[look up a model from another forecasting library](forecasting-libraries.md).

## Statistical models

Statistical models fit each series separately. To use a regressor, declare it in both the panel and the model. See [Compare models for airline traffic](../tutorials/statistical.ipynb).

| Class | Family | Inputs | Intervals |
| --- | --- | --- | --- |
| [HistoricAverage](api/models.md#zukunft.models.HistoricAverage) | Local | Target | Native, bootstrap |
| [Naive](api/models.md#zukunft.models.Naive) | Local | Target | Native, bootstrap |
| [RandomWalkWithDrift](api/models.md#zukunft.models.RandomWalkWithDrift) | Local | Target | Native, bootstrap |
| [SeasonalNaive](api/models.md#zukunft.models.SeasonalNaive) | Local | Target | Native, bootstrap |
| [SeasonalAverage](api/models.md#zukunft.models.SeasonalAverage) | Local | Target | Native, bootstrap |
| [ConformalSeasonalPool](api/models.md#zukunft.models.ConformalSeasonalPool) | Local | Target | Native, bootstrap |
| [WindowAverage](api/models.md#zukunft.models.WindowAverage) | Local | Target | Native, bootstrap |
| [SeasonalWindowAverage](api/models.md#zukunft.models.SeasonalWindowAverage) | Local | Target | Native, bootstrap |
| [SimpleExponentialSmoothing](api/models.md#zukunft.models.SimpleExponentialSmoothing) | Local | Target | Native, bootstrap |
| [SeasonalExponentialSmoothing](api/models.md#zukunft.models.SeasonalExponentialSmoothing) | Local | Target | Native, bootstrap |
| [Holt](api/models.md#zukunft.models.Holt) | Local | Target | Native, bootstrap |
| [HoltWinters](api/models.md#zukunft.models.HoltWinters) | Local | Target | Native, bootstrap |
| [PolynomialTrend](api/models.md#zukunft.models.PolynomialTrend) | Local | Target and selected known columns | Native, bootstrap |
| [SplineTrend](api/models.md#zukunft.models.SplineTrend) | Local | Target and selected known columns | Native, bootstrap |
| [AutoARIMA](api/models.md#zukunft.models.AutoARIMA) | Local | Target and selected known columns | Native, bootstrap |
| [AutoETS](api/models.md#zukunft.models.AutoETS) | Local | Target | Native, bootstrap |
| [AutoTheta](api/models.md#zukunft.models.AutoTheta) | Local | Target | Native, bootstrap |
| [AutoCES](api/models.md#zukunft.models.AutoCES) | Local | Target | Native, bootstrap |
| [AutoMFLES](api/models.md#zukunft.models.AutoMFLES) | Local | Target | Native, bootstrap |
| [AutoTBATS](api/models.md#zukunft.models.AutoTBATS) | Local | Target | Native, bootstrap |
| [ARIMA](api/models.md#zukunft.models.ARIMA) | Local | Target and selected known columns | Native, bootstrap |
| [AutoRegressive](api/models.md#zukunft.models.AutoRegressive) | Local | Target and selected known columns | Native, bootstrap |
| [Theta](api/models.md#zukunft.models.Theta) | Local | Target | Native, bootstrap |
| [Croston](api/models.md#zukunft.models.Croston) | Local | Target | Native, bootstrap |
| [ADIDA](api/models.md#zukunft.models.ADIDA) | Local | Target | Native, bootstrap |
| [IMAPA](api/models.md#zukunft.models.IMAPA) | Local | Target | Native, bootstrap |
| [TSB](api/models.md#zukunft.models.TSB) | Local | Target | Native, bootstrap |
| [MSTL](api/models.md#zukunft.models.MSTL) | Local | Target | Native, bootstrap |
| [MFLES](api/models.md#zukunft.models.MFLES) | Local | Target | Native, bootstrap |
| [TBATS](api/models.md#zukunft.models.TBATS) | Local | Target | Native, bootstrap |
| [BATS](api/models.md#zukunft.models.BATS) | Local | Target | Native, bootstrap |
| [ARCH](api/models.md#zukunft.models.ARCH) | Local | Target | Native, bootstrap |
| [GARCH](api/models.md#zukunft.models.GARCH) | Local | Target | Native, bootstrap |
| [Constant](api/models.md#zukunft.models.Constant) | Local | Target | Native, bootstrap |

## Multivariate statistical models

Fit at least two series jointly. The series must have the same dates and cutoff.
Each known regressor must have one numeric value per date, shared by every series.
See [Forecast Australian tourism](../tutorials/hierarchies.ipynb).

| Class | Family | Inputs | Intervals |
| --- | --- | --- | --- |
| [VAR](api/models.md#zukunft.models.VAR) | Multivariate | Aligned targets and shared known columns | Native, bootstrap |
| [VECM](api/models.md#zukunft.models.VECM) | Multivariate | Aligned targets and shared known columns | Native, bootstrap |

## State-space models, distributed lags and seasonal decomposition

All six models run with the core installation. The Rust kernels handle
Kalman filtering, distributed lag regression and STL decomposition.
Use complete, unflagged training histories. For each joint model, align all series
and supply shared regressors as for VAR. These models accept new future inputs at
the fitted cutoff. Fit again after changing the training observations or dates.

| Class | Family | Inputs | Intervals |
| --- | --- | --- | --- |
| [SARIMAX](api/models.md#zukunft.models.SARIMAX) | Local | Target and selected known columns | Native |
| [ARDL](api/models.md#zukunft.models.ARDL) | Local | Target and selected known columns | Native |
| [STLForecast](api/models.md#zukunft.models.STLForecast) | Local | Target and selected known columns | Native |
| [UnobservedComponents](api/models.md#zukunft.models.UnobservedComponents) | Local | Target and selected known columns | Native |
| [VARMAX](api/models.md#zukunft.models.VARMAX) | Multivariate | Aligned targets and shared known columns | Native |
| [DynamicFactor](api/models.md#zukunft.models.DynamicFactor) | Multivariate | Aligned targets and shared known columns | Native |

## Component models, curves and prescribed values

These models run with the core installation. See how to
[compare seasonal forecasts](../tutorials/seasonal-models.ipynb).
Use complete, unflagged histories for the fitted models and refit after
changing the training window. Supply prescribed values separately by key and date.

| Class | Family | Inputs | Intervals |
| --- | --- | --- | --- |
| [ARAR](api/models.md#zukunft.models.ARAR) | Local | Target | Native |
| [ArpsExponential](api/models.md#zukunft.models.ArpsExponential) | Local | Rate | Native |
| [ArpsHarmonic](api/models.md#zukunft.models.ArpsHarmonic) | Local | Rate | Native |
| [ArpsHyperbolic](api/models.md#zukunft.models.ArpsHyperbolic) | Local | Rate | Native |
| [CurveFit](api/models.md#zukunft.models.CurveFit) | Local | Target and time | Conformal only |
| [ForecastKnownValues](api/models.md#zukunft.models.ForecastKnownValues) | Local | Separate schedule | Deterministic paths |
| [MAPA](api/models.md#zukunft.models.MAPA) | Local | Target | Conformal only |
| [Prophet](api/models.md#zukunft.models.Prophet) | Local | Target, time and selected known columns | Native |
| [STLForecaster](api/models.md#zukunft.models.STLForecaster) | Local | Target and component regressors | Conformal only |
| [ThetaModular](api/models.md#zukunft.models.ThetaModular) | Local | Target and component regressors | Conformal only |

## Tabular strategies

The [tabular strategies](../tutorials/tabular.ipynb) train across all series by default,
except for SklearnModel, which fits each series separately. Set `by` on a pooled
strategy to fit one estimator per group. Quantile regression requires a supported estimator.

| Class | Family | Inputs | Intervals |
| --- | --- | --- | --- |
| [Direct](api/models.md#zukunft.models.Direct) | Tabular | Static columns, known columns, and features. Target and observed values through lags | Quantile regression |
| [DirRec](api/models.md#zukunft.models.DirRec) | Tabular | First-step features, static and known columns, and earlier predictions | Conformal only |
| [MultiOutput](api/models.md#zukunft.models.MultiOutput) | Tabular | Static columns, known columns, and features. Target and observed values through lags | Conformal only |
| [Recursive](api/models.md#zukunft.models.Recursive) | Tabular | Static columns, known columns, and features. Target and observed values through lags | Bootstrap |
| [SklearnModel](api/models.md#zukunft.models.SklearnModel) | Local | Selected numeric known columns | Conformal only |

## Neural networks

Install the `torch` extra to [train a network](../tutorials/neural.ipynb). Multivariate networks need aligned series and the same set of keys at prediction time. Point losses require conformal calibration for intervals.

| Class | Family | Inputs | Intervals |
| --- | --- | --- | --- |
| [MLP](api/models.md#zukunft.models.MLP) | Univariate | Target, static, known, and observed | Quantile and distribution losses |
| [NBEATS](api/models.md#zukunft.models.NBEATS) | Univariate | Target | Quantile and distribution losses |
| [NBEATSx](api/models.md#zukunft.models.NBEATSx) | Univariate | Target, static, known, and observed | Quantile and distribution losses |
| [NHITS](api/models.md#zukunft.models.NHITS) | Univariate | Target, static, known, and observed | Quantile and distribution losses |
| [Linear](api/models.md#zukunft.models.Linear) | Univariate | Target | Quantile and distribution losses |
| [DLinear](api/models.md#zukunft.models.DLinear) | Univariate | Target | Quantile and distribution losses |
| [RBF](api/models.md#zukunft.models.RBF) | Univariate | Target | Quantile and distribution losses |
| [NLinear](api/models.md#zukunft.models.NLinear) | Univariate | Target | Quantile and distribution losses |
| [TiDE](api/models.md#zukunft.models.TiDE) | Univariate | Target, static, known, and observed | Quantile and distribution losses |
| [DeepNPTS](api/models.md#zukunft.models.DeepNPTS) | Univariate | Target, static, known, and observed | Quantile and distribution losses |
| [MLPMultivariate](api/models.md#zukunft.models.MLPMultivariate) | Multivariate | Target, static, known, and observed | Quantile and distribution losses |
| [SCINet](api/models.md#zukunft.models.SCINet) | Multivariate | Target | Quantile and distribution losses |
| [SOFTS](api/models.md#zukunft.models.SOFTS) | Multivariate | Target, static, known, and observed | Quantile and distribution losses |
| [SOFTSSharp](api/models.md#zukunft.models.SOFTSSharp) | Multivariate | Target, static, known, and observed | Quantile and distribution losses |
| [TimeMixer](api/models.md#zukunft.models.TimeMixer) | Multivariate | Target, static, known, and observed | Quantile and distribution losses |
| [TSMixer](api/models.md#zukunft.models.TSMixer) | Multivariate | Target | Quantile and distribution losses |
| [TSMixerx](api/models.md#zukunft.models.TSMixerx) | Multivariate | Target, static, known, and observed | Quantile and distribution losses |
| [XLinear](api/models.md#zukunft.models.XLinear) | Multivariate | Target, static, known, and observed | Quantile and distribution losses |
| [RNN](api/models.md#zukunft.models.RNN) | Univariate | Target, static, known, and observed | Quantile and distribution losses |
| [LSTM](api/models.md#zukunft.models.LSTM) | Univariate | Target, static, known, and observed | Quantile and distribution losses |
| [GRU](api/models.md#zukunft.models.GRU) | Univariate | Target, static, known, and observed | Quantile and distribution losses |
| [DilatedRNN](api/models.md#zukunft.models.DilatedRNN) | Univariate | Target, static, known, and observed | Quantile and distribution losses |
| [DeepAR](api/models.md#zukunft.models.DeepAR) | Univariate | Target, static, known, and observed | Quantile and distribution losses |
| [xLSTM](api/models.md#zukunft.models.xLSTM) | Univariate | Target, static, known, and observed | Quantile and distribution losses |
| [TCN](api/models.md#zukunft.models.TCN) | Univariate | Target, static, known, and observed | Quantile and distribution losses |
| [BiTCN](api/models.md#zukunft.models.BiTCN) | Univariate | Target, static, known, and observed | Quantile and distribution losses |
| [TimesNet](api/models.md#zukunft.models.TimesNet) | Univariate | Target, static, known, and observed | Quantile and distribution losses |
| [TFT](api/models.md#zukunft.models.TFT) | Univariate | Target, static, known, and observed | Quantile and distribution losses |
| [VanillaTransformer](api/models.md#zukunft.models.VanillaTransformer) | Univariate | Target, static, known, and observed | Quantile and distribution losses |
| [Informer](api/models.md#zukunft.models.Informer) | Univariate | Target, static, known, and observed | Quantile and distribution losses |
| [Autoformer](api/models.md#zukunft.models.Autoformer) | Univariate | Target, static, known, and observed | Quantile and distribution losses |
| [FEDformer](api/models.md#zukunft.models.FEDformer) | Univariate | Target, static, known, and observed | Quantile and distribution losses |
| [PatchTST](api/models.md#zukunft.models.PatchTST) | Univariate | Target | Quantile and distribution losses |
| [iTransformer](api/models.md#zukunft.models.iTransformer) | Multivariate | Target, static, known, and observed | Quantile and distribution losses |
| [TimeXer](api/models.md#zukunft.models.TimeXer) | Multivariate | Target, static, known, and observed | Quantile and distribution losses |
| [KAN](api/models.md#zukunft.models.KAN) | Univariate | Target, static, known, and observed | Quantile and distribution losses |
| [RMoK](api/models.md#zukunft.models.RMoK) | Multivariate | Target, static, known, and observed | Quantile and distribution losses |
| [StemGNN](api/models.md#zukunft.models.StemGNN) | Multivariate | Target, static, known, and observed | Quantile and distribution losses |
| [TimeLLM](api/models.md#zukunft.models.TimeLLM) | Univariate | Target, static, known, and observed | Quantile and distribution losses |
| [HINT](api/models.md#zukunft.models.HINT) | Multivariate | Target, static, known, and observed | Quantile and distribution losses |

## Pretrained models

Install the [extra for your checkpoint](dependencies.md#pretrained-models). The model can interpolate quantiles within the range of the checkpoint.

| Class | Family | Inputs | Intervals |
| --- | --- | --- | --- |
| [Chronos](api/models.md#zukunft.models.Chronos) | Checkpoint | Target, known, and observed (Chronos-2 and Chronos-3) | Native |
| [TimesFM](api/models.md#zukunft.models.TimesFM) | Checkpoint | Target, plus static and known with JAX and scikit-learn | Native |

## Combined models

Fit named members in the same forecaster. Nested models use the enclosing forecaster's uncertainty method.

| Class | Family | Inputs | Intervals |
| --- | --- | --- | --- |
| [Ensemble](api/models.md#zukunft.models.Ensemble) | Combined | Member predictions | From members |
| [Stack](api/models.md#zukunft.models.Stack) | Combined | Member predictions | From members |
| [Bag](api/models.md#zukunft.models.Bag) | Combined | Nested model inputs | From members |
| [Residual](api/models.md#zukunft.models.Residual) | Combined | Base model inputs and residuals | From members |
| [Hurdle](api/models.md#zukunft.models.Hurdle) | Combined | Static columns, known columns, and features | Conformal only |
