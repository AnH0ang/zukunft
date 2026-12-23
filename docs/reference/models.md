# Model catalog

Start with the inputs you can supply at forecast time. Use
[`Forecaster.inputs`](api/zukunft.md#zukunft.Forecaster.inputs) to check
which columns each model reads. Select a class name for its parameters
or see the [installation guide](dependencies.md) for optional packages.

| Goal | Model family | Example |
| --- | --- | --- |
| Fit a separate model to each series | [Statistical models](#statistical-models) | [Compare five passenger forecasts](../tutorials/statistical.ipynb) |
| Use a regressor with lag and calendar features | [Tabular strategies](#tabular-strategies) | [Compare LightGBM strategies](../tutorials/tabular.ipynb) |
| Learn from sequences of observations | [Neural networks](#neural-networks) | [Train NHITS](../tutorials/neural.ipynb) |
| Use existing model weights | [Pretrained models](#pretrained-models) | [Check checkpoint inputs](../tutorials/pretrained.ipynb) |
| Combine the strengths of several models | [Combined models](#combined-models) | [Learn ensemble weights](../how-to/ensemble.ipynb) |

[Conformal calibration](../explanation/uncertainty.md) is available across
families. The tables list the other interval methods each model supports.

## Statistical models

Each model fits one series at a time. For a model with regressors,
declare the known columns in both the panel and the model. Supply their
values for the entire horizon.

| Class | Method | Inputs | Intervals |
| --- | --- | --- | --- |
| [`HistoricAverage`](api/models.md#zukunft.models.HistoricAverage) | Mean of the full history | Target | Native, bootstrap |
| [`Naive`](api/models.md#zukunft.models.Naive) | Last observation | Target | Native, bootstrap |
| [`RandomWalkWithDrift`](api/models.md#zukunft.models.RandomWalkWithDrift) | Last value plus average change | Target | Native, bootstrap |
| [`SeasonalNaive`](api/models.md#zukunft.models.SeasonalNaive) | Last value at the same seasonal position | Target | Native, bootstrap |
| [`WindowAverage`](api/models.md#zukunft.models.WindowAverage) | Mean of recent observations | Target | Native, bootstrap |
| [`SeasonalWindowAverage`](api/models.md#zukunft.models.SeasonalWindowAverage) | Mean at the same position in recent seasons | Target | Native, bootstrap |
| [`SimpleExponentialSmoothing`](api/models.md#zukunft.models.SimpleExponentialSmoothing) | Smoothed level | Target | Native, bootstrap |
| [`SeasonalExponentialSmoothing`](api/models.md#zukunft.models.SeasonalExponentialSmoothing) | Separate level for each seasonal position | Target | Native, bootstrap |
| [`Holt`](api/models.md#zukunft.models.Holt) | Smoothed level and trend | Target | Native, bootstrap |
| [`HoltWinters`](api/models.md#zukunft.models.HoltWinters) | Level, trend, and seasonality | Target | Native, bootstrap |
| [`AutoARIMA`](api/models.md#zukunft.models.AutoARIMA) | Automatic ARIMA order selection | Target and selected known columns | Native, bootstrap |
| [`AutoETS`](api/models.md#zukunft.models.AutoETS) | Automatic exponential smoothing selection | Target | Native, bootstrap |
| [`AutoTheta`](api/models.md#zukunft.models.AutoTheta) | Automatic Theta variant selection | Target | Native, bootstrap |
| [`AutoCES`](api/models.md#zukunft.models.AutoCES) | Complex exponential smoothing | Target | Native, bootstrap |
| [`AutoMFLES`](api/models.md#zukunft.models.AutoMFLES) | Validation to choose boosting settings | Target | Native, bootstrap |
| [`AutoTBATS`](api/models.md#zukunft.models.AutoTBATS) | Automatic selection of transformations, trend, and damping | Target | Native, bootstrap |
| [`ARIMA`](api/models.md#zukunft.models.ARIMA) | Autoregression, differencing, and moving averages | Target and selected known columns | Native, bootstrap |
| [`AutoRegressive`](api/models.md#zukunft.models.AutoRegressive) | Regression on selected lags | Target and selected known columns | Native, bootstrap |
| [`Theta`](api/models.md#zukunft.models.Theta) | Trend and smoothed short-term changes | Target | Native, bootstrap |
| [`Croston`](api/models.md#zukunft.models.Croston) | Separate demand sizes and intervals between sales | Target | Native, bootstrap |
| [`ADIDA`](api/models.md#zukunft.models.ADIDA) | Smoothing after time aggregation | Target | Native, bootstrap |
| [`IMAPA`](api/models.md#zukunft.models.IMAPA) | Averages across time aggregation levels | Target | Native, bootstrap |
| [`TSB`](api/models.md#zukunft.models.TSB) | Demand size and probability of a sale | Target | Native, bootstrap |
| [`MSTL`](api/models.md#zukunft.models.MSTL) | Decomposition of multiple seasonal cycles | Target | Native, bootstrap |
| [`MFLES`](api/models.md#zukunft.models.MFLES) | Boosted trend, seasonality, and residuals | Target | Native, bootstrap |
| [`TBATS`](api/models.md#zukunft.models.TBATS) | Trigonometric seasonal patterns | Target | Native, bootstrap |
| [`ARCH`](api/models.md#zukunft.models.ARCH) | Variance from past squared errors | Target | Native, bootstrap |
| [`GARCH`](api/models.md#zukunft.models.GARCH) | Variance from past squared errors and variances | Target | Native, bootstrap |
| [`Constant`](api/models.md#zukunft.models.Constant) | A fixed value | Target | Native, bootstrap |

## Tabular strategies

Install `zukunft[gbm]` for the supported regressors. Each strategy trains
across series or within the groups you specify. Use lags to include past
targets and observed values. Quantile regression requires an estimator
that supports the requested quantiles.

| Class | Method | Inputs | Intervals |
| --- | --- | --- | --- |
| [`Direct`](api/models.md#zukunft.models.Direct) | One model per step or block | Static, known, and derived features | Quantile regression |
| [`MultiOutput`](api/models.md#zukunft.models.MultiOutput) | One model that predicts all steps together | Static, known, and derived features | Conformal only |
| [`Recursive`](api/models.md#zukunft.models.Recursive) | One model that uses its previous predictions | Static, known, and derived features | Bootstrap |

## Neural networks

Install `zukunft[torch]`. A univariate network processes one series at a
time, even when it trains across series. A multivariate network needs
aligned series and the same set of keys at prediction time. If you train
with a point loss, use conformal calibration for intervals.

| Class | Family | Inputs | Intervals |
| --- | --- | --- | --- |
| [`MLP`](api/models.md#zukunft.models.MLP) | Univariate | Target, static, known, and observed | Quantile and distribution losses |
| [`NBEATS`](api/models.md#zukunft.models.NBEATS) | Univariate | Target | Quantile and distribution losses |
| [`NBEATSx`](api/models.md#zukunft.models.NBEATSx) | Univariate | Target, static, known, and observed | Quantile and distribution losses |
| [`NHITS`](api/models.md#zukunft.models.NHITS) | Univariate | Target, static, known, and observed | Quantile and distribution losses |
| [`NLinear`](api/models.md#zukunft.models.NLinear) | Univariate | Target | Quantile and distribution losses |
| [`TiDE`](api/models.md#zukunft.models.TiDE) | Univariate | Target, static, known, and observed | Quantile and distribution losses |
| [`DeepNPTS`](api/models.md#zukunft.models.DeepNPTS) | Univariate | Target, static, known, and observed | Quantile and distribution losses |
| [`MLPMultivariate`](api/models.md#zukunft.models.MLPMultivariate) | Multivariate | Target, static, known, and observed | Quantile and distribution losses |
| [`SOFTS`](api/models.md#zukunft.models.SOFTS) | Multivariate | Target, static, known, and observed | Quantile and distribution losses |
| [`SOFTSSharp`](api/models.md#zukunft.models.SOFTSSharp) | Multivariate | Target, static, known, and observed | Quantile and distribution losses |
| [`TimeMixer`](api/models.md#zukunft.models.TimeMixer) | Multivariate | Target, static, known, and observed | Quantile and distribution losses |
| [`TSMixer`](api/models.md#zukunft.models.TSMixer) | Multivariate | Target | Quantile and distribution losses |
| [`TSMixerx`](api/models.md#zukunft.models.TSMixerx) | Multivariate | Target, static, known, and observed | Quantile and distribution losses |
| [`XLinear`](api/models.md#zukunft.models.XLinear) | Multivariate | Target, static, known, and observed | Quantile and distribution losses |
| [`RNN`](api/models.md#zukunft.models.RNN) | Univariate | Target, static, known, and observed | Quantile and distribution losses |
| [`LSTM`](api/models.md#zukunft.models.LSTM) | Univariate | Target, static, known, and observed | Quantile and distribution losses |
| [`GRU`](api/models.md#zukunft.models.GRU) | Univariate | Target, static, known, and observed | Quantile and distribution losses |
| [`DilatedRNN`](api/models.md#zukunft.models.DilatedRNN) | Univariate | Target, static, known, and observed | Quantile and distribution losses |
| [`DeepAR`](api/models.md#zukunft.models.DeepAR) | Univariate | Target, static, known, and observed | Quantile and distribution losses |
| [`xLSTM`](api/models.md#zukunft.models.xLSTM) | Univariate | Target, static, known, and observed | Quantile and distribution losses |
| [`TCN`](api/models.md#zukunft.models.TCN) | Univariate | Target, static, known, and observed | Quantile and distribution losses |
| [`BiTCN`](api/models.md#zukunft.models.BiTCN) | Univariate | Target, static, known, and observed | Quantile and distribution losses |
| [`TimesNet`](api/models.md#zukunft.models.TimesNet) | Univariate | Target, static, known, and observed | Quantile and distribution losses |
| [`TFT`](api/models.md#zukunft.models.TFT) | Univariate | Target, static, known, and observed | Quantile and distribution losses |
| [`VanillaTransformer`](api/models.md#zukunft.models.VanillaTransformer) | Univariate | Target, static, known, and observed | Quantile and distribution losses |
| [`Informer`](api/models.md#zukunft.models.Informer) | Univariate | Target, static, known, and observed | Quantile and distribution losses |
| [`Autoformer`](api/models.md#zukunft.models.Autoformer) | Univariate | Target, static, known, and observed | Quantile and distribution losses |
| [`FEDformer`](api/models.md#zukunft.models.FEDformer) | Univariate | Target, static, known, and observed | Quantile and distribution losses |
| [`PatchTST`](api/models.md#zukunft.models.PatchTST) | Univariate | Target | Quantile and distribution losses |
| [`iTransformer`](api/models.md#zukunft.models.iTransformer) | Multivariate | Target, static, known, and observed | Quantile and distribution losses |
| [`TimeXer`](api/models.md#zukunft.models.TimeXer) | Multivariate | Target, static, known, and observed | Quantile and distribution losses |
| [`KAN`](api/models.md#zukunft.models.KAN) | Univariate | Target, static, known, and observed | Quantile and distribution losses |
| [`RMoK`](api/models.md#zukunft.models.RMoK) | Multivariate | Target, static, known, and observed | Quantile and distribution losses |
| [`StemGNN`](api/models.md#zukunft.models.StemGNN) | Multivariate | Target, static, known, and observed | Quantile and distribution losses |
| [`TimeLLM`](api/models.md#zukunft.models.TimeLLM) | Univariate | Target, static, known, and observed | Quantile and distribution losses |
| [`HINT`](api/models.md#zukunft.models.HINT) | Multivariate | Target, static, known, and observed | Quantile and distribution losses |

## Pretrained models

Install the [extra for your checkpoint](dependencies.md#pretrained-models).
zukunft can interpolate quantiles within the range the checkpoint provides.

| Class | Family | Inputs | Intervals |
| --- | --- | --- | --- |
| [`Chronos`](api/models.md#zukunft.models.Chronos) | Checkpoint | Target, known, and observed (Chronos-2 and Chronos-3) | Native |
| [`TimesFM`](api/models.md#zukunft.models.TimesFM) | Checkpoint | Target, plus static and known with JAX and scikit-learn | Native |

## Combined models

For `Ensemble` and `Stack`, define the members in the same forecaster.
Nested models use the forecaster's uncertainty method.

| Class | Method | Inputs | Intervals |
| --- | --- | --- | --- |
| [`Ensemble`](api/models.md#zukunft.models.Ensemble) | Combine named forecasts | Member predictions | From members |
| [`Stack`](api/models.md#zukunft.models.Stack) | Regress on validation forecasts | Member predictions | From members |
| [`Bag`](api/models.md#zukunft.models.Bag) | Refit with different seeds | Nested model inputs | From members |
| [`Residual`](api/models.md#zukunft.models.Residual) | Predict errors in a base forecast | Base model inputs and residuals | From members |
| [`Hurdle`](api/models.md#zukunft.models.Hurdle) | Model the probability and size of demand separately | Static, known, and features | Conformal only |
