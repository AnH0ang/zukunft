# Public API directory

Use `import zukunft as zk`. The top-level namespace below is `zk`. In each section, follow a name to its signature, arguments and examples. Class members appear under their class. Methods shared by a family of models appear once in the [model reference](models.md).

For a task-based route, start with the [feature guide](../index.md).

## zk

| Name | Purpose |
| --- | --- |
| [`Batch`](zukunft.md#zukunft.Batch) | One complete set of series with their column declaration. |
| [`Batch.windows`](zukunft.md#zukunft.Batch.windows) | Return past and future target windows without crossing series boundaries. |
| [`Capabilities`](zukunft.md#zukunft.Capabilities) | Declare supported roles and what must be fixed at training time. |
| [`Capabilities.replace`](zukunft.md#zukunft.Capabilities.replace) | Return a copy with the named settings changed. |
| [`Fitted`](zukunft.md#zukunft.Fitted) | Trained models, parameter frames, and the original forecast specification. |
| [`Fitted.adjust`](zukunft.md#zukunft.Fitted.adjust) | Apply the fitted adjustments or just the output constraints. |
| [`Fitted.combine_members`](zukunft.md#zukunft.Fitted.combine_members) | Apply the fitted combination rule to the aligned member forecasts. |
| [`Fitted.components`](zukunft.md#zukunft.Fitted.components) | Decompose predictions into trend, seasonality and regressor contributions. |
| [`Fitted.importance`](zukunft.md#zukunft.Fitted.importance) | Collect available estimator importances by step. |
| [`Fitted.insample`](zukunft.md#zukunft.Fitted.insample) | Collect one-step predictions with raw observations. |
| [`Fitted.missing`](zukunft.md#zukunft.Fitted.missing) | List missing future covariates within their declared lead times. |
| [`Fitted.predict`](zukunft.md#zukunft.Fitted.predict) | Forecast from the trained parameters, optionally updating the history. |
| [`Fitted.predict_raw`](zukunft.md#zukunft.Fitted.predict_raw) | Predict each fitted model before applying adjustments and calibration. |
| [`Fitted.report`](zukunft.md#zukunft.Fitted.report) | Return one status and any substitution reason per series and model. |
| [`Fitted.residuals`](zukunft.md#zukunft.Fitted.residuals) | Subtract fitted values from observations. |
| [`Fitted.sample`](zukunft.md#zukunft.Fitted.sample) | Simulate reproducible joint or independent forecast paths. |
| [`Fitted.save`](zukunft.md#zukunft.Fitted.save) | Write a version-stamped spec, Parquet states and model payloads. |
| [`Forecaster`](zukunft.md#zukunft.Forecaster) | Describe the named models and stages for an immutable forecast procedure. |
| [`Forecaster.calibrations`](zukunft.md#zukunft.Forecaster.calibrations) | Plan inner backtests once for both explain and fit. |
| [`Forecaster.dependencies`](zukunft.md#zukunft.Forecaster.dependencies) | Select outputs and their transitive members in training order. |
| [`Forecaster.fit`](zukunft.md#zukunft.Forecaster.fit) | Train all models once at the panel cutoff. |
| [`Forecaster.forecast`](zukunft.md#zukunft.Forecaster.forecast) | Fit and predict, restricting independent series before training. |
| [`Forecaster.inputs`](zukunft.md#zukunft.Forecaster.inputs) | Resolve input names and role bindings without training. |
| [`Forecaster.is_local`](zukunft.md#zukunft.Forecaster.is_local) | Whether every trained model is local. |
| [`Forecaster.plan_fits`](zukunft.md#zukunft.Forecaster.plan_fits) | Validate the forecast plan and list all required model fits. |
| [`Forecaster.reconciles`](zukunft.md#zukunft.Forecaster.reconciles) | Whether the last adjustment reconciles the hierarchy. |
| [`Forecaster.replace`](zukunft.md#zukunft.Forecaster.replace) | Return a copy with the named settings changed. |
| [`Forecaster.training_frame`](zukunft.md#zukunft.Forecaster.training_frame) | Inspect the transformed history for one model and step. |
| [`Forecaster.uses_multiple_series`](zukunft.md#zukunft.Forecaster.uses_multiple_series) | Whether a prediction depends on other series in the panel. |
| [`GlobalModel`](zukunft.md#zukunft.GlobalModel) | A model trained on batches of complete series. |
| [`GlobalModel.fit`](zukunft.md#zukunft.GlobalModel.fit) | Learn shared parameters from batches of complete series. |
| [`GlobalModel.predict`](zukunft.md#zukunft.GlobalModel.predict) | Return forecasts with key and timestamp columns for each series. |
| [`Hierarchy`](zukunft.md#zukunft.Hierarchy) | Specify levels of aggregation, ending with the original panel keys. |
| [`Hierarchy.aggregate_panel`](zukunft.md#zukunft.Hierarchy.aggregate_panel) | Build grouping sets as a lazy concatenation of reductions. |
| [`Hierarchy.dimensions`](zukunft.md#zukunft.Hierarchy.dimensions) | All identities needed to address series at every level. |
| [`Hierarchy.links`](zukunft.md#zukunft.Hierarchy.links) | Map each bottom series to its parent at every aggregation level. |
| [`Hierarchy.matrix`](zukunft.md#zukunft.Hierarchy.matrix) | Return one row per nonzero entry in the summing matrix. |
| [`Hierarchy.replace`](zukunft.md#zukunft.Hierarchy.replace) | Return a new hierarchy with the specified levels. |
| [`LocalModel`](zukunft.md#zukunft.LocalModel) | One dictionary of Polars-compatible state per series. |
| [`LocalModel.fit`](zukunft.md#zukunft.LocalModel.fit) | Estimate one series and return its state as named values. |
| [`LocalModel.predict`](zukunft.md#zukunft.LocalModel.predict) | Return one prediction per future step for this series. |
| [`Metric`](zukunft.md#zukunft.Metric) | A named aggregate expression and its optimization direction. |
| [`Metric.bind`](zukunft.md#zukunft.Metric.bind) | Return the evaluation inputs and the expression to aggregate. |
| [`Metric.direction`](zukunft.md#zukunft.Metric.direction) | Direction used by Optuna and model selection. |
| [`Metric.replace`](zukunft.md#zukunft.Metric.replace) | Return a variant, using a custom metric when replacing the formula. |
| [`Panel`](zukunft.md#zukunft.Panel) | Declare one regularly spaced target for each combination of keys. |
| [`Panel.aggregate`](zukunft.md#zukunft.Panel.aggregate) | Add aggregate series at each hierarchy level. |
| [`Panel.as_of`](zukunft.md#zukunft.Panel.as_of) | Mask each time-dependent role beyond its availability boundary. |
| [`Panel.cutoffs`](zukunft.md#zukunft.Panel.cutoffs) | Resolve the last training timestamp for each series. |
| [`Panel.dtype`](zukunft.md#zukunft.Panel.dtype) | Return the data type of the time column. |
| [`Panel.expanding_starts`](zukunft.md#zukunft.Panel.expanding_starts) | Find common series starts that can be reused across expanding folds. |
| [`Panel.extend`](zukunft.md#zukunft.Panel.extend) | Add missing future rows through horizon h, copying static attributes. |
| [`Panel.featurize`](zukunft.md#zukunft.Panel.featurize) | Build the role-safe feature frame with lags clamped at step. |
| [`Panel.fold`](zukunft.md#zukunft.Panel.fold) | Create an as-of panel with optional precomputed starts for validation. |
| [`Panel.future`](zukunft.md#zukunft.Panel.future) | Build the key and time grid for the requested forecast horizon. |
| [`Panel.history_grid`](zukunft.md#zukunft.Panel.history_grid) | Build a complete time grid from each series start through its cutoff. |
| [`Panel.indexed`](zukunft.md#zukunft.Panel.indexed) | Index observations relative to the cutoff, starting the forecast at step one. |
| [`Panel.profile`](zukunft.md#zukunft.Panel.profile) | Summarize non-null length, zero share, demand interval and squared CV. |
| [`Panel.replace`](zukunft.md#zukunft.Panel.replace) | Return a variant, resolving any new selectors and checking the schema. |
| [`Panel.roles`](zukunft.md#zukunft.Panel.roles) | Return the column names a model can read. |
| [`Panel.validate`](zukunft.md#zukunft.Panel.validate) | Report grid, coverage and static attribute problems by series. |
| [`Panel.with_cutoff`](zukunft.md#zukunft.Panel.with_cutoff) | Attach each series cutoff to its rows. |
| [`Roles`](zukunft.md#zukunft.Roles) | Column roles after selector resolution. |
| [`Routed`](zukunft.md#zukunft.Routed) | Partition series by the first matching predicate on their training profiles. |
| [`Routed.fit`](zukunft.md#zukunft.Routed.fit) | Fit each procedure using only its assigned keys. |
| [`Routed.forecast`](zukunft.md#zukunft.Routed.forecast) | Fit and predict at the requested horizon. |
| [`Routed.plan_fits`](zukunft.md#zukunft.Routed.plan_fits) | List the model fits required by this procedure and its child forecasts. |
| [`Routed.replace`](zukunft.md#zukunft.Routed.replace) | Return a variant of the routing rules. |
| [`Tuned`](zukunft.md#zukunft.Tuned) | Run a fresh study entirely inside each training cutoff. |
| [`Tuned.fit`](zukunft.md#zukunft.Tuned.fit) | Rebuild and fit the winning specification on all available history. |
| [`Tuned.forecast`](zukunft.md#zukunft.Tuned.forecast) | Fit and predict at the requested horizon. |
| [`Tuned.plan_fits`](zukunft.md#zukunft.Tuned.plan_fits) | List the model fits required by this procedure and its child forecasts. |
| [`Tuned.replace`](zukunft.md#zukunft.Tuned.replace) | Return a copy with the named settings changed. |
| [`across`](zukunft.md#zukunft.across) | Reduce over series observed at a common time. |
| [`backtest`](zukunft.md#zukunft.backtest) | Forecast each cutoff and attach raw actuals and the fold number. |
| [`combine`](zukunft.md#zukunft.combine) | Apply member weights to points and each quantile on the original scale. |
| [`evaluate`](zukunft.md#zukunft.evaluate) | Pool observations in each group and evaluate all supplied score expressions. |
| [`explain`](zukunft.md#zukunft.explain) | Validate schema bindings and list model fits without training. |
| [`fourier`](zukunft.md#zukunft.fourier) | Construct sine and cosine harmonics on the ordered time grid. |
| [`history`](zukunft.md#zukunft.history) | Summarize training history once per series. |
| [`holidays`](zukunft.md#zukunft.holidays) | Look up country holidays on a calendar spanning 1900 to 2200. |
| [`interval`](zukunft.md#zukunft.interval) | Convert central interval probabilities to sorted quantile levels. |
| [`lag`](zukunft.md#zukunft.lag) | Return a reference to a past target or observed value. |
| [`lags`](zukunft.md#zukunft.lags) | Build several lag references for a single column. |
| [`load`](zukunft.md#zukunft.load) | Load a trusted fitted directory after checking package versions. |
| [`objective`](zukunft.md#zukunft.objective) | Create an ordinary Optuna callable with one pruning step per fold. |
| [`override`](zukunft.md#zukunft.override) | Append manually supplied point predictions as an additional model. |
| [`recency`](zukunft.md#zukunft.recency) | Return exponentially decaying weights relative to the cutoff. |
| [`select`](zukunft.md#zukunft.select) | Select the winning model in each group, breaking ties by name. |
| [`tune`](zukunft.md#zukunft.tune) | Optimize model specifications and return a study with a Polars view. |
| [`weights`](zukunft.md#zukunft.weights) | Estimate normalized inverse-error or winner-takes-all weights. |
| [`window`](zukunft.md#zukunft.window) | Reduce over trailing rows within a series. |
| [`with_actual`](zukunft.md#zukunft.with_actual) | Attach the original target using a null-safe key and time join. |

## zk.adjustments

| Name | Purpose |
| --- | --- |
| [`clip`](adjustments.md#zukunft.adjustments.clip) | Bound points, quantiles and paths. |
| [`multiplier`](adjustments.md#zukunft.adjustments.multiplier) | Learn a group-wise ratio of observed to forecast totals. |
| [`reconcile`](adjustments.md#zukunft.adjustments.reconcile) | Make forecasts agree across a hierarchy. |
| [`round`](adjustments.md#zukunft.adjustments.round) | Round forecasts to the given number of decimal places. |

## zk.datasets

| Name | Purpose |
| --- | --- |
| [`Dataset`](datasets.md#zukunft.datasets.Dataset) | A benchmark with its training view and held-out observations. |
| [`air_passengers`](datasets.md#zukunft.datasets.air_passengers) | Return monthly international air passengers in thousands, 1949 to 1960. |
| [`catalog`](datasets.md#zukunft.datasets.catalog) | List dataset identifiers, origins and file checksums. |
| [`hierarchical`](datasets.md#zukunft.datasets.hierarchical) | Load a published hierarchical benchmark. |
| [`long_horizon`](datasets.md#zukunft.datasets.long_horizon) | Load long-horizon targets from the N-HiTS benchmark. |
| [`m1`](datasets.md#zukunft.datasets.m1) | Load a group from the M1 forecasting competition. |
| [`m3`](datasets.md#zukunft.datasets.m3) | Load a group from the M3 forecasting competition. |
| [`m4`](datasets.md#zukunft.datasets.m4) | Load a group from the M4 forecasting competition. |
| [`m5`](datasets.md#zukunft.datasets.m5) | Load store-item daily sales with the 28-day M5 evaluation split. |
| [`monash`](datasets.md#zukunft.datasets.monash) | Load a pinned Monash archive series collection. |
| [`synthetic`](datasets.md#zukunft.datasets.synthetic) | Generate seasonal signals with linear trends and independent noise. |
| [`tourism`](datasets.md#zukunft.datasets.tourism) | Load a tourism competition panel from Monash. |
| [`vn1`](datasets.md#zukunft.datasets.vn1) | Load weekly sales from all three VN1 competition phases. |
| [`vn2`](datasets.md#zukunft.datasets.vn2) | Load weekly VN2 sales, holding out the eight competition weeks. |

## zk.metrics

| Name | Purpose |
| --- | --- |
| [`Metric`](metrics.md#zukunft.metrics.Metric) | A named aggregate expression and its optimization direction. |
| [`Metric.bind`](metrics.md#zukunft.metrics.Metric.bind) | Return the evaluation inputs and the expression to aggregate. |
| [`Metric.direction`](metrics.md#zukunft.metrics.Metric.direction) | Direction used by Optuna and model selection. |
| [`Metric.replace`](metrics.md#zukunft.metrics.Metric.replace) | Return a variant, using a custom metric when replacing the formula. |
| [`bias`](metrics.md#zukunft.metrics.bias) | Mean signed overprediction. |
| [`cost`](metrics.md#zukunft.metrics.cost) | Average linear shortage and surplus cost. |
| [`coverage`](metrics.md#zukunft.metrics.coverage) | Share of observations inside an inclusive prediction interval. |
| [`crps`](metrics.md#zukunft.metrics.crps) | Approximate the continuous ranked probability score by twice mean pinball loss. |
| [`custom`](metrics.md#zukunft.metrics.custom) | Name a score with a Polars alias and set its direction. |
| [`mae`](metrics.md#zukunft.metrics.mae) | Mean absolute error. |
| [`mape`](metrics.md#zukunft.metrics.mape) | Mean absolute percentage error as a fraction, excluding zero actuals. |
| [`mase`](metrics.md#zukunft.metrics.mase) | Mean absolute error scaled by historical seasonal differences. |
| [`mse`](metrics.md#zukunft.metrics.mse) | Mean squared error. |
| [`pinball`](metrics.md#zukunft.metrics.pinball) | Average asymmetric absolute loss over the indicated quantiles or all present. |
| [`rmse`](metrics.md#zukunft.metrics.rmse) | Root mean squared error. |
| [`rmsse`](metrics.md#zukunft.metrics.rmsse) | Root mean squared error relative to seasonal naive squared error. |
| [`skill`](metrics.md#zukunft.metrics.skill) | Proportional improvement in MAE relative to a named model. |
| [`smape`](metrics.md#zukunft.metrics.smape) | Symmetric mean absolute percentage error on the M4 scale. |
| [`wape`](metrics.md#zukunft.metrics.wape) | Total absolute error divided by total absolute demand. |
| [`winkler`](metrics.md#zukunft.metrics.winkler) | Interval width plus asymmetric penalties for missed observations. |

## zk.models

| Name | Purpose |
| --- | --- |
| [`ADIDA`](models.md#zukunft.models.ADIDA) | Aggregate intermittent demand into buckets before smoothing. |
| [`ARCH`](models.md#zukunft.models.ARCH) | Model conditional variance with lagged squared innovations. |
| [`ARCH.settings`](models.md#zukunft.models.ARCH.settings) | Encode the ARCH and GARCH lag orders for the volatility kernel. |
| [`ARIMA`](models.md#zukunft.models.ARIMA) | Fit an ARIMA(p, d, q) model with optional seasonal terms and regressors. |
| [`AutoARIMA`](models.md#zukunft.models.AutoARIMA) | Select seasonal ARIMA orders through a stepwise search. |
| [`AutoCES`](models.md#zukunft.models.AutoCES) | Select a complex exponential smoother for the observed series. |
| [`AutoETS`](models.md#zukunft.models.AutoETS) | Select an exponential smoothing state-space model by AICc. |
| [`AutoMFLES`](models.md#zukunft.models.AutoMFLES) | Choose the boosting configuration on a temporal validation window. |
| [`AutoMFLES.settings`](models.md#zukunft.models.AutoMFLES.settings) | Use the holdout length as the kernel’s validation horizon. |
| [`AutoRegressive`](models.md#zukunft.models.AutoRegressive) | Fit an autoregression using all lags up to an order or explicit lag indices. |
| [`AutoRegressive.durations`](models.md#zukunft.models.AutoRegressive.durations) | Resolve target lag durations at the panel frequency. |
| [`AutoRegressive.settings`](models.md#zukunft.models.AutoRegressive.settings) | Encode the requested autoregressive lags for the kernel. |
| [`AutoTBATS`](models.md#zukunft.models.AutoTBATS) | Search the Box-Cox, trend and damping options of TBATS. |
| [`AutoTheta`](models.md#zukunft.models.AutoTheta) | Select the theta variant with the smallest one-step error. |
| [`Autoformer`](models.md#zukunft.models.Autoformer) | Seasonal decomposition with lag autocorrelation mixing. |
| [`Autoformer.build_network`](models.md#zukunft.models.Autoformer.build_network) | Build an encoder that combines residuals at high-autocorrelation lags. |
| [`Bag`](models.md#zukunft.models.Bag) | Refit a stochastic model with several independent seeds. |
| [`Bag.fit_members`](models.md#zukunft.models.Bag.fit_members) | Train independently seeded replicas on the same panel. |
| [`Bag.inputs`](models.md#zukunft.models.Bag.inputs) | Resolve the columns used by each replica. |
| [`Bag.reduce_values`](models.md#zukunft.models.Bag.reduce_values) | Average the replica predictions. |
| [`BiTCN`](models.md#zukunft.models.BiTCN) | Forward and backward temporal convolution stacks. |
| [`BiTCN.build_network`](models.md#zukunft.models.BiTCN.build_network) | Build two causal convolution stacks for opposite time directions. |
| [`Chronos`](models.md#zukunft.models.Chronos) | Load a Chronos, Chronos-Bolt, Chronos-2 or Chronos-3 checkpoint. |
| [`Chronos.capabilities`](models.md#zukunft.models.Chronos.capabilities) | Resolve covariate support from the checkpoint pipeline or hub ID. |
| [`Chronos.load_model`](models.md#zukunft.models.Chronos.load_model) | Initialize Chronos for the configured checkpoint. |
| [`Chronos.predict_batch`](models.md#zukunft.models.Chronos.predict_batch) | Convert the panel batch to Chronos inputs and return aligned forecasts. |
| [`Constant`](models.md#zukunft.models.Constant) | Return one fixed value, including null, for every step. |
| [`Constant.sample_paths`](models.md#zukunft.models.Constant.sample_paths) | Repeat the constant forecast for each requested sample. |
| [`Croston`](models.md#zukunft.models.Croston) | Smooth nonzero demand sizes and inter-arrival times separately. |
| [`Croston.can_defer_fitted`](models.md#zukunft.models.Croston.can_defer_fitted) | Allow the optimized variant to compute fitted demand on request. |
| [`DeepAR`](models.md#zukunft.models.DeepAR) | Autoregressive recurrent decoder with a probabilistic head. |
| [`DeepAR.build_network`](models.md#zukunft.models.DeepAR.build_network) | Build the LSTM that predicts one conditional distribution at a time. |
| [`DeepNPTS`](models.md#zukunft.models.DeepNPTS) | Nonparametric neural distribution on past observations. |
| [`DeepNPTS.build_network`](models.md#zukunft.models.DeepNPTS.build_network) | Build a network that learns a weighted average of past values for each step. |
| [`DilatedRNN`](models.md#zukunft.models.DilatedRNN) | Stacked recurrent layers with exponentially spaced transitions. |
| [`DilatedRNN.build_network`](models.md#zukunft.models.DilatedRNN.build_network) | Build a GRU stack with increasing gaps between observations. |
| [`Direct`](models.md#zukunft.models.Direct) | Fit one independent regressor per horizon step or block. |
| [`Direct.check_quantile`](models.md#zukunft.models.Direct.check_quantile) | Check that the estimator can optimize the requested quantile. |
| [`Direct.clamp`](models.md#zukunft.models.Direct.clamp) | Return the last step of the block that contains the requested step. |
| [`Direct.plan`](models.md#zukunft.models.Direct.plan) | Group horizon steps by the last step in each estimator's block. |
| [`Direct.predict_steps`](models.md#zukunft.models.Direct.predict_steps) | Predict each block, reusing cached features for the original horizon. |
| [`Direct.training_frames`](models.md#zukunft.models.Direct.training_frames) | Build each block's training rows and cache reusable future features. |
| [`Ensemble`](models.md#zukunft.models.Ensemble) | Combine named members on their original target scale. |
| [`Ensemble.aggregate`](models.md#zukunft.models.Ensemble.aggregate) | Combine member forecasts using the selected rule or learned weights. |
| [`Ensemble.fit_members`](models.md#zukunft.models.Ensemble.fit_members) | Estimate the member weights from backtest scores. |
| [`Ensemble.learned`](models.md#zukunft.models.Ensemble.learned) | Whether this aggregation rule requires validation scores. |
| [`Ensemble.replace`](models.md#zukunft.models.Ensemble.replace) | Return a variant of the combination. |
| [`FEDformer`](models.md#zukunft.models.FEDformer) | Fourier mode mixing with trend decomposition. |
| [`FEDformer.build_network`](models.md#zukunft.models.FEDformer.build_network) | Build a Fourier filter for the requested number of frequency modes. |
| [`GARCH`](models.md#zukunft.models.GARCH) | Model conditional variance with lagged squared innovations and variances. |
| [`GRU`](models.md#zukunft.models.GRU) | Gated recurrent encoder. |
| [`GRU.build_network`](models.md#zukunft.models.GRU.build_network) | Build a GRU encoder and project its final state over the horizon. |
| [`HINT`](models.md#zukunft.models.HINT) | Mixture forecasting with optional linear hierarchical reconciliation. |
| [`HINT.build_network`](models.md#zukunft.models.HINT.build_network) | Build the nested network, defaulting to a multilayer perceptron. |
| [`HistoricAverage`](models.md#zukunft.models.HistoricAverage) | Forecast the sample mean of each training series. |
| [`Holt`](models.md#zukunft.models.Holt) | Estimate a local level and linear trend with optional damping. |
| [`HoltWinters`](models.md#zukunft.models.HoltWinters) | Estimate a local level, linear trend and seasonal component. |
| [`Hurdle`](models.md#zukunft.models.Hurdle) | Multiply the probability of nonzero demand by conditional positive demand. |
| [`Hurdle.fit_members`](models.md#zukunft.models.Hurdle.fit_members) | Train separate estimators for occurrence and positive magnitude. |
| [`Hurdle.inputs`](models.md#zukunft.models.Hurdle.inputs) | Resolve the shared inputs of the probability and size models. |
| [`Hurdle.reduce_values`](models.md#zukunft.models.Hurdle.reduce_values) | Multiply the occurrence probability by the conditional magnitude. |
| [`IMAPA`](models.md#zukunft.models.IMAPA) | Average intermittent demand forecasts over multiple aggregation levels. |
| [`Informer`](models.md#zukunft.models.Informer) | Sparse query attention with temporal distillation. |
| [`Informer.build_network`](models.md#zukunft.models.Informer.build_network) | Build a transformer that selects time steps by their attention scores. |
| [`KAN`](models.md#zukunft.models.KAN) | Learned univariate spline maps on network edges. |
| [`KAN.build_network`](models.md#zukunft.models.KAN.build_network) | Build a spline projection with a nonlinear baseline. |
| [`LSTM`](models.md#zukunft.models.LSTM) | Long short-term memory encoder. |
| [`LSTM.build_network`](models.md#zukunft.models.LSTM.build_network) | Build an LSTM encoder with a direct readout for all forecast steps. |
| [`MFLES`](models.md#zukunft.models.MFLES) | Boost trend, seasonality and residual smoothers in multiple rounds. |
| [`MLP`](models.md#zukunft.models.MLP) | Feed-forward model over flattened windows. |
| [`MLP.build_network`](models.md#zukunft.models.MLP.build_network) | Build a dense network over the target history and available covariates. |
| [`MLPMultivariate`](models.md#zukunft.models.MLPMultivariate) | Dense forecasts of all series in one output layer. |
| [`MLPMultivariate.build_network`](models.md#zukunft.models.MLPMultivariate.build_network) | Build one dense network over the joint history of all series. |
| [`MSTL`](models.md#zukunft.models.MSTL) | Decompose multiple seasonal cycles by LOESS and forecast the adjusted series. |
| [`MultiOutput`](models.md#zukunft.models.MultiOutput) | Fit a single regressor with a matrix of targets. |
| [`MultiOutput.importance_steps`](models.md#zukunft.models.MultiOutput.importance_steps) | Report feature importance for every output of the fitted regressor. |
| [`MultiOutput.labels`](models.md#zukunft.models.MultiOutput.labels) | Extract a target matrix with one column per horizon step. |
| [`MultiOutput.predict_steps`](models.md#zukunft.models.MultiOutput.predict_steps) | Predict each group's full horizon once and return the requested steps. |
| [`MultiOutput.targets`](models.md#zukunft.models.MultiOutput.targets) | Name one training target for each step of the forecast horizon. |
| [`NBEATS`](models.md#zukunft.models.NBEATS) | Residual stacks with learned backcast and forecast bases. |
| [`NBEATS.build_network`](models.md#zukunft.models.NBEATS.build_network) | Build residual blocks that cycle through identity, trend and seasonal bases. |
| [`NBEATSx`](models.md#zukunft.models.NBEATSx) | Residual basis expansion with exogenous inputs. |
| [`NBEATSx.build_network`](models.md#zukunft.models.NBEATSx.build_network) | Build a residual basis expansion for histories with projected covariates. |
| [`NHITS`](models.md#zukunft.models.NHITS) | Hierarchical interpolation with multiresolution residual stacks. |
| [`NHITS.build_network`](models.md#zukunft.models.NHITS.build_network) | Build interpolation blocks at the configured pooling resolutions. |
| [`NLinear`](models.md#zukunft.models.NLinear) | Linear mapping of last-value centered windows. |
| [`NLinear.build_network`](models.md#zukunft.models.NLinear.build_network) | Build a linear forecast of deviations from the last observation. |
| [`Naive`](models.md#zukunft.models.Naive) | Repeat the most recent target observation. |
| [`PatchTST`](models.md#zukunft.models.PatchTST) | Channel-independent attention on temporal patches. |
| [`PatchTST.build_network`](models.md#zukunft.models.PatchTST.build_network) | Build a transformer over overlapping patches of each series. |
| [`RMoK`](models.md#zukunft.models.RMoK) | Routing between nonlinear basis experts for each series. |
| [`RMoK.build_network`](models.md#zukunft.models.RMoK.build_network) | Build a mixture of spline, Gaussian and sinusoidal projections. |
| [`RNN`](models.md#zukunft.models.RNN) | Elman recurrent encoder. |
| [`RNN.build_network`](models.md#zukunft.models.RNN.build_network) | Build a recurrent encoder with a linear readout of its final state. |
| [`RandomWalkWithDrift`](models.md#zukunft.models.RandomWalkWithDrift) | Extrapolate the last observation with the mean historical increment. |
| [`Recursive`](models.md#zukunft.models.Recursive) | Feed each prediction back into the feature plan for the next step. |
| [`Recursive.checked_history`](models.md#zukunft.models.Recursive.checked_history) | Verify that truncating history preserves the final feature row per series. |
| [`Recursive.predict_numeric`](models.md#zukunft.models.Recursive.predict_numeric) | Forecast from numeric inputs by updating the target lags at each step. |
| [`Recursive.predict_steps`](models.md#zukunft.models.Recursive.predict_steps) | Feed each prediction and any supplied error into the next step's features. |
| [`Recursive.sample_paths`](models.md#zukunft.models.Recursive.sample_paths) | Simulate forecast paths by feeding sampled innovations back into the model. |
| [`Recursive.training_frames`](models.md#zukunft.models.Recursive.training_frames) | Build one-step training rows and validate any lookback limit. |
| [`Recursive.validate_roles`](models.md#zukunft.models.Recursive.validate_roles) | Check group keys and require a hold policy for lagged observations. |
| [`Residual`](models.md#zukunft.models.Residual) | Model the one-step errors left by the base model. |
| [`Residual.fit_members`](models.md#zukunft.models.Residual.fit_members) | Fit the base model and then train the correction on its residuals. |
| [`Residual.inputs`](models.md#zukunft.models.Residual.inputs) | Resolve inputs of both the base model and its correction. |
| [`Residual.panels`](models.md#zukunft.models.Residual.panels) | Supply the original panel and its residuals to the respective models. |
| [`Residual.reduce_values`](models.md#zukunft.models.Residual.reduce_values) | Add the predicted correction to the base forecast. |
| [`Residual.residual_panel`](models.md#zukunft.models.Residual.residual_panel) | Replace the target with the base model’s one-step residuals. |
| [`SOFTS`](models.md#zukunft.models.SOFTS) | Stochastic pooling and redistribution of a shared core. |
| [`SOFTS.build_network`](models.md#zukunft.models.SOFTS.build_network) | Build a network that pools information across series into a shared core. |
| [`SOFTSSharp`](models.md#zukunft.models.SOFTSSharp) | Core fusion with a sharpened stochastic pooling distribution. |
| [`SOFTSSharp.build_network`](models.md#zukunft.models.SOFTSSharp.build_network) | Build a shared core that doubles the logits before pooling across series. |
| [`SeasonalExponentialSmoothing`](models.md#zukunft.models.SeasonalExponentialSmoothing) | Fit a separate exponential smoother for each seasonal position. |
| [`SeasonalNaive`](models.md#zukunft.models.SeasonalNaive) | Repeat the most recent season. |
| [`SeasonalWindowAverage`](models.md#zukunft.models.SeasonalWindowAverage) | Average the last window complete seasons by seasonal position. |
| [`SimpleExponentialSmoothing`](models.md#zukunft.models.SimpleExponentialSmoothing) | Exponential smoothing with fixed or least-squares estimated alpha. |
| [`Stack`](models.md#zukunft.models.Stack) | Fit a meta-regressor on out-of-fold predictions. |
| [`Stack.aggregate`](models.md#zukunft.models.Stack.aggregate) | Apply the fitted estimator to each forecast column. |
| [`Stack.fit_members`](models.md#zukunft.models.Stack.fit_members) | Train the stacking estimator on held-out predictions. |
| [`Stack.matrix`](models.md#zukunft.models.Stack.matrix) | Align member forecasts as columns of the stacking estimator’s input. |
| [`Stack.replace`](models.md#zukunft.models.Stack.replace) | Return a variant of the stack. |
| [`StemGNN`](models.md#zukunft.models.StemGNN) | Graph spectral and temporal Fourier filtering. |
| [`StemGNN.build_network`](models.md#zukunft.models.StemGNN.build_network) | Build a spectral filter over a learned graph of the series. |
| [`TBATS`](models.md#zukunft.models.TBATS) | Fit trigonometric seasonality with an exponential smoothing state space. |
| [`TCN`](models.md#zukunft.models.TCN) | Dilated causal convolutions with residual connections. |
| [`TCN.build_network`](models.md#zukunft.models.TCN.build_network) | Build a stack of causal convolutions with increasing dilation. |
| [`TFT`](models.md#zukunft.models.TFT) | Gated temporal fusion with recurrent and attention layers. |
| [`TFT.build_network`](models.md#zukunft.models.TFT.build_network) | Build a fusion transformer for static, known and observed inputs. |
| [`TSB`](models.md#zukunft.models.TSB) | Smooth demand size and the probability of occurrence. |
| [`TSB.settings`](models.md#zukunft.models.TSB.settings) | Map the demand and occurrence smoothing parameters to the kernel inputs. |
| [`TSMixer`](models.md#zukunft.models.TSMixer) | Alternating temporal and cross-series mixing. |
| [`TSMixer.build_network`](models.md#zukunft.models.TSMixer.build_network) | Build alternating dense layers over time and series. |
| [`TSMixerx`](models.md#zukunft.models.TSMixerx) | Time and series mixing with exogenous inputs. |
| [`TSMixerx.build_network`](models.md#zukunft.models.TSMixerx.build_network) | Build a time and series mixer for histories with projected covariates. |
| [`Theta`](models.md#zukunft.models.Theta) | Combine the trend and smoothed theta lines. |
| [`TiDE`](models.md#zukunft.models.TiDE) | Residual dense encoder with a temporal decoder. |
| [`TiDE.build_network`](models.md#zukunft.models.TiDE.build_network) | Build a residual encoder with a temporal decoder shared across steps. |
| [`TimeGPT`](models.md#zukunft.models.TimeGPT) | Send declared model inputs to the Nixtla service when predicting. |
| [`TimeGPT.load_model`](models.md#zukunft.models.TimeGPT.load_model) | Initialize TimeGPT for the configured checkpoint. |
| [`TimeGPT.predict_batch`](models.md#zukunft.models.TimeGPT.predict_batch) | Convert the panel batch to TimeGPT inputs and return aligned forecasts. |
| [`TimeLLM`](models.md#zukunft.models.TimeLLM) | Reprogram temporal patches into a frozen language model. |
| [`TimeLLM.build_network`](models.md#zukunft.models.TimeLLM.build_network) | Load the frozen checkpoint and build trainable alignment and forecast layers. |
| [`TimeMixer`](models.md#zukunft.models.TimeMixer) | Mix trend and seasonal signals at multiple temporal resolutions. |
| [`TimeMixer.build_network`](models.md#zukunft.models.TimeMixer.build_network) | Build trend and residual projections at several time scales. |
| [`TimeXer`](models.md#zukunft.models.TimeXer) | Attention between temporal patches and exogenous series tokens. |
| [`TimeXer.build_network`](models.md#zukunft.models.TimeXer.build_network) | Build cross-attention between local time patches and series tokens. |
| [`TimesFM`](models.md#zukunft.models.TimesFM) | Load a TimesFM 2.5 PyTorch checkpoint. |
| [`TimesFM.capabilities`](models.md#zukunft.models.TimesFM.capabilities) | Enable XReg when both optional regression dependencies are available. |
| [`TimesFM.load_model`](models.md#zukunft.models.TimesFM.load_model) | Initialize TimesFM for the configured checkpoint. |
| [`TimesFM.predict_batch`](models.md#zukunft.models.TimesFM.predict_batch) | Convert the panel batch to TimesFM inputs and return aligned forecasts. |
| [`TimesNet`](models.md#zukunft.models.TimesNet) | Two-dimensional convolutions over dominant temporal periods. |
| [`TimesNet.build_network`](models.md#zukunft.models.TimesNet.build_network) | Build a convolutional network that folds the history into period grids. |
| [`VanillaTransformer`](models.md#zukunft.models.VanillaTransformer) | Self-attention over time with positional embeddings. |
| [`VanillaTransformer.build_network`](models.md#zukunft.models.VanillaTransformer.build_network) | Build a transformer that averages encoded time steps. |
| [`WindowAverage`](models.md#zukunft.models.WindowAverage) | Average the last window observations. |
| [`WindowAverage.durations`](models.md#zukunft.models.WindowAverage.durations) | Resolve the averaging window and season to panel steps. |
| [`XLinear`](models.md#zukunft.models.XLinear) | Cross-series linear regression on smooth and residual components. |
| [`XLinear.build_network`](models.md#zukunft.models.XLinear.build_network) | Build joint linear projections of the trend and residual across series. |
| [`iTransformer`](models.md#zukunft.models.iTransformer) | Cross-channel attention with one token for each series. |
| [`iTransformer.build_network`](models.md#zukunft.models.iTransformer.build_network) | Build a transformer with one token per series. |
| [`kernel`](models.md#zukunft.models.kernel) | Register grouped fit and list-valued prediction expressions. |
| [`xLSTM`](models.md#zukunft.models.xLSTM) | Stabilized exponential-gate recurrent memory. |
| [`xLSTM.build_network`](models.md#zukunft.models.xLSTM.build_network) | Build an LSTM with exponential gates and a running normalizer. |

### Shared model methods

The links below show each shared method on one model in the family. Each class also lists its inherited methods.

| Model family | Shared methods |
| --- | --- |
| Combined | [`panels`](models.md#zukunft.models.Bag.panels), [`predict_members`](models.md#zukunft.models.Bag.predict_members), [`replace`](models.md#zukunft.models.Bag.replace), [`calibration`](models.md#zukunft.models.Ensemble.calibration), [`learned`](models.md#zukunft.models.Stack.learned) |
| Neural | [`capabilities`](models.md#zukunft.models.Autoformer.capabilities), [`fit`](models.md#zukunft.models.Autoformer.fit), [`inputs`](models.md#zukunft.models.Autoformer.inputs), [`replace`](models.md#zukunft.models.Autoformer.replace) |
| Pretrained | [`fit`](models.md#zukunft.models.Chronos.fit), [`inference_mode`](models.md#zukunft.models.Chronos.inference_mode), [`inputs`](models.md#zukunft.models.Chronos.inputs), [`load_checkpoint`](models.md#zukunft.models.Chronos.load_checkpoint), [`replace`](models.md#zukunft.models.Chronos.replace), [`revision_options`](models.md#zukunft.models.Chronos.revision_options), [`capabilities`](models.md#zukunft.models.TimeGPT.capabilities) |
| Statistical | [`batchable`](models.md#zukunft.models.ADIDA.batchable), [`bind`](models.md#zukunft.models.ADIDA.bind), [`can_defer_fitted`](models.md#zukunft.models.ADIDA.can_defer_fitted), [`durations`](models.md#zukunft.models.ADIDA.durations), [`fit_batches`](models.md#zukunft.models.ADIDA.fit_batches), [`fit_frame`](models.md#zukunft.models.ADIDA.fit_frame), [`fit_state`](models.md#zukunft.models.ADIDA.fit_state), [`inputs`](models.md#zukunft.models.ADIDA.inputs), [`insample_frame`](models.md#zukunft.models.ADIDA.insample_frame), [`predict_frame`](models.md#zukunft.models.ADIDA.predict_frame), [`predict_grid`](models.md#zukunft.models.ADIDA.predict_grid), [`propagate`](models.md#zukunft.models.ADIDA.propagate), [`replace`](models.md#zukunft.models.ADIDA.replace), [`sample_paths`](models.md#zukunft.models.ADIDA.sample_paths), [`settings`](models.md#zukunft.models.ADIDA.settings), [`update_frame`](models.md#zukunft.models.ADIDA.update_frame) |
| Tabular | [`capabilities`](models.md#zukunft.models.Direct.capabilities), [`feature_inputs`](models.md#zukunft.models.Direct.feature_inputs), [`fit`](models.md#zukunft.models.Direct.fit), [`importance_steps`](models.md#zukunft.models.Direct.importance_steps), [`inputs`](models.md#zukunft.models.Direct.inputs), [`labels`](models.md#zukunft.models.Direct.labels), [`replace`](models.md#zukunft.models.Direct.replace), [`sample_paths`](models.md#zukunft.models.Direct.sample_paths), [`targets`](models.md#zukunft.models.Direct.targets), [`training_frame`](models.md#zukunft.models.Direct.training_frame), [`training_rows`](models.md#zukunft.models.Direct.training_rows), [`validate_roles`](models.md#zukunft.models.Direct.validate_roles), [`with_seed`](models.md#zukunft.models.Direct.with_seed), [`check_quantile`](models.md#zukunft.models.MultiOutput.check_quantile), [`clamp`](models.md#zukunft.models.MultiOutput.clamp), [`plan`](models.md#zukunft.models.MultiOutput.plan), [`training_frames`](models.md#zukunft.models.MultiOutput.training_frames) |

## zk.outliers

| Name | Purpose |
| --- | --- |
| [`detect`](outliers.md#zukunft.outliers.detect) | Compute historical bounds, scores and outlier flags. |
| [`hampel`](outliers.md#zukunft.outliers.hampel) | Compare each observation with its local median. |
| [`model`](outliers.md#zukunft.outliers.model) | Flag observations outside a forecaster's one-step prediction interval. |
| [`stl`](outliers.md#zukunft.outliers.stl) | Detect deviations from a seasonally adjusted trend. |
| [`zscore`](outliers.md#zukunft.outliers.zscore) | Compare observations with a centered rolling mean. |

## zk.plots

| Name | Purpose |
| --- | --- |
| [`accuracy`](plots.md#zukunft.plots.accuracy) | Compare model scores by horizon. |
| [`acf`](plots.md#zukunft.plots.acf) | Display within-series autocorrelation by lag. |
| [`backtest`](plots.md#zukunft.plots.backtest) | Overlay fold forecasts and raw observations. |
| [`calibration`](plots.md#zukunft.plots.calibration) | Compare empirical quantile frequencies with the identity line. |
| [`decomposition`](plots.md#zukunft.plots.decomposition) | Compare fitted components or a centered moving average decomposition. |
| [`demand_classes`](plots.md#zukunft.plots.demand_classes) | Classify demand by average interval and squared coefficient of variation. |
| [`forecast`](plots.md#zukunft.plots.forecast) | Plot point forecasts and the widest available quantile band. |
| [`gaps`](plots.md#zukunft.plots.gaps) | Count missing grid positions for each series. |
| [`hierarchy`](plots.md#zukunft.plots.hierarchy) | Compare totals by level of a hierarchy. |
| [`importance`](plots.md#zukunft.plots.importance) | Rank feature importances across forecast steps. |
| [`leaderboard`](plots.md#zukunft.plots.leaderboard) | Rank models using the supplied metric's direction. |
| [`outliers`](plots.md#zukunft.plots.outliers) | Mark observations flagged by a detector. |
| [`paths`](plots.md#zukunft.plots.paths) | Plot individual simulated trajectories. |
| [`residuals`](plots.md#zukunft.plots.residuals) | Show signed one-step errors over time. |
| [`scenarios`](plots.md#zukunft.plots.scenarios) | Compare named future scenarios on the same axis. |
| [`seasonal`](plots.md#zukunft.plots.seasonal) | Overlay consecutive seasons starting at step one. |
| [`series`](plots.md#zukunft.plots.series) | Plot raw observations in timestamp order. |
| [`sweep`](plots.md#zukunft.plots.sweep) | Sum forecasts over the horizon for each swept multiplier. |

## zk.preprocessing

| Name | Purpose |
| --- | --- |
| [`censor`](preprocessing.md#zukunft.preprocessing.censor) | Exclude matched rows as labels while retaining the records. |
| [`fill_gaps`](preprocessing.md#zukunft.preprocessing.fill_gaps) | Insert missing history rows on the panel's regular grid. |
| [`impute`](preprocessing.md#zukunft.preprocessing.impute) | Fill null values within each training series. |
| [`mask`](preprocessing.md#zukunft.preprocessing.mask) | Exclude an inclusive time span from training labels and scoring. |
| [`outliers`](preprocessing.md#zukunft.preprocessing.outliers) | Clip, replace or null unusual target values. |
| [`with_columns`](preprocessing.md#zukunft.preprocessing.with_columns) | Evaluate Polars expressions on time-ordered training rows. |

## zk.scenarios

| Name | Purpose |
| --- | --- |
| [`check`](scenarios.md#zukunft.scenarios.check) | Report the fraction of edited future values outside training support. |
| [`compare`](scenarios.md#zukunft.scenarios.compare) | Add the difference from, and ratio to, a baseline scenario. |
| [`counterfactual`](scenarios.md#zukunft.scenarios.counterfactual) | Fit at a historical cutoff and attach actuals to an edited forecast. |
| [`predict`](scenarios.md#zukunft.scenarios.predict) | Forecast each named edit using the same fitted parameters. |
| [`sample`](scenarios.md#zukunft.scenarios.sample) | Use shared random draws across scenarios. |
| [`sweep`](scenarios.md#zukunft.scenarios.sweep) | Build a set of multiplicative edits without running any models. |

## zk.spaces

| Name | Purpose |
| --- | --- |
| [`autoformer`](spaces.md#zukunft.spaces.autoformer) | Search context, width, dropout and learning rate for Autoformer. |
| [`bitcn`](spaces.md#zukunft.spaces.bitcn) | Search context, width, dropout and learning rate for BiTCN. |
| [`catboost`](spaces.md#zukunft.spaces.catboost) | Search symmetric tree depth, rounds and rate. |
| [`deepar`](spaces.md#zukunft.spaces.deepar) | Search context, width, dropout and learning rate for DeepAR. |
| [`deepnpts`](spaces.md#zukunft.spaces.deepnpts) | Search context, width, dropout and learning rate for DeepNPTS. |
| [`dilatedrnn`](spaces.md#zukunft.spaces.dilatedrnn) | Search context, width, dropout and learning rate for DilatedRNN. |
| [`elastic_net`](spaces.md#zukunft.spaces.elastic_net) | Search the strength and mixture of linear penalties. |
| [`fedformer`](spaces.md#zukunft.spaces.fedformer) | Search context, width, dropout and learning rate for FEDformer. |
| [`gru`](spaces.md#zukunft.spaces.gru) | Search context, width, dropout and learning rate for GRU. |
| [`hint`](spaces.md#zukunft.spaces.hint) | Search context, width, dropout and learning rate for HINT. |
| [`informer`](spaces.md#zukunft.spaces.informer) | Search context, width, dropout and learning rate for Informer. |
| [`itransformer`](spaces.md#zukunft.spaces.itransformer) | Search context, width, dropout and learning rate for iTransformer. |
| [`kan`](spaces.md#zukunft.spaces.kan) | Search context, width, dropout and learning rate for KAN. |
| [`lasso`](spaces.md#zukunft.spaces.lasso) | Search the absolute-coefficient penalty. |
| [`lightgbm`](spaces.md#zukunft.spaces.lightgbm) | Search gradient boosting with leaf-wise growth. |
| [`linear_regression`](spaces.md#zukunft.spaces.linear_regression) | Search whether to include a regression intercept. |
| [`lstm`](spaces.md#zukunft.spaces.lstm) | Search context, width, dropout and learning rate for LSTM. |
| [`mlp`](spaces.md#zukunft.spaces.mlp) | Search context, width, dropout and learning rate for MLP. |
| [`mlpmultivariate`](spaces.md#zukunft.spaces.mlpmultivariate) | Search context, width, dropout and learning rate for MLPMultivariate. |
| [`nbeats`](spaces.md#zukunft.spaces.nbeats) | Search context, width, dropout and learning rate for NBEATS. |
| [`nbeatsx`](spaces.md#zukunft.spaces.nbeatsx) | Search context, width, dropout and learning rate for NBEATSx. |
| [`nhits`](spaces.md#zukunft.spaces.nhits) | Search context, width, dropout and learning rate for NHITS. |
| [`nlinear`](spaces.md#zukunft.spaces.nlinear) | Search context, width, dropout and learning rate for NLinear. |
| [`patchtst`](spaces.md#zukunft.spaces.patchtst) | Search context, width, dropout and learning rate for PatchTST. |
| [`random_forest`](spaces.md#zukunft.spaces.random_forest) | Search forest size, leaf support and feature subsampling. |
| [`ridge`](spaces.md#zukunft.spaces.ridge) | Search the squared-coefficient penalty. |
| [`rmok`](spaces.md#zukunft.spaces.rmok) | Search context, width, dropout and learning rate for RMoK. |
| [`rnn`](spaces.md#zukunft.spaces.rnn) | Search context, width, dropout and learning rate for RNN. |
| [`softs`](spaces.md#zukunft.spaces.softs) | Search context, width, dropout and learning rate for SOFTS. |
| [`softssharp`](spaces.md#zukunft.spaces.softssharp) | Search context, width, dropout and learning rate for SOFTSSharp. |
| [`stemgnn`](spaces.md#zukunft.spaces.stemgnn) | Search context, width, dropout and learning rate for StemGNN. |
| [`tcn`](spaces.md#zukunft.spaces.tcn) | Search context, width, dropout and learning rate for TCN. |
| [`tft`](spaces.md#zukunft.spaces.tft) | Search context, width, dropout and learning rate for TFT. |
| [`tide`](spaces.md#zukunft.spaces.tide) | Search context, width, dropout and learning rate for TiDE. |
| [`timemixer`](spaces.md#zukunft.spaces.timemixer) | Search context, width, dropout and learning rate for TimeMixer. |
| [`timesnet`](spaces.md#zukunft.spaces.timesnet) | Search context, width, dropout and learning rate for TimesNet. |
| [`timexer`](spaces.md#zukunft.spaces.timexer) | Search context, width, dropout and learning rate for TimeXer. |
| [`tsmixer`](spaces.md#zukunft.spaces.tsmixer) | Search context, width, dropout and learning rate for TSMixer. |
| [`tsmixerx`](spaces.md#zukunft.spaces.tsmixerx) | Search context, width, dropout and learning rate for TSMixerx. |
| [`vanillatransformer`](spaces.md#zukunft.spaces.vanillatransformer) | Search context, width, dropout and learning rate for VanillaTransformer. |
| [`xgboost`](spaces.md#zukunft.spaces.xgboost) | Search tree depth and boosting rate. |
| [`xlinear`](spaces.md#zukunft.spaces.xlinear) | Search context, width, dropout and learning rate for XLinear. |
| [`xlstm`](spaces.md#zukunft.spaces.xlstm) | Search context, width, dropout and learning rate for xLSTM. |

## zk.splits

| Name | Purpose |
| --- | --- |
| [`Split`](splits.md#zukunft.splits.Split) | Schedule forecasts from the oldest to the most recent validation period. |
| [`Split.cutoffs`](splits.md#zukunft.splits.Split.cutoffs) | Collect fold numbers and timestamps without training models. |
| [`Split.replace`](splits.md#zukunft.splits.Split.replace) | Return a copy with the named settings changed. |
| [`expanding`](splits.md#zukunft.splits.expanding) | Use all history up to each cutoff. |
| [`holdout`](splits.md#zukunft.splits.holdout) | Reserve the last h steps for scoring. |
| [`sliding`](splits.md#zukunft.splits.sliding) | Restrict each training fold to the last history steps. |

## zk.testing

| Name | Purpose |
| --- | --- |
| [`check_leakage`](testing.md#zukunft.testing.check_leakage) | Detect features that change when unreadable future observations are masked. |
| [`check_model`](testing.md#zukunft.testing.check_model) | Train a model on a small panel and check its prediction contract. |
| [`check_transform`](testing.md#zukunft.testing.check_transform) | Check that the stage round-trips the target and has an increasing inverse. |

## zk.transforms

| Name | Purpose |
| --- | --- |
| [`Transform`](transforms.md#zukunft.transforms.Transform) | Frame protocol for custom path-dependent transforms. |
| [`Transform.apply`](transforms.md#zukunft.transforms.Transform.apply) | Map observations to the model scale with fitted parameters. |
| [`Transform.fit`](transforms.md#zukunft.transforms.Transform.fit) | Estimate the transformation parameters on the masked panel. |
| [`Transform.invert`](transforms.md#zukunft.transforms.Transform.invert) | Return predicted values to their original scale. |
| [`auto_diff`](transforms.md#zukunft.transforms.auto_diff) | Determine differencing order per series using a stationarity test. |
| [`boxcox`](transforms.md#zukunft.transforms.boxcox) | Apply the Box-Cox power transform to positive data. |
| [`custom`](transforms.md#zukunft.transforms.custom) | Describe a monotone transform with Polars expressions. |
| [`deseasonalize`](transforms.md#zukunft.transforms.deseasonalize) | Remove and restore a seasonal profile per series. |
| [`detrend`](transforms.md#zukunft.transforms.detrend) | Remove a least-squares linear trend from each series. |
| [`diff`](transforms.md#zukunft.transforms.diff) | Subtract the value k steps earlier and invert by accumulating forecasts. |
| [`log1p`](transforms.md#zukunft.transforms.log1p) | Transform values with the natural logarithm of one plus the value. |
| [`scale`](transforms.md#zukunft.transforms.scale) | Normalize numeric columns over the training history. |

## zk.ts

| Name | Purpose |
| --- | --- |
| [`abs_energy`](ts.md#zukunft.ts.abs_energy) | Sum the squares of the observations. |
| [`absolute_maximum`](ts.md#zukunft.ts.absolute_maximum) | Find the largest absolute value in the series. |
| [`absolute_sum_of_changes`](ts.md#zukunft.ts.absolute_sum_of_changes) | Sum the absolute differences between successive observations. |
| [`agg_autocorrelation`](ts.md#zukunft.ts.agg_autocorrelation) | Summarize autocorrelations across positive lags. |
| [`agg_linear_trend`](ts.md#zukunft.ts.agg_linear_trend) | Fit a straight line to summaries of consecutive chunks. |
| [`approximate_entropy`](ts.md#zukunft.ts.approximate_entropy) | Estimate how often similar patterns stay similar for one more observation. |
| [`ar_coefficient`](ts.md#zukunft.ts.ar_coefficient) | Extract one coefficient from a least-squares autoregression. |
| [`augmented_dickey_fuller`](ts.md#zukunft.ts.augmented_dickey_fuller) | Run an augmented Dickey–Fuller unit-root test with an intercept. |
| [`autocorrelation`](ts.md#zukunft.ts.autocorrelation) | Measure correlation between observations separated by a fixed lag. |
| [`benford_correlation`](ts.md#zukunft.ts.benford_correlation) | Correlate leading-digit counts with Benford probabilities. |
| [`binned_entropy`](ts.md#zukunft.ts.binned_entropy) | Calculate the Shannon entropy of a histogram of the observations. |
| [`c3`](ts.md#zukunft.ts.c3) | Average products of three observations spaced one lag apart. |
| [`change_quantiles`](ts.md#zukunft.ts.change_quantiles) | Summarize changes whose two endpoints lie inside a quantile interval. |
| [`cid_ce`](ts.md#zukunft.ts.cid_ce) | Measure series complexity with the Euclidean norm of first differences. |
| [`comprehensive`](ts.md#zukunft.ts.comprehensive) | Extend the efficient preset with six entropy calculations. |
| [`count_above`](ts.md#zukunft.ts.count_above) | Return the fraction of observations greater than or equal to a threshold. |
| [`count_above_mean`](ts.md#zukunft.ts.count_above_mean) | Count observations strictly greater than the series mean. |
| [`count_below`](ts.md#zukunft.ts.count_below) | Return the fraction of observations less than or equal to a threshold. |
| [`count_below_mean`](ts.md#zukunft.ts.count_below_mean) | Count observations strictly less than the series mean. |
| [`cwt_coefficients`](ts.md#zukunft.ts.cwt_coefficients) | Extract a Mexican-hat wavelet coefficient at a given scale and position. |
| [`efficient`](ts.md#zukunft.ts.efficient) | Build the preset of 784 time-series summaries and parameter combinations. |
| [`energy_ratio_by_chunks`](ts.md#zukunft.ts.energy_ratio_by_chunks) | Measure the fraction of total squared energy in one consecutive segment. |
| [`fft_aggregated`](ts.md#zukunft.ts.fft_aggregated) | Summarize the frequency indices weighted by Fourier magnitude. |
| [`fft_coefficient`](ts.md#zukunft.ts.fft_coefficient) | Extract a component of one discrete Fourier coefficient. |
| [`first_location_of_maximum`](ts.md#zukunft.ts.first_location_of_maximum) | Locate the first occurrence of the maximum as a fraction of series length. |
| [`first_location_of_minimum`](ts.md#zukunft.ts.first_location_of_minimum) | Locate the first occurrence of the minimum as a fraction of series length. |
| [`fourier_entropy`](ts.md#zukunft.ts.fourier_entropy) | Calculate the histogram entropy of Welch spectral density estimates. |
| [`friedrich_coefficients`](ts.md#zukunft.ts.friedrich_coefficients) | Extract a coefficient of the polynomial relating observed levels to changes. |
| [`has_duplicate`](ts.md#zukunft.ts.has_duplicate) | Test whether any observed value occurs more than once. |
| [`has_duplicate_max`](ts.md#zukunft.ts.has_duplicate_max) | Test whether the maximum occurs more than once. |
| [`has_duplicate_min`](ts.md#zukunft.ts.has_duplicate_min) | Test whether the minimum occurs more than once. |
| [`index_mass_quantile`](ts.md#zukunft.ts.index_mass_quantile) | Find the relative position where cumulative absolute mass reaches a given fraction. |
| [`kurtosis`](ts.md#zukunft.ts.kurtosis) | Estimate bias-corrected excess kurtosis. |
| [`large_standard_deviation`](ts.md#zukunft.ts.large_standard_deviation) | Test whether the population standard deviation exceeds a fraction of the range. |
| [`last_location_of_maximum`](ts.md#zukunft.ts.last_location_of_maximum) | Locate the last occurrence of the maximum as a fraction of series length. |
| [`last_location_of_minimum`](ts.md#zukunft.ts.last_location_of_minimum) | Locate the last occurrence of the minimum as a fraction of series length. |
| [`lempel_ziv_complexity`](ts.md#zukunft.ts.lempel_ziv_complexity) | Count newly encountered symbol sequences per observation. |
| [`length`](ts.md#zukunft.ts.length) | Count the non-null observations. |
| [`linear_trend`](ts.md#zukunft.ts.linear_trend) | Fit a least-squares trend against zero-based observation positions. |
| [`linear_trend_timewise`](ts.md#zukunft.ts.linear_trend_timewise) | Estimate a linear trend in units of one regular time step. |
| [`longest_strike_above_mean`](ts.md#zukunft.ts.longest_strike_above_mean) | Find the longest run of consecutive observations strictly above the mean. |
| [`longest_strike_below_mean`](ts.md#zukunft.ts.longest_strike_below_mean) | Find the longest run of consecutive observations strictly below the mean. |
| [`matrix_profile`](ts.md#zukunft.ts.matrix_profile) | Summarize each window's distance to its nearest eligible neighbor. |
| [`max_langevin_fixed_point`](ts.md#zukunft.ts.max_langevin_fixed_point) | Find the largest real part among the roots of the fitted drift polynomial. |
| [`maximum`](ts.md#zukunft.ts.maximum) | Find the largest observed value. |
| [`mean`](ts.md#zukunft.ts.mean) | Calculate the arithmetic mean of the observations. |
| [`mean_abs_change`](ts.md#zukunft.ts.mean_abs_change) | Average the absolute differences between successive observations. |
| [`mean_change`](ts.md#zukunft.ts.mean_change) | Average the signed differences between successive observations. |
| [`mean_n_absolute_max`](ts.md#zukunft.ts.mean_n_absolute_max) | Average the largest absolute observations, including ties as separate entries. |
| [`mean_second_derivative_central`](ts.md#zukunft.ts.mean_second_derivative_central) | Compute half the mean of consecutive second differences. |
| [`median`](ts.md#zukunft.ts.median) | Find the middle value of the ordered observations. |
| [`minimal`](ts.md#zukunft.ts.minimal) | Build ten reductions for location, scale, size and extremes. |
| [`minimum`](ts.md#zukunft.ts.minimum) | Find the smallest observed value. |
| [`number_crossing_m`](ts.md#zukunft.ts.number_crossing_m) | Count transitions between values above a level and values at or below it. |
| [`number_cwt_peaks`](ts.md#zukunft.ts.number_cwt_peaks) | Count peaks that persist across Mexican-hat wavelet scales. |
| [`number_peaks`](ts.md#zukunft.ts.number_peaks) | Count points strictly higher than their neighbors on both sides. |
| [`partial_autocorrelation`](ts.md#zukunft.ts.partial_autocorrelation) | Estimate the correlation at a lag after accounting for shorter lags. |
| [`percentage_of_reoccurring_datapoints_to_all_datapoints`](ts.md#zukunft.ts.percentage_of_reoccurring_datapoints_to_all_datapoints) | Return the fraction of observations whose value appears more than once. |
| [`percentage_of_reoccurring_values_to_all_values`](ts.md#zukunft.ts.percentage_of_reoccurring_values_to_all_values) | Return the fraction of distinct values that appear more than once. |
| [`permutation_entropy`](ts.md#zukunft.ts.permutation_entropy) | Calculate the Shannon entropy of rank patterns in sliding windows. |
| [`quantile`](ts.md#zukunft.ts.quantile) | Estimate a quantile by linear interpolation between sorted observations. |
| [`query_similarity_count`](ts.md#zukunft.ts.query_similarity_count) | Count sliding windows within a Euclidean distance threshold of a query. |
| [`range_count`](ts.md#zukunft.ts.range_count) | Count observations in a half-open interval. |
| [`ratio_beyond_r_sigma`](ts.md#zukunft.ts.ratio_beyond_r_sigma) | Measure the fraction of values beyond r standard deviations of the mean. |
| [`ratio_value_number_to_time_series_length`](ts.md#zukunft.ts.ratio_value_number_to_time_series_length) | Divide the number of distinct values by the number of observations. |
| [`relevant`](ts.md#zukunft.ts.relevant) | Select historical reductions by significance tests within each tabular training fold. |
| [`root_mean_square`](ts.md#zukunft.ts.root_mean_square) | Take the square root of the mean squared observation. |
| [`sample_entropy`](ts.md#zukunft.ts.sample_entropy) | Estimate how often matching pairs of observations extend to matching triples. |
| [`skewness`](ts.md#zukunft.ts.skewness) | Estimate bias-corrected skewness of the observed values. |
| [`spkt_welch_density`](ts.md#zukunft.ts.spkt_welch_density) | Extract one frequency bin from the one-sided Welch power spectral density. |
| [`standard_deviation`](ts.md#zukunft.ts.standard_deviation) | Compute the population standard deviation. |
| [`sum_of_reoccurring_data_points`](ts.md#zukunft.ts.sum_of_reoccurring_data_points) | Sum every observation whose value occurs more than once. |
| [`sum_of_reoccurring_values`](ts.md#zukunft.ts.sum_of_reoccurring_values) | Sum the distinct values that occur more than once. |
| [`sum_values`](ts.md#zukunft.ts.sum_values) | Sum the observed values with their original signs. |
| [`symmetry_looking`](ts.md#zukunft.ts.symmetry_looking) | Test whether the mean and median differ by less than a fraction of the range. |
| [`time_reversal_asymmetry_statistic`](ts.md#zukunft.ts.time_reversal_asymmetry_statistic) | Measure time asymmetry using three observations spaced one lag apart. |
| [`value_count`](ts.md#zukunft.ts.value_count) | Count observations equal to a specified value. |
| [`variance`](ts.md#zukunft.ts.variance) | Compute the population variance of the observations. |
| [`variance_larger_than_standard_deviation`](ts.md#zukunft.ts.variance_larger_than_standard_deviation) | Test whether the population variance exceeds the population standard deviation. |
| [`variation_coefficient`](ts.md#zukunft.ts.variation_coefficient) | Divide the population standard deviation by the arithmetic mean. |

## zk.uncertainty

| Name | Purpose |
| --- | --- |
| [`bootstrap`](uncertainty.md#zukunft.uncertainty.bootstrap) | Estimate forecast quantiles from n simulated paths. |
| [`conformal`](uncertainty.md#zukunft.uncertainty.conformal) | Calibrate per-step intervals using inner backtest residuals. |
| [`native`](uncertainty.md#zukunft.uncertainty.native) | Ask each fitted model for its own quantiles. |
| [`quantile_regression`](uncertainty.md#zukunft.uncertainty.quantile_regression) | Train a separate direct estimator for each quantile. |
