# How estimators and networks consume a panel

A tabular estimator receives a matrix with named feature columns. A neural
network receives ordered windows and tensors with an explicit horizon axis.
A pretrained adapter selects recent context and calls a checkpoint or a
hosted service. The [model catalogue](../reference/models.md) lists the
column roles supported by each class. The [installation guide](../reference/dependencies.md)
covers the optional packages and their Python requirements.

The implementation paths on this page are relative to `src/zukunft/models/`.

## Tabular strategies

`tabular.py` constructs a training matrix from static and known columns
plus the declared features. Targets and observed measurements can enter
through lags. Keys and timestamps identify rows. To inspect the inputs,
use `forecaster.inputs(panel)` before fitting and
`forecaster.training_frame(panel, name, step=...)` to see transformed
training rows. For a blocked direct model, the model's own
`training_frame(panel, step=..., h=...)` accepts the full horizon so it
can resolve the end of the block.

### Why a lag of one can reach further back

This estimator simply returns the first input column. Its forecasts
therefore reveal the exact values supplied by the feature plan. The
example needs only the core package.

```python
import polars as pl
import zukunft as zk


class CopyFirstColumn:
    def fit(self, X, y):
        return self

    def predict(self, X):
        return X[:, 0]


rows = pl.DataFrame({"id": ["A"] * 6, "t": range(1, 7), "y": range(1, 7)})
panel = zk.Panel(rows, keys="id", time="t", target="y", freq="1i")
direct = zk.models.Direct(CopyFirstColumn(), block=2, features=[zk.lag("y", 1)])
training = direct.training_frame(panel, step=1, h=3).collect()
assert training["y_lag1"].to_list() == [1, 2, 3, 4]
fit = zk.Forecaster({"copy": direct}).fit(panel, h=3)
assert fit.predict()["pred"].to_list() == [5.0, 6.0, 6.0]
```

`Direct` groups steps 1 and 2 into one block and step 3 into another.
The first estimator has to be valid for step 2. That moves the closest
target lag to two steps back for both rows. The last estimator has to
be valid for step 3.

| Target time | Step | Last step in block | Target position read | Prediction |
| --- | --- | --- | --- | --- |
| 7 | 1 | 2 | 7 − 2 = 5 | 5 |
| 8 | 2 | 2 | 8 − 2 = 6 | 6 |
| 9 | 3 | 3 | 9 − 3 = 6 | 6 |

The [feature plan](features.md) uses `max(requested_lag, block_end)`
for the target. For an observed column it also accounts for its publication
delay. A known promotion flag can refer to the target date itself.

### What trains and what feeds the next step

| Strategy | Training labels | Prediction and limits |
| --- | --- | --- |
| `Direct` | One scalar target per eligible row. Fit one estimator per step by default, per block with `block`, or at selected horizons with `steps`. | Each estimator sees its assigned forecast rows. `block="all"` shares one across the horizon. Explicit `steps` must be distinct and inside the horizon. Only those steps are returned. |
| `Recursive` | One-step targets for all eligible rows. | Predict all series for a step, write their predictions into target history, rebuild dependent features, then advance. A request can extend beyond the fitted horizon if the inputs are available. |
| `MultiOutput` | Each label row contains the current target and the next `h − 1` targets. Rows with incomplete labels drop out. | Use the first future feature row per key. The estimator must return `h` outputs per row. Shorter requests take a prefix. Later known values are available only if represented in the feature row. |

Direct and multi-output predictions cannot exceed the fitted horizon.
For recursive prediction, observed lags require `observed="hold"`.
The feature plan then keeps those lags within the available observation
history while predicted targets advance. During a recursive simulation
the sampled error enters the prediction **before** the next step reads it.

`history` limits training rows after computing features. Recursive
`lookback` limits the amount of history retained for prediction. The
fit compares the last feature row computed on full and bounded histories
for every series. A mismatch raises an error. For expanding statistics
a single matching row can be accidental. Compare a full backtest before
using a short lookback in production.

### Estimator state and validation

`Tabular.fit` materializes an ordered grid when several horizon fits
can share it. The model retains the estimator sets, category maps,
feature names, horizon plan and any merged groups. It can reuse selected
future feature rows for an unchanged panel. Updating the panel rebuilds
the relevant inputs. The first call to `insample()` reconstructs the
training matrix for the earliest estimator and caches its predictions.

| Option | Effect on the matrix or fitting loop |
| --- | --- |
| `by`, `min_series` | Partition by key or static columns. Count distinct series, then pool undersized groups into one shared estimator. A new group with no fitted estimator requires a refit. Independent groups can train in parallel. |
| `exclude` | Omit named columns from the estimator input. The feature plan can still use them to construct other inputs. |
| `dropna` | The default removes rows with null inputs. Turning it off leaves input null handling to the estimator. Missing target labels always remove the row. The fit checks floating inputs for nonfinite values. |
| `weight` | Multiply the panel weight, if present, by the model's weight expression. Pass the result through `sample_weight`. The estimator must accept that argument. |
| `dtype` | Numeric estimator matrices default to `float32`. Select `float64` if rounding can merge nearby numeric values. |
| `monotone` | Map feature names to decreasing, unconstrained or increasing effects with `-1`, `0` or `1`. The adapter converts these to the estimator's parameter names and column order. |
| `fit_kwargs` | Forward additional fit options to the cloned estimator. Adapter-managed validation settings can override conflicting arguments. |

`_estimators.py` chooses an adapter from the estimator's class hierarchy.
It clones supported estimators with scikit-learn when available and makes
a deep copy for a generic `fit` and `predict` object. Each fit learns a
sorted dictionary for categorical, enum, boolean and string inputs. The
supported boosting libraries and estimators exposing categorical feature
parameters receive category codes. Other estimators receive indicator
columns. An unseen category maps to a missing code, or `-1` for CatBoost,
and contributes to the `unseen` count in `fit.report()`. Verify that the
estimator accepts the resulting missing values.

For an ungrouped `Recursive` model with an `LGBMRegressor`,
`_native_lightgbm` can use `lightgbm.train` directly. This path requires
at least two training rows, numeric labels, a `float32` or `float64`
feature matrix, standard GBDT regression, split-count importance, an
explicit positive `n_jobs` and an integer or unset `random_state`.
It preserves the seed, thread count and boosting settings, then releases
the training dataset. Prediction, feature importance and persistence use
the same booster. Saving serializes the trees, avoiding an export and
reload at each cutoff.

Subclasses, categorical features, weights, constraints, gain importance,
early stopping and extra fit arguments such as callbacks use the
estimator's regular `fit` method. The native path accepts extra constructor
options for verbosity, column-wise or row-wise training and deterministic
execution. The regression test in `tests/integration/test_tabular_strategies.py`
compares booster parameters and model text to verify that the trees agree.

When `early_stopping` is configured, the training labels must end before
the holdout and its gap. Validation labels start in the holdout. This
distinction prevents a multi-output training target from overlapping the
validation labels. Boosting adapters use ten rounds of patience. A
compatible scikit-learn estimator receives explicit validation arrays.
With `refit_full=True` a fresh estimator trains on all eligible rows
using the chosen iteration count. Otherwise the preliminary fit is kept.

Direct quantile regression trains one additional estimator per requested
level per group and block. The adapter sets LightGBM's quantile objective,
XGBoost's `reg:quantileerror`, CatBoost's quantile loss or a compatible
scikit-learn quantile parameter. Include every requested level at fit time.
For example, four blocks and two levels require twelve point and quantile
estimators per group before any early-stopping refit.

`fit.importance()` reads `feature_importances_` or absolute coefficients
from point estimators where available. Contributions sharing a step and
feature name are summed across encoded columns and groups. Their magnitude
depends on the backend, feature units and number of groups.
See the [tabular tutorial](../tutorials/tabular.ipynb) for fitting examples.

## Neural windows

Each class in `neural.py` defines its settings and builds a fresh network
for each fit. You can construct a model without importing PyTorch.
Fitting imports `_training.py` and uses PyTorch Lightning on one device. The [neural tutorial](../tutorials/neural.ipynb)
covers construction and training with the `torch` extra.

Let `B` denote a batch of windows, `S` the number of jointly modeled
series, `C` the context length, `H` the fitted horizon, `F` the auxiliary
column count and `D` the number of output parameters per step.

```text
past targets     [B, S, C]          ──┐
                                      ├── network ── [B, S, H, D] ── decode
covariates       [B, S, C + H, F]  ──┘                    │
                                                         loss
training labels  [B, S, H]         ───────────────────────┘
```

A univariate network shares its parameters across series and sets `S=1`
in each example. A multivariate network stacks aligned series along `S`.
Its valid window timestamps must match across keys. At prediction the
key set and order must match the fitted network. Removing a series changes
the input dimension.

### Shared network options

The [model signatures](../reference/api/models.md) give the defaults for
each architecture. A setting that controls one kind of layer only affects
architectures containing that layer. For instance, `NLinear` uses one
linear projection regardless of the requested depth.

| Option | Meaning |
| --- | --- |
| `context`, `transforms` | Select the input length in steps or an aligned duration. The forecaster fits and applies the ordered transforms before extracting windows. |
| `hidden_size`, `n_layers` | Width and depth of the dense, recurrent, convolution or attention stack where applicable. Transformer widths must divide evenly among `n_heads`. |
| `dropout` | Fraction of activations masked by dropout layers during training. Choose a value from zero up to but excluding one. A single-layer recurrent encoder skips inter-layer dropout. |
| `series_batch_size`, `batch_size` | Number of series per draw for architectures using series batches and number of windows per optimizer step. See [availability and batching](#availability-and-batching). |
| `scaler`, `loss` | Per-window normalization and the training objective. The [loss](#losses-output-dimensions-and-quantiles) determines the output head. |
| `learning_rate`, `num_lr_decays`, `max_updates` | Initial Adam step size, number of scheduled halvings and limit on optimizer updates. |
| `early_stopping`, `refit_full` | A holdout split for validation and whether to retrain on all eligible windows after selecting a stopping point. |
| `seed`, `device` | Random seed and Lightning accelerator for one device. Use `"auto"` for automatic selection, `"cpu"` for the CPU or `"cuda"` for GPU execution on a CUDA host. |

### Availability and batching

1. `_frames` selects history through the training cutoff. `_windows`
   builds sliding windows of `C + H` rows, requiring finite context and
   training targets and excluding flagged target windows. A series with
   no complete window fails this check.
2. Auxiliary inputs use the order static, known, observed. Nonnumeric
   values receive codes from sorted training levels. Missing or unknown
   auxiliary values become zero. Known values beyond the specified lead
   and observed values after the publication limit are also zeroed.
   Consider a separate availability indicator if zero is meaningful.
3. Most networks shuffle complete windows. `MLP`, `NBEATS`, `NHITS`,
   `PatchTST`, `TiDE`, `TFT` and `DeepAR` also support sampling windows
   from right-aligned series batches. This path carries validity masks
   and can train on truncated windows with at least one valid historical
   and one valid target observation. `series_batch_size` limits series
   per draw and `batch_size` sets the number of windows drawn.
4. `DeepAR` learns one-step conditionals. At inference it carries the LSTM
   memory through the requested steps, feeding back a predicted location.
   The distribution decoder draws samples after that forward pass.

The final prediction uses each series' last context and future covariates.
For a shorter request, the network pads the unused future covariate rows
with zeros and returns the requested prefix. A longer horizon requires a
new fit. In-sample diagnostics reconstruct windows on demand and take their
first predicted step.

### Window scaling and optimization

The network scaler acts on each context separately, after any
[model transforms](transforms.md). It excludes forecast targets from the
scale calculation. `_losses.py` computes locations and scales from available
history and guards against a zero denominator.

| `scaler` | Calculation |
| --- | --- |
| `None` | Keep the input units. |
| `"standard"` | Subtract the mean and divide by the population standard deviation. |
| `"robust"` | Use the median and median absolute deviation. When that deviation vanishes, use a scaled standard deviation. |
| `"minmax"`, `"minmax1"` | Map the historical range to `[0, 1]` or `[−1, 1]`. |
| `"invariant"` | Apply an inverse hyperbolic sine after robust normalization. The inverse clips the argument to `[−12, 12]` before taking the hyperbolic sine. |
| `"revin"` | Standardize, apply a learned gain and bias for each channel, then undo the affine map on the outputs. |

The optimizer is Adam with the configured `learning_rate` and a limit of
`max_updates` gradient steps. Positive `num_lr_decays` enables a step
scheduler that halves the learning rate every
`max(1, max_updates // num_lr_decays)` updates. The seed controls weight
initialization and window sampling. Hardware and library kernels can
still change floating-point results.

Neural early stopping compares the validation loss after excluding the
holdout and gap from training windows. It keeps the best weights and
stops after five validation checks without improvement.
`refit_full=True` starts a fresh training run over all eligible history
for the chosen number of updates. Returned networks run in evaluation mode
on the CPU.

### What each architecture computes

Each model's `_build` method selects the layers for its input and output
shapes. Several models share an encoder in `_networks.py` and differ in
how they process the window or accept covariates.
`MLP`, `TiDE`, `TFT` and `DeepAR` have dedicated paths for column roles.
Other covariate-capable networks use separate projections for historical
inputs and future outputs. `NBEATS`, `NLinear`, `TSMixer` and `PatchTST`
read the target alone.

| Architecture | Computation in this implementation |
| --- | --- |
| `MLP`, `MLPMultivariate` | `_sequence.py` concatenates target history, historical observed values, the known plan and static inputs for a dense network. The multivariate version flattens all series into one joint readout. |
| `NLinear`, `XLinear` | NLinear projects deviations from the last point and restores that level. XLinear uses separate joint linear maps for a five-point smooth trend and the residuals. |
| `NBEATS`, `NBEATSx` | Process the reversed history as a residual. Each block subtracts a backcast and adds a forecast. Blocks alternate direct, polynomial trend and Fourier bases. The x variant accepts auxiliary inputs. |
| `NHITS` | Pool residuals at the specified scales, predict a reduced set of knots and linearly interpolate each block's contribution to the full horizon. |
| `TiDE` | `_sequence.py` compresses historical and known temporal features. Residual dense layers encode a window, decode per-step values and add a linear projection of the target history. |
| `DeepNPTS` | A dense head learns softmax weights over the context for each step and output channel. It returns weighted historical values. |
| `SOFTS`, `SOFTSSharp` | Project series into local representations and a shared core. Training samples across series, inference takes a weighted average. Sharp doubles the logits before pooling. |
| `TimeMixer` | Average-pool at several temporal resolutions, decompose each into a smooth trend and residual, then sum the scale forecasts. |
| `TSMixer`, `TSMixerx` | Alternate residual dense layers over time and over series. The x variant includes the auxiliary projections. |
| `RNN`, `GRU`, `LSTM` | Apply the corresponding PyTorch recurrent encoder and project its final state to all forecast steps. |
| `DilatedRNN`, `xLSTM` | DilatedRNN runs GRUs on interleaved time positions with increasing stride. xLSTM uses exponentially weighted input and forget gates with a running normalizer. |
| `DeepAR` | `_sequence.py` aligns the next known values with each recurrent input and predicts a conditional distribution. The default loss is Student's t. |
| `TCN`, `BiTCN` | Stack residual dilated causal convolutions. BiTCN also runs a second stack on reversed historical inputs. |
| `TimesNet` | Identify dominant frequencies with an FFT, reshape into period grids, apply two-dimensional convolutions and combine the results with frequency weights. |
| `TFT` | `_fusion.py` uses static conditioning, variable selection, separate past and future LSTMs, gated residuals and temporal attention. |
| `VanillaTransformer`, `Informer` | Encode time tokens with positional embeddings. Informer selects tokens by the spread of their attention scores and pools the encoded subset. |
| `PatchTST` | `_patch.py` projects overlapping patches, carries attention scores across layers and restores the last level and scale after the readout. `linear_hidden_size` sets the width of the feed-forward sublayer inside each attention block. |
| `iTransformer`, `TimeXer` | iTransformer attends across series represented by full contexts. TimeXer combines local patch tokens with a global query that attends across series. |
| `Autoformer`, `FEDformer` | Decompose into a smoothed trend and residual. Autoformer combines circularly shifted residuals at high-autocorrelation lags. FEDformer learns complex weights on retained Fourier modes. |
| `StemGNN` | Learn a symmetric graph, project residuals into the graph Laplacian eigenbasis, apply spectral filters and map back to series. |
| `KAN`, `RMoK` | KAN projects triangular basis values on a grid plus a nonlinear baseline. RMoK learns mixture weights for triangular, Gaussian and sinusoidal basis projections. |
| `TimeLLM` | Freeze the specified Transformers model. Map patches into its embedding space through a sampled token dictionary and train the alignment and forecast heads. Fitting may download the chosen revision. |
| `HINT` | Use a nested neural architecture, or MLP by default. When `reconciliation` is supplied, multiply decoded outputs by that matrix along the series axis. The matrix must follow the training key order. |

### Losses, output dimensions and quantiles

Point and quantile losses compare normalized values. Distribution losses
use parameters restored to the training units. The masked reduction gives
valid targets equal weight. The choice of loss also determines what can
be requested later.

| Loss | Training and prediction behavior |
| --- | --- |
| `mae`, `mse`, `rmse`, `mape`, `smape`, `mase` | One output per step. The percentage and scaled objectives return zero for a zero denominator. Neural MASE uses the mean absolute first difference of the context. |
| `huber`, `tukey` | One output per step with reduced sensitivity to large residuals. Tukey scales by the context standard deviation. |
| `quantile`, `huber_quantile` | One output per fitted level. Minimize the mean asymmetric absolute loss over levels, optionally with a Huber reduction. |
| `implicit_quantile`, `huber_implicit_quantile` | Draw probabilities during training and inject a cosine embedding of each level into the context. Inference uses the fitted levels. |
| `isqf` | Form an ordered sequence from the first output and cumulative positive increments. |
| `normal`, `student_t` | Predict location and scale, plus degrees of freedom above three for Student's t. The point is the distribution mean. |
| `poisson`, `negative_binomial` | Require nonnegative integer labels. Estimate a positive mean and, for the negative binomial, a dispersion parameter. |
| `tweedie` | Require nonnegative labels. Use variance power 1.5 and unit dispersion. Sampling uses a compound Poisson and gamma construction. |
| `gmm`, `pmm`, `nbmm` | Three-component Gaussian, Poisson or negative binomial mixtures. The count mixtures require nonnegative integer labels. |

Point losses need a separate calibration method for intervals. Quantile
losses require levels at fit time with native uncertainty. The closest
fitted level to 0.5 supplies `pred`. Include 0.5 explicitly when a median
is important. Distribution heads support native sampling. The decoder
uses inverse CDFs for normal, Student's t, Poisson and negative binomial
laws. Tweedie and mixture quantiles use 1,024 draws, so estimates at very
extreme levels can be noisy.

## Pretrained checkpoint adapters

Each adapter in `pretrained.py` declares its capabilities, loads its
checkpoint and converts a batch into forecasts. Capabilities can depend
on installed packages and the local checkpoint configuration. You can
check the inputs before loading weights or sending a request. Each fit
keeps its own runtime client or loaded weights.

```python
import zukunft as zk

panel = zk.datasets.air_passengers().train
model = zk.models.Chronos("amazon/chronos-2", context=48)
inputs = zk.Forecaster({"checkpoint": model}).inputs(panel)
assert "y" in inputs["column"].to_list()
```

Fitting resolves `context` in panel steps, retains the latest training
rows and loads the backend. The adapters keep the original checkpoint
weights. Prediction takes rows from `1 − context` through step `h`,
partitions them by key, and checks the result length before attaching
timestamps. Local PyTorch calls run under inference mode with the model's
seed.

| Adapter | Backend call and output |
| --- | --- |
| `Chronos` | Load a Chronos pipeline and call `predict_quantiles`. Chronos 2 and 3 can receive a dictionary with target, past known and observed covariates, and future known values. Other pipelines receive target tensors. |
| `TimesFM` | Compile the 2.5 200M torch model for the chosen context and horizon. With JAX and scikit-learn available, static and known columns can use the covariate regression path. The adapter reads deciles and trims padded forecast patches. A longer request reloads the compiled configuration. |
| `Moirai` | Build one forecast wrapper per series. Pass finite-value masks for the target, known plan and observed context. The first generation uses 128 samples for the mean and empirical quantiles. The second uses its median and trained quantile levels. |
| `TiRex` | Load a hub model, a local checkpoint file or `model.ckpt` in a directory. Pass a list of target contexts and read the model's quantile grid. |
| `Toto` | Build a masked tensor with target, observed history, known covariates and timestamps. Supply future known values separately. Quantile requests use 100 samples. |
| `TTM` | Use exactly the trailing context length required by the Tiny Time Mixer revision. A short history or a horizon beyond the output head raises an error. Native intervals require a multi-quantile head. |
| `FlowState` | Send a single target channel and the requested prediction length to the loaded model. Reshape the returned quantile grid into one row per step. |
| `TimeGPT` | Create a Nixtla client during fit. Prediction calls the hosted service and verifies the returned series identifiers and timestamps before restoring panel keys. |

For a local checkpoint with a fixed set of quantiles, `_values` sorts
the probability axis and linearly interpolates between adjacent levels.
An out-of-range request raises an error. For a point-only checkpoint,
consider [conformal calibration](validation.md).

**TimeGPT transmits data to Nixtla.** It sends temporary series identifiers,
timestamps, target history, declared historical covariates and any known
future plan. It drops the original key columns. Review the values and
column names before requesting a forecast. Credentials come from `api_key`
or `NIXTLA_API_KEY`. The saved specification omits the key, and saved
pretrained state omits live model objects. After loading, ensure the
checkpoint revision or service credentials are still available.

See the [pretrained tutorial](../tutorials/pretrained.ipynb) for planning
and the [verification report](../development/verification.md) for the
checkpoint and hosted-response tests performed during development.
