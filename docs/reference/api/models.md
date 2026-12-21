# zukunft.models

Compare [model capabilities](../models.md) or look up shared settings for [statistical models](../../technical/models.md), [tabular estimators](../../technical/learning.md#tabular-strategies), [neural networks](../../technical/learning.md#shared-network-options) and [pretrained models](../../technical/learning.md#pretrained-checkpoint-adapters).

The links below show each shared method on one model in the family. Each class also lists its inherited methods.

| Model family | Shared methods |
| --- | --- |
| Combined | [`panels`](#zukunft.models.Bag.panels), [`predict_members`](#zukunft.models.Bag.predict_members), [`replace`](#zukunft.models.Bag.replace), [`calibration`](#zukunft.models.Ensemble.calibration), [`learned`](#zukunft.models.Stack.learned) |
| Neural | [`capabilities`](#zukunft.models.Autoformer.capabilities), [`fit`](#zukunft.models.Autoformer.fit), [`inputs`](#zukunft.models.Autoformer.inputs), [`replace`](#zukunft.models.Autoformer.replace) |
| Pretrained | [`fit`](#zukunft.models.Chronos.fit), [`inference_mode`](#zukunft.models.Chronos.inference_mode), [`inputs`](#zukunft.models.Chronos.inputs), [`load_checkpoint`](#zukunft.models.Chronos.load_checkpoint), [`replace`](#zukunft.models.Chronos.replace), [`revision_options`](#zukunft.models.Chronos.revision_options), [`capabilities`](#zukunft.models.TimeGPT.capabilities) |
| Statistical | [`batchable`](#zukunft.models.ADIDA.batchable), [`bind`](#zukunft.models.ADIDA.bind), [`can_defer_fitted`](#zukunft.models.ADIDA.can_defer_fitted), [`durations`](#zukunft.models.ADIDA.durations), [`fit_batches`](#zukunft.models.ADIDA.fit_batches), [`fit_frame`](#zukunft.models.ADIDA.fit_frame), [`fit_state`](#zukunft.models.ADIDA.fit_state), [`inputs`](#zukunft.models.ADIDA.inputs), [`insample_frame`](#zukunft.models.ADIDA.insample_frame), [`predict_frame`](#zukunft.models.ADIDA.predict_frame), [`predict_grid`](#zukunft.models.ADIDA.predict_grid), [`propagate`](#zukunft.models.ADIDA.propagate), [`replace`](#zukunft.models.ADIDA.replace), [`sample_paths`](#zukunft.models.ADIDA.sample_paths), [`settings`](#zukunft.models.ADIDA.settings), [`update_frame`](#zukunft.models.ADIDA.update_frame) |
| Tabular | [`capabilities`](#zukunft.models.Direct.capabilities), [`feature_inputs`](#zukunft.models.Direct.feature_inputs), [`fit`](#zukunft.models.Direct.fit), [`importance_steps`](#zukunft.models.Direct.importance_steps), [`inputs`](#zukunft.models.Direct.inputs), [`labels`](#zukunft.models.Direct.labels), [`replace`](#zukunft.models.Direct.replace), [`sample_paths`](#zukunft.models.Direct.sample_paths), [`targets`](#zukunft.models.Direct.targets), [`training_frame`](#zukunft.models.Direct.training_frame), [`training_rows`](#zukunft.models.Direct.training_rows), [`validate_roles`](#zukunft.models.Direct.validate_roles), [`with_seed`](#zukunft.models.Direct.with_seed), [`check_quantile`](#zukunft.models.MultiOutput.check_quantile), [`clamp`](#zukunft.models.MultiOutput.clamp), [`plan`](#zukunft.models.MultiOutput.plan), [`training_frames`](#zukunft.models.MultiOutput.training_frames) |

::: zukunft.models.ADIDA

::: zukunft.models.ARCH

::: zukunft.models.ARIMA

::: zukunft.models.AutoARIMA

::: zukunft.models.AutoCES

::: zukunft.models.AutoETS

::: zukunft.models.AutoMFLES

::: zukunft.models.AutoRegressive

::: zukunft.models.AutoTBATS

::: zukunft.models.AutoTheta

::: zukunft.models.Autoformer

::: zukunft.models.Bag

::: zukunft.models.BiTCN

::: zukunft.models.Chronos

::: zukunft.models.Constant

::: zukunft.models.Croston

::: zukunft.models.DeepAR

::: zukunft.models.DeepNPTS

::: zukunft.models.DilatedRNN

::: zukunft.models.Direct

::: zukunft.models.Ensemble

::: zukunft.models.FEDformer

::: zukunft.models.GARCH

::: zukunft.models.GRU

::: zukunft.models.HINT

::: zukunft.models.HistoricAverage

::: zukunft.models.Holt

::: zukunft.models.HoltWinters

::: zukunft.models.Hurdle

::: zukunft.models.IMAPA

::: zukunft.models.Informer

::: zukunft.models.KAN

::: zukunft.models.LSTM

::: zukunft.models.MFLES

::: zukunft.models.MLP

::: zukunft.models.MLPMultivariate

::: zukunft.models.MSTL

::: zukunft.models.MultiOutput

::: zukunft.models.NBEATS

::: zukunft.models.NBEATSx

::: zukunft.models.NHITS

::: zukunft.models.NLinear

::: zukunft.models.Naive

::: zukunft.models.PatchTST

::: zukunft.models.RMoK

::: zukunft.models.RNN

::: zukunft.models.RandomWalkWithDrift

::: zukunft.models.Recursive

::: zukunft.models.Residual

::: zukunft.models.SOFTS

::: zukunft.models.SOFTSSharp

::: zukunft.models.SeasonalExponentialSmoothing

::: zukunft.models.SeasonalNaive

::: zukunft.models.SeasonalWindowAverage

::: zukunft.models.SimpleExponentialSmoothing

::: zukunft.models.Stack

::: zukunft.models.StemGNN

::: zukunft.models.TBATS

::: zukunft.models.TCN

::: zukunft.models.TFT

::: zukunft.models.TSB

::: zukunft.models.TSMixer

::: zukunft.models.TSMixerx

::: zukunft.models.Theta

::: zukunft.models.TiDE

::: zukunft.models.TimeGPT

::: zukunft.models.TimeLLM

::: zukunft.models.TimeMixer

::: zukunft.models.TimeXer

::: zukunft.models.TimesFM

::: zukunft.models.TimesNet

::: zukunft.models.VanillaTransformer

::: zukunft.models.WindowAverage

::: zukunft.models.XLinear

::: zukunft.models.iTransformer

::: zukunft.models.kernel

::: zukunft.models.xLSTM
