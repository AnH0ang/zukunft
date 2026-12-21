# zukunft.models

Compare [model capabilities](../models.md) or look up shared settings for [statistical models](../../technical/models.md), [tabular estimators](../../technical/learning.md#tabular-strategies), [neural networks](../../technical/learning.md#shared-network-options) and [pretrained models](../../technical/learning.md#pretrained-checkpoint-adapters).

The links below show each shared method on one model in the family. Each class also lists its inherited methods.

| Model family | Shared methods |
| --- | --- |
| Combined | [`replace`](#zukunft.models.Bag.replace) |
| Neural | [`capabilities`](#zukunft.models.Autoformer.capabilities), [`fit`](#zukunft.models.Autoformer.fit), [`inputs`](#zukunft.models.Autoformer.inputs), [`replace`](#zukunft.models.Autoformer.replace) |
| Pretrained | [`fit`](#zukunft.models.Chronos.fit), [`inputs`](#zukunft.models.Chronos.inputs), [`replace`](#zukunft.models.Chronos.replace), [`capabilities`](#zukunft.models.FlowState.capabilities) |
| Statistical | [`bind`](#zukunft.models.ADIDA.bind), [`fit_frame`](#zukunft.models.ADIDA.fit_frame), [`inputs`](#zukunft.models.ADIDA.inputs), [`insample_frame`](#zukunft.models.ADIDA.insample_frame), [`predict_frame`](#zukunft.models.ADIDA.predict_frame), [`replace`](#zukunft.models.ADIDA.replace), [`update_frame`](#zukunft.models.ADIDA.update_frame) |
| Tabular | [`capabilities`](#zukunft.models.Direct.capabilities), [`fit`](#zukunft.models.Direct.fit), [`inputs`](#zukunft.models.Direct.inputs), [`replace`](#zukunft.models.Direct.replace), [`training_frame`](#zukunft.models.Direct.training_frame) |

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

::: zukunft.models.FlowState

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

::: zukunft.models.Moirai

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

::: zukunft.models.TTM

::: zukunft.models.Theta

::: zukunft.models.TiDE

::: zukunft.models.TiRex

::: zukunft.models.TimeGPT

::: zukunft.models.TimeLLM

::: zukunft.models.TimeMixer

::: zukunft.models.TimeXer

::: zukunft.models.TimesFM

::: zukunft.models.TimesNet

::: zukunft.models.Toto

::: zukunft.models.VanillaTransformer

::: zukunft.models.WindowAverage

::: zukunft.models.XLinear

::: zukunft.models.iTransformer

::: zukunft.models.kernel

::: zukunft.models.xLSTM
