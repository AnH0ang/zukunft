"""Neural forecast specifications. PyTorch is imported only during fitting."""

from ._base import _DIST as _DIST
from ._base import _POINT as _POINT
from ._base import _QUANTILE as _QUANTILE
from ._base import Neural as Neural
from .autoformer import Autoformer
from .bitcn import BiTCN
from .deep_ar import DeepAR
from .deep_npts import DeepNPTS
from .dilated_rnn import DilatedRNN
from .fedformer import FEDformer
from .gru import GRU
from .hint import HINT
from .informer import Informer
from .itransformer import iTransformer
from .kan import KAN
from .lstm import LSTM
from .mlp import MLP
from .mlp_multivariate import MLPMultivariate
from .nbeats import NBEATS
from .nbeatsx import NBEATSx
from .nhits import NHITS
from .nlinear import NLinear
from .patch_tst import PatchTST
from .rmok import RMoK
from .rnn import RNN
from .softs import SOFTS
from .softs_sharp import SOFTSSharp
from .stem_gnn import StemGNN
from .tcn import TCN
from .tft import TFT
from .tide import TiDE
from .time_llm import TimeLLM
from .time_mixer import TimeMixer
from .times_net import TimesNet
from .timexer import TimeXer
from .ts_mixer import TSMixer
from .ts_mixerx import TSMixerx
from .vanilla_transformer import VanillaTransformer
from .xlinear import XLinear
from .xlstm import xLSTM

__all__ = [
    "MLP",
    "NBEATS",
    "NBEATSx",
    "NHITS",
    "NLinear",
    "TiDE",
    "DeepNPTS",
    "MLPMultivariate",
    "SOFTS",
    "SOFTSSharp",
    "TimeMixer",
    "TSMixer",
    "TSMixerx",
    "XLinear",
    "RNN",
    "LSTM",
    "GRU",
    "DilatedRNN",
    "DeepAR",
    "xLSTM",
    "TCN",
    "BiTCN",
    "TimesNet",
    "TFT",
    "VanillaTransformer",
    "Informer",
    "Autoformer",
    "FEDformer",
    "PatchTST",
    "iTransformer",
    "TimeXer",
    "KAN",
    "RMoK",
    "StemGNN",
    "TimeLLM",
    "HINT",
]
