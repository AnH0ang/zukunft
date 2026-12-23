"""Small Optuna search spaces returning configured estimators and networks."""

from .models.neural.autoformer import autoformer
from .models.neural.bitcn import bitcn
from .models.neural.deep_ar import deepar
from .models.neural.deep_npts import deepnpts
from .models.neural.dilated_rnn import dilatedrnn
from .models.neural.dlinear import dlinear
from .models.neural.fedformer import fedformer
from .models.neural.gru import gru
from .models.neural.hint import hint
from .models.neural.informer import informer
from .models.neural.itransformer import itransformer
from .models.neural.kan import kan
from .models.neural.linear import linear
from .models.neural.lstm import lstm
from .models.neural.mlp import mlp
from .models.neural.mlp_multivariate import mlpmultivariate
from .models.neural.nbeats import nbeats
from .models.neural.nbeatsx import nbeatsx
from .models.neural.nhits import nhits
from .models.neural.nlinear import nlinear
from .models.neural.patch_tst import patchtst
from .models.neural.rbf import rbf
from .models.neural.rmok import rmok
from .models.neural.rnn import rnn
from .models.neural.scinet import scinet
from .models.neural.softs import softs
from .models.neural.softs_sharp import softssharp
from .models.neural.stem_gnn import stemgnn
from .models.neural.tcn import tcn
from .models.neural.tft import tft
from .models.neural.tide import tide
from .models.neural.time_mixer import timemixer
from .models.neural.times_net import timesnet
from .models.neural.timexer import timexer
from .models.neural.ts_mixer import tsmixer
from .models.neural.ts_mixerx import tsmixerx
from .models.neural.vanilla_transformer import vanillatransformer
from .models.neural.xlinear import xlinear
from .models.neural.xlstm import xlstm
from .models.tabular.spaces import (
    catboost,
    elastic_net,
    lasso,
    lightgbm,
    linear_regression,
    random_forest,
    ridge,
    xgboost,
)

__all__ = [
    "lightgbm",
    "xgboost",
    "catboost",
    "linear_regression",
    "ridge",
    "lasso",
    "elastic_net",
    "random_forest",
    "mlp",
    "nbeats",
    "nbeatsx",
    "nhits",
    "linear",
    "dlinear",
    "nlinear",
    "rbf",
    "tide",
    "deepnpts",
    "mlpmultivariate",
    "softs",
    "softssharp",
    "timemixer",
    "tsmixer",
    "tsmixerx",
    "xlinear",
    "rnn",
    "lstm",
    "gru",
    "dilatedrnn",
    "deepar",
    "xlstm",
    "tcn",
    "bitcn",
    "scinet",
    "timesnet",
    "tft",
    "vanillatransformer",
    "informer",
    "autoformer",
    "fedformer",
    "patchtst",
    "itransformer",
    "timexer",
    "kan",
    "rmok",
    "stemgnn",
    "hint",
]
