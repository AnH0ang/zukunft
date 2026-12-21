# zukunft

Forecast panels of regular time series with Polars. The package pairs a lazy
frame and explicit column roles with named models and a common forecast schema.

Read the [verification report](https://anh0ang.github.io/zukunft/development/verification/)
for reference accuracy, benchmark scope and operational limits.
The [benchmark report](https://anh0ang.github.io/zukunft/benchmarks/results/)
compares runtime, memory and forecast accuracy by dataset. You can also
[download the JSON records](https://github.com/AnH0ang/zukunft/tree/main/benchmarks/results)
or [reproduce the comparisons](https://github.com/AnH0ang/zukunft/blob/main/benchmarks/README.md).

## First forecast

Install the package with `python -m pip install zukunft`. From a source
checkout with Rust and uv installed, run `uv sync --locked`.

```python
import zukunft as zk

data = zk.datasets.air_passengers()
fc = zk.Forecaster({"year": zk.models.SeasonalNaive(season=12)})
pred = fc.forecast(data.train, h=data.h, quantiles=zk.interval(0.8))
scores = zk.evaluate(
    zk.with_actual(pred, data.panel),
    [zk.metrics.mae(), zk.metrics.mase(season=12)],
    panel=data.panel,
)
```

The example uses bundled monthly data. For your own data, declare one row per
key and timestamp in a `zk.Panel`. Set `target`, `keys`, `time`, and `freq`.
Declare future plans as `known`, historical measurements as `observed`, and
series attributes as `static`. Use `panel.as_of(cutoff)` to hold out a period.

## Installation and optional features

The core requires Python 3.13+, Polars 2.2+, NumPy 2.1+ and SciPy 1.14.1+. A source build
compiles the Rust expression plugin with maturin. Enable individual extras
with `uv sync --extra gbm --extra tune` or install a built wheel with pip.
Available extras include `gbm`, `torch`, `tune`, `plots`, `holidays`, and
one per pretrained family. Some pretrained runtimes require separate
environments. Follow the [Moirai and Toto installation instructions](https://anh0ang.github.io/zukunft/reference/dependencies/#moirai-and-toto)
to add their checkpoint implementations on Python 3.13.

The `torch` extra supplies 36 networks trained locally with PyTorch and Lightning.
On samples of 128 M4 hourly series and 128 M4 monthly series, NHITS, NBEATS,
PatchTST and TFT all matched NeuralForecast within the 5% MASE target.
See the [verification report](https://anh0ang.github.io/zukunft/development/verification/) for the
training settings and seasonal naive comparisons.

[Contributing](https://github.com/AnH0ang/zukunft/blob/main/CONTRIBUTING.md) covers builds, tests, and docs. See also
[the changelog](https://github.com/AnH0ang/zukunft/blob/main/CHANGELOG.md) and [the documentation](https://anh0ang.github.io/zukunft/).
The [feature directory](https://anh0ang.github.io/zukunft/reference/) links to
examples and signatures. [Technical details](https://anh0ang.github.io/zukunft/technical/)
trace a forecast from the input panel through fitting, prediction and scoring.
The [API design](https://github.com/AnH0ang/zukunft/blob/main/API_DESIGN.md)
and [implementation guide](https://github.com/AnH0ang/zukunft/blob/main/IMPLEMENATION_GUIDE.md)
describe the target contract and release criteria.

Set `ZUKUNFT_BATCH_SIZE` to a positive number of series to control batch size
(default 4,096). A `sink=` directory receives Parquet files and the caller gets
a lazy scan. Shared models, recursive updates, and joint or hierarchical
calculations can still require the complete panel or forecast in memory.

Load fitted directories only from trusted sources. Their specifications and
Python estimator payloads use pickle. TimeGPT sends input series to Nixtla.
Other checkpoint adapters can download weights before local inference.
