# zukunft

Forecast panels of regular time series with Polars. The package pairs a lazy
frame and explicit column roles with named models and a common forecast schema.

The [benchmark report](https://anh0ang.github.io/zukunft/benchmarks/results/)
compares zukunft with StatsForecast, MLForecast, NeuralForecast and tsfresh.
It tracks runtime and peak memory across commits. You can also
[run the benchmarks locally](https://github.com/AnH0ang/zukunft/blob/main/benchmarks/README.md).

## First forecast

Install the package with `python -m pip install zukunft`. For a source
checkout, install Python 3.13, Rust and just, then run `just build`.
Use `.venv/bin/python` to run the example.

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

The core requires Python 3.13+, Polars 2.2+, NumPy 2.1+, SciPy 1.14.1+,
attrs 25.4+ and cattrs 25.3+. A source build compiles the Rust expression
plugin with maturin. Enable individual extras with
`python -m pip install 'zukunft[gbm,tune]'` or, in a checkout,
`just build --extras gbm,tune`.
Available extras include `gbm`, `torch`, `tune`, `plots` and `holidays`.
For [pretrained models](https://anh0ang.github.io/zukunft/reference/dependencies/#pretrained-models),
install the `chronos` or `timesfm` extra.

The `torch` extra supplies 36 networks trained locally with PyTorch and Lightning.

[Contributing](https://github.com/AnH0ang/zukunft/blob/main/CONTRIBUTING.md) covers builds, tests, and docs. See also
[the changelog](https://github.com/AnH0ang/zukunft/blob/main/CHANGELOG.md) and [the documentation](https://anh0ang.github.io/zukunft/).
The [feature directory](https://anh0ang.github.io/zukunft/reference/) links to
examples and signatures. [Technical details](https://anh0ang.github.io/zukunft/technical/)
trace a forecast from the input panel through fitting, prediction and scoring.

Set `ZUKUNFT_BATCH_SIZE` to a positive number of series to control batch size
(default 4,096). A `sink=` directory receives Parquet files and the caller gets
a lazy scan. Shared models, recursive updates, and joint or hierarchical
calculations can still require the complete panel or forecast in memory.

Load fitted directories only from trusted sources. Their specifications and
Python estimator payloads use pickle. Pretrained models can download
weights before running inference locally.
