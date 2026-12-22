# How zukunft computes a forecast

A `Panel` describes what a model can read. A `Forecaster` describes the
procedure to run at a cutoff. A `Fitted` stores the result of running
that procedure. You can use the same fitted parameters for another
horizon, a new set of future inputs, or a simulation, subject to the
model's capabilities.

## Trace one forecast

This example uses Python 3.13 or later and the core package. Each row
describes one day. The last two values stay in the original panel for
scoring. The model sees only the first four values.

```python
import polars as pl
import zukunft as zk

sales = pl.DataFrame(
    {
        "store": ["A"] * 6,
        "day": [1, 2, 3, 4, 5, 6],
        "units": [8, 10, 7, 12, 14, 11],
    }
)
panel = zk.Panel(sales, keys="store", time="day", target="units", freq="1i")
fc = zk.Forecaster({"last": zk.models.Naive()})
fit = fc.fit(panel.as_of(4), h=2)
pred = fit.predict()
scored = zk.with_actual(pred, panel)

assert pred["cutoff"].to_list() == [4, 4]
assert pred["step"].to_list() == [1, 2]
assert pred["pred"].to_list() == [12.0, 12.0]
assert scored["actual"].to_list() == [14.0, 11.0]
assert zk.evaluate(scored, zk.metrics.mae())["mae"][0] == 1.5
```

The forecast belongs to cutoff 4 even though the results refer to days
5 and 6. The mean absolute error combines an underestimate of two units
with an overestimate of one unit. Changing either held-out value changes
the score without changing the fit.

```text
Original panel                        Forecast procedure
      │                                      │
      ├── as_of(4) ── masked panel ──► fit(h=2)
      │                                      │
      │                             state for store A
      │                                      │
      │                                  predict()
      │                                      │
      └──────► with_actual ◄──── forecasts for days 5 and 6
                    │
              evaluate()
```

## Follow the computation

| Question | Technical explanation | Main source locations in `zukunft` |
| --- | --- | --- |
| Which rows and models reach training? | [Binding, cutoffs, validation, and fitting](forecaster.md) | `panel/core.py`, `models/capabilities.py`, `forecaster/origin.py`, `forecaster/training.py`, `forecaster/engine.py` |
| Which observation can a lag use? | [Feature evaluation and time windows](features.md) | `features/`, `ts/` |
| How does a model return to the original units? | [History preparation and reversible transforms](transforms.md) | `preprocessing/pipeline.py`, `transforms/` |
| How does each statistical model fit and forecast? | [Statistical algorithms](models.md) | `models/statistical/` |
| Where does Polars call Rust? | [Kernels and statistical state](kernels.md) | `models/statistical/kernels.py`, `frames/plugins.py` and the Rust crates |
| How do estimators and networks consume a panel? | [Tabular, neural, and pretrained models](learning.md) | `models/tabular/`, `models/neural/`, `models/pretrained/` |
| How do point forecasts, intervals, paths, and scenarios differ? | [Prediction and simulation](prediction.md) | `forecaster/prediction.py`, `uncertainty/paths.py`, `scenarios/forecasts.py` |
| Which forecasts can train another stage? | [Backtesting, calibration, evaluation, and tuning](validation.md) | `forecaster/planning.py`, `splits.py`, `evaluation/`, `metrics/`, `models/combined/`, `tuning/` |
| How do group forecasts add up? | [Hierarchies and reconciliation](hierarchies.md) | `hierarchy/`, `adjustments.py` |
| What stays in memory or on disk? | [Batch execution and the fitted object](lifecycle.md) | `frames/output.py`, `frames/batches.py`, `forecaster/persistence.py` |

The implementation names identify where each operation runs. Internal
modules and state columns can change. Use the
[public API](../reference/api/zukunft.md) and
[frame schemas](../reference/schemas.md) when you build another application
on top of a forecast.
