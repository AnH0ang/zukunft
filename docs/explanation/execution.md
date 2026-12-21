# From a panel to a forecast

## What runs when

A [panel](../reference/api/zukunft.md#zukunft.Panel) combines a lazy Polars
query with column roles and a time grid. Its schema is enough to resolve
selectors, identify model inputs and check feature names. Binding can catch
a lag of a known column before reading observations. Finding duplicate
timestamps requires the values, so validation executes a query.

The [plan report](../reference/api/zukunft.md#zukunft.explain) describes
outer fits and any validation work requested by an ensemble, calibration
stage or search. Its rows describe model fits at the procedure level.
One direct model can train several estimators, and one statistical model
can fit many series.

## Where the computation changes shape

| Layer | Work |
| --- | --- |
| Panel | Applies the [availability rules](availability.md), constructs the grid and identifies missing observations |
| Preprocessing | Repairs historical rows once for the models that share a forecaster |
| Model transforms | Learn parameters from the available history, then transform the target or numeric inputs |
| Features | Build clamped lags, apply expressions in order and reduce over the selected scope |
| Model | Fits parameters from ordered observations and forecasts on its training scale |
| Inverse transforms | Restore the target scale in reverse order |
| Combination | Aligns predictions from named members on their original scale |
| Adjustment | Applies corrections such as clipping, rounding or final reconciliation |

Backtests repeat this process from each training cutoff. The evaluation
joins observations from the original panel, keeping preprocessing of
training data separate from the outcomes being scored.

## Lazy frames and fitted parameters

A feature or training frame remains a lazy query. Polars can select only
the source columns it needs and push filters toward a Parquet scan.
Statistical models use Rust kernels inside Polars. Tabular estimators
receive numeric arrays. Networks consume windows sampled from ordered
arrays. These training calls learn parameters once and return a fitted
object that can serve repeated forecasts.

Direct models use one or more estimators for the requested steps.
A recursive model trains on one-step examples and uses each new prediction
to construct the next input. Its feedback loop runs across all participating
series at one step before moving to the next.

## What fits in memory

Writing results to a sink returns a scan of completed Parquet files. This
avoids keeping the full output in the caller's memory. The amount of
training data that needs to be resident depends on the estimator and on
whether the features read across series. Independent local forecasts can
be [partitioned on whole series](../how-to/persistence.ipynb).
A cross-series mean, a reconciled total or a joint trajectory needs the
other series that contribute to it. Filtering the final result does not
remove those dependencies.

An evaluation operation follows its input. A lazy forecast scan keeps
the score calculation lazy, while an eager forecast returns eager scores.
The [frame reference](../reference/schemas.md) describes the keys needed
to align predictions, reports and state.
