# How reconciliation makes forecasts add up

Suppose a retailer forecasts each store, each product, and the total.
An independent model for the total can disagree with the sum of the
store forecasts. Reconciliation chooses one set of bottom forecasts
and reconstructs every aggregate from that set. A forecast is coherent
when every reported aggregate equals the sum of its members.

## The membership matrix

A `Hierarchy` lists grouping columns at each level. The final level must
match the original panel keys in order. An empty level represents the
grand total. Higher levels may include static columns such as a store's
region. Every level needs a unique label.

For stores A and B selling products X and Y, the specification
`zk.Hierarchy([], ["store"], ["item"], ["store", "item"])` defines
crossed groups. Every store sells more than one item and each item
belongs to several stores. Its summing matrix `S` has a row for each
node and a column for each bottom series.

| Node | A X | A Y | B X | B Y |
| --- | ---: | ---: | ---: | ---: |
| Total | 1 | 1 | 1 | 1 |
| Store A | 1 | 1 | 0 | 0 |
| Store B | 0 | 0 | 1 | 1 |
| Item X | 1 | 0 | 1 | 0 |
| Item Y | 0 | 1 | 0 | 1 |
| A X | 1 | 0 | 0 | 0 |
| A Y | 0 | 1 | 0 | 0 |
| B X | 0 | 0 | 1 | 0 |
| B Y | 0 | 0 | 0 | 1 |

`hier.matrix(panel)` returns the nonzero memberships as a long Polars
frame. The `bottom_` columns identify the original series. This example
has 16 memberships, one for each of four bottom series at each of four
levels. If `b` is a column of bottom forecasts, `S @ b` gives the
complete set of coherent forecasts.

```python
import polars as pl
import zukunft as zk

data = pl.DataFrame(
    {
        "store": ["A", "A", "B", "B"],
        "item": ["X", "Y", "X", "Y"],
        "units": [2, 3, 5, 7],
    }
).join(pl.DataFrame({"day": [1, 2, 3]}), how="cross")
p = zk.Panel(data, keys=["store", "item"], time="day", target="units", freq="1i")
hier = zk.Hierarchy([], ["store"], ["item"], ["store", "item"])
assert hier.matrix(p).height == 16

all_levels = p.aggregate(hier)
fc = zk.Forecaster(
    {"last": zk.models.Naive()},
    adjustments=[zk.adjustments.reconcile(hier, method="bottom_up")],
)
pred = fc.forecast(all_levels, h=1)
assert pred.height == 9
assert pred.filter(pl.col("level") == "total")["pred"][0] == 17
assert pred.filter(pl.col("level") == "store")["pred"].sum() == 17
```

## Aggregating observations

`Panel.aggregate` groups the original observations separately for each
level and timestamp. The bottom rows retain the original values. The
resulting keys contain all dimensions plus the categorical `level`.
A dimension outside the current group has a typed null. Joins compare
null keys as equal so that totals, subtotals, and bottom rows retain
their identities.

The default target aggregation is `sum`. Other named rules are `mean`,
`min`, `max`, `first`, `last`, and `median`. A named reduction returns
null when all contributing values are null. You can also supply a
Polars expression. All seven reconciliation methods use additive
constraints. Choose an additive target such as units sold when applying
them. A mean price at a parent is generally not the sum of child prices.

Use `covariates=` to give a separate aggregation rule for each
non-grouping input or weight. A column without a rule retains its
bottom values and becomes null above that level. `fc.inputs` marks
such inputs as `bottom_only`. The known-value check expects them only
on bottom rows. An estimator using the aggregate rows must still
handle their missing inputs. Supply an explicit aggregation rule if
the estimator needs a value there.

## Reconciliation methods

The hierarchy passed to `reconcile` must match the one used for
`aggregate`. The adjustment runs last, after model combination and other
adjustments. It requires a forecast for every node at every coordinate.
A skipped series can leave an incomplete grid. Inspect `fit.report()`
and the selected steps before applying the adjustment.

| Method | Which information determines the bottom values | Group structure |
| --- | --- | --- |
| `bottom_up` | Use the original bottom forecasts and sum them by level with Polars. | Nested or crossed |
| `top_down` | Allocate the highest-level forecasts to their descendants. | Nested |
| `middle_out` | Allocate the forecasts at the supplied intermediate `level`, then sum the bottom values back up. | Nested |
| `ols` | Project all node forecasts with equal error weights. | Nested or crossed |
| `wls_struct` | Use the count of bottom members in each node as its error weight. | Nested or crossed |
| `wls_var` | Estimate a separate mean squared one-step error for each node. | Nested or crossed |
| `mint_shrink` | Use an estimated covariance matrix with off-diagonal entries shrunk toward zero. | Nested or crossed |

For `shares="historical"` the engine uses each bottom series' total
target over the prepared history. It divides by the sum of those totals
under the selected parent. For `shares="forecast"`, it distributes the
parent forecast one level at a time according to the child forecasts
at that step. A denominator with absolute value below `1e-8` gives
equal shares among the children of that allocation.

## The linear projection

For each model and cutoff, the engine orders nodes and builds `S` as
a sparse matrix. A scenario or fold gets its own block. Each column
of the value matrix `Y` carries one forecast coordinate. For simulated
paths, the sample identifier is part of that coordinate.

Each row of a constraint matrix `C` subtracts the appropriate bottom
sum from an upper node. Coherence means `C @ Y` is zero. Let `W` be the
error weight matrix for the chosen projection. The implementation uses
the following operations.

1. Compute the discrepancies `D = C @ Y`.
2. Solve `(C @ W @ C.T) @ U = D` for the correction coefficients `U`.
3. Subtract the bottom rows of `W @ C.T @ U` from the original bottom
   forecasts to obtain the corrected bottom matrix `B`.
4. If `nonnegative=True`, clip `B` at zero. Rebuild all rows as `S @ B`.

The solver uses sparse LU for diagonal weights. For the dense covariance
case, it uses a linear solve and falls back to least squares for a
singular system. All forecast coordinates in the block share the same
linear system. Clipping acts on the bottom values before summation.
This preserves additivity and can change an originally negative total.

`wls_var` and `mint_shrink` pivot the fitted model's one-step residuals
by node, discard dates with missing residuals, and require at least two
aligned dates. The variance method adds `2e-8` to the mean squared
errors. The shrinkage method centers the errors and estimates the
covariance. It uses the estimated variability of off-diagonal
correlations to choose a shrinkage intensity between zero and one.
The diagonal has a floor of `2e-8`. This method needs memory for a
dense matrix with one row and column per node.

## Why intervals use paths

A quantile of a sum depends on the joint distribution. The adjustment
rejects a frame with marginal quantile columns. When you request
quantiles through `predict`, the forecaster reconciles the point
forecasts and the joint simulation paths. It then takes a quantile
across the reconciled samples at each node and time.

Individual paths add up. The separately reported 90th percentiles
can differ from the sum of the bottom 90th percentiles. Use the
[path calculation](prediction.md) for a new aggregate or a total over
several steps. Keep all contributing series through reconciliation.
The forecaster applies any `where` filter afterward. See the
[hierarchy tutorial](../tutorials/hierarchies.ipynb).
