# Why an interval differs from a trajectory

An 80% central prediction interval spans the 10th and 90th percentiles.
Each endpoint describes one future time. A series of daily upper endpoints
says little about how often several unusually high days occur together.

A sample path represents one possible future. Within a path the values
share a sample identifier. The distribution of seven-day totals comes
from the sums within paths. Adding the seven marginal 90th percentiles
would assume an extreme dependence pattern. The same issue arises when
combining store forecasts into a regional total.

## Where uncertainty comes from

| Method | Source of information |
| --- | --- |
| Native | A model's own predictive distribution or quantile outputs |
| Quantile regression | Separate quantile objectives in supported direct regressors |
| Bootstrap | Repeated simulation with errors drawn from fitted residuals |
| Conformal | Forecast errors from validation periods earlier than the prediction cutoff |

Recursive forecasts feed simulated errors into later lag features.
Differencing has a similar dependence across time because inversion
accumulates changes. The uncertainty of the restored level therefore
depends on the whole path. For a differenced target, conformal calibration
or bootstrap intervals account for the restoration to the original scale.

## Calibration pools

Conformal calibration groups validation errors by model and forecast step.
Optional grouping columns split those pools further. Normalizing the error
by the series scale lets large and small series contribute comparable
scores. The distribution method combines each signed score with its
reflection. The error method derives an interval radius from the absolute
scores. The [state frame](../reference/schemas.md#fitted-state) retains
the errors used for this calculation.

A more extreme endpoint needs more validation errors. The 10th and 90th
percentiles require at least ten errors for every group and step. With
five series and four folds a complete pool contains twenty errors. Dividing
that pool by series leaves only four errors in each. Transfer can supply
a pooled estimate to an unseen group. It cannot increase the historical
sample size of a small existing group.

[Measured coverage](../tutorials/intervals.ipynb) is the proportion of
held-out observations that fall within the interval. It varies with sample
size and changes in the process that generated the series. Interval width
and pinball loss provide additional information when comparing forecasts.
