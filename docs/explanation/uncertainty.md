# Prediction intervals and sample paths

An 80% central prediction interval spans the 10th and 90th percentiles
for one future observation. A sample path represents one possible sequence
of observations. The distinction matters when you forecast a total.

## Why quarterly intervals don't give an annual interval

Consider four quarters of [holiday travel](../tutorials/intervals.ipynb).
A forecast can put the same upper bound on each quarter in two different
situations. In one, a strong first quarter tends to lead to a strong year.
In the other, an early holiday shifts travel out of the next quarter.
The annual totals can differ even when the quarterly intervals match.

Each simulated path has a `sample` identifier. Summing the four values with
the same identifier gives one possible annual total. Taking percentiles
of those totals preserves the relationship between quarters in the simulation.
Adding four quarterly 90th percentiles generally gives a different result.

## Sources of uncertainty

| Method | How zukunft estimates uncertainty |
| --- | --- |
| Native intervals | Uses the model's predictive distribution or quantile estimates |
| Quantile regression | Fits a supported direct regressor for each requested quantile |
| Bootstrap | Simulates future values with errors drawn from fitted residuals |
| Conformal calibration | Uses errors from earlier validation periods |

For a recursive model, simulated errors can change later lag features.
For a differenced target, restoring the original level accumulates predicted
changes. Both cases make the order of predictions matter.

## Calibration pools

Conformal calibration groups validation errors by model and forecast step.
Dividing errors by the series scale lets large and small series contribute
to the same group. The [calibration state](../reference/schemas.md#fitted-state)
contains the errors and normalized scores.

The distribution method uses each signed score and its reflection around
zero. The error method uses absolute scores to estimate the distance
between the point prediction and each endpoint.

The 10th and 90th percentiles require at least 10 validation errors for
each group and step. Four travel purposes and four folds supply 16 errors
per step. Grouping by travel purpose leaves only four errors in each
group. More folds or more series can increase the sample size. With
`transfer=True`, an unseen group can use the pooled scores.

## Coverage on new data

Coverage measures the fraction of observations inside an interval. In the
[tourism example](../tutorials/intervals.ipynb), 13 of the 16 observations
fall inside the calibrated intervals. One additional miss would reduce
coverage from 81.25% to 75%.

A wider interval can increase coverage at the expense of precision.
[Compare the Winkler score and pinball loss](../how-to/scores.ipynb)
to assess interval width and the individual quantiles.
