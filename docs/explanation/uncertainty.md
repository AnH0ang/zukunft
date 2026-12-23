# Prediction intervals and sample paths

An airline needs a monthly staffing plan and an estimate of total annual
traffic. Both depend on future passenger counts, but the annual estimate
also depends on how busy months occur together.

## Prediction intervals describe one period

A central 80% interval spans the 10th and 90th percentiles. In the
[airline example](../tutorials/intervals.ipynb), the January forecast is
about 410,000 passengers. The model puts the interval between 388,000 and
431,000. The actual count of 417,000 falls inside it.

**Coverage** measures the fraction of observations that fall within their
intervals. Each of the 12 months contributes one observation. An 80%
interval for each month gives no guarantee that all 12 months will fall
inside their intervals together.

Wide intervals can cover more observations while giving a planner less
useful information. The [Winkler score](../reference/api/metrics.md#zukunft.metrics.winkler)
accounts for width and penalizes observations beyond either endpoint.

## Sample paths describe a sequence

A **sample path** represents one possible year. The 12 rows with the same
series, model, and `sample` belong together. To estimate an annual range,
sum the monthly counts within each path. Then take the 10th and 90th
percentiles of those sums.

Adding the monthly 90th percentiles assumes that high values line up
across months. The busiest July and the busiest August can occur in
different simulated years. The same issue arises when you combine stores
into a regional total.

## Sources of uncertainty

| Method | Where the estimate comes from |
| --- | --- |
| Native intervals | The model's predictive distribution or quantile estimates |
| Quantile regression | A regression model trained to estimate each requested percentile |
| Bootstrap | Repeated forecasts with errors sampled from historical residuals |
| Conformal calibration | Forecast errors from earlier validation periods |

For a recursive model, each simulated outcome affects the next prediction.
For a differenced target, reconstructing a level requires adding earlier
changes. Both cases make the order of the values within a path important.
The [model catalog](../reference/models.md) lists the available methods
for each model.

## How many errors calibration needs

Conformal calibration groups errors by model and forecast step. It scales
errors so that series of different sizes can contribute to one group.
Additional grouping columns divide those errors into smaller sets.

For an 80% central interval, zukunft needs at least 10 errors for each
group and step. With five series and four complete folds, you have 20
errors per step. If you also group by series, you have only four.
Increase the number of folds or combine comparable series.

The default `distribution` method uses signed errors and their reflections
around zero. The `error` method uses absolute errors to estimate an
interval radius. If you set `transfer=True`, a new group can use pooled
errors. An existing group still needs enough observations.

See the [calibration API](../reference/api/uncertainty.md) for the options
and the [fitted state reference](../reference/schemas.md#fitted-state)
for the stored errors.
