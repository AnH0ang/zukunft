# What a forecast can know

A forecast uses a specific view of a series. A retailer can know next
week’s prices today, receive the meter reading a day late and learn actual
sales only after the day ends. Those columns share the same timestamp.
Their **roles** determine which values a forecast can read.

## The cutoff belongs to the data

Consider a daily panel with a cutoff on Wednesday. Its price list is
available two days ahead and the meter has a one-day reporting delay.

| Column | Tuesday | Wednesday | Thursday | Friday | Saturday |
| --- | --- | --- | --- | --- | --- |
| Store region, static | Visible | Visible | Visible | Visible | Visible |
| Planned price, known with lead two | Visible | Visible | Visible | Visible | Masked |
| Sales, target | Visible | Visible | Masked | Masked | Masked |
| Meter reading, observed with delay one | Visible | Masked | Masked | Masked | Masked |

[Panel.as_of](../reference/api/zukunft.md#zukunft.Panel.as_of) masks unavailable
values while retaining the rows. A null target before the cutoff is missing
history. A null target after it is a value to forecast. A known column
without a lead remains available throughout the horizon. Missing values
inside its declared range appear in the [missing-value report](../reference/schemas.md#planning-and-data-quality).

The distinction matters when stores report at different times. With a
series-specific cutoff each forecast starts after its store’s last target.
A common latest cutoff leaves gaps for late stores. An explicit timestamp
also gives every store the same decision date. A backtest recreates the
information available at each decision date before preprocessing or fitting.

## Why the freshest lag moves

Friday is two steps after Wednesday. The sales value one day before Friday
would be Thursday’s sales, which the store has yet to report. A direct
forecast for Friday therefore reads Wednesday’s sales for lag one. Lag
seven still refers to last Friday.

| Requested Friday feature | Effective lag | Value read |
| --- | --- | --- |
| Sales lag one | Two | Wednesday |
| Sales lag seven | Seven | Previous Friday |
| Meter lag one | Three | Tuesday |

A direct forecast uses the larger of the requested lag and the forecast
step plus the reporting delay. A block uses its last step. A recursive
forecast can feed predicted sales into later lags. An observed column has
no predicted value, so a recursive model needs an explicit hold policy
for such inputs.

A rolling mean built on a lag uses the already shifted column. A trailing
window ends at the feature row, a history reduction summarizes the training
part of one series, and a cross-series reduction combines values at a
common timestamp. The scope determines which rows can influence the result.

The [lead and delay example](../how-to/availability.ipynb) shows the masked
rows. The [feature guide](../how-to/features.ipynb) compares the scopes on
one panel.
