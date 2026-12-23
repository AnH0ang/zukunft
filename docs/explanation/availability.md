# Column availability

A timestamp identifies when an observation applies. The column's **role**
determines when a forecast can use it. A store might publish Friday's
price on Wednesday and report Friday's sales after closing.

## How a cutoff affects each role

Suppose you forecast on Wednesday. The store sets prices two days ahead,
but meter readings arrive one day late. The price has a **lead** of two
days. The meter reading has a **delay** of one day.

| Column and role | Tuesday | Wednesday | Thursday | Friday | Saturday |
| --- | --- | --- | --- | --- | --- |
| Store region (`static`) | Visible | Visible | Visible | Visible | Visible |
| Planned price (`known`) | Visible | Visible | Visible | Visible | Hidden |
| Sales (`target`) | Visible | Visible | Hidden | Hidden | Hidden |
| Meter reading (`observed`) | Visible | Hidden | Hidden | Hidden | Hidden |

[`Panel.as_of`](../reference/api/zukunft.md#zukunft.Panel.as_of) keeps the
rows and replaces unavailable values with nulls. A null sales value on
Tuesday indicates missing history. A null on Friday is an outcome you
want to predict.

A known column without a lead stays available for the entire horizon.
If a value is missing inside the declared lead, the
[missing-value report](../reference/schemas.md#planning-and-data-quality)
identifies its column and date. The [lead and delay guide](../how-to/availability.ipynb)
shows how to read the report.

## Why a lag can read an older value

Friday is two steps after Wednesday. A lag of one day would usually refer
to Thursday. Thursday's sales are still unknown when you make the forecast.
A direct model uses Wednesday's sales instead.

| Requested input for Friday | Value the model can read | Distance from Friday |
| --- | --- | --- |
| Sales at lag 1 | Wednesday's sales | 2 days |
| Sales at lag 7 | Last Friday's sales | 7 days |
| Meter reading at lag 1 | Tuesday's reading | 3 days |

For a direct forecast, the effective lag is the larger of the requested lag
and the forecast step plus the reporting delay. A block of forecast steps
uses its last step. A rolling mean starts with the shifted values, so the
same limit applies to the whole window.

A recursive model can use predicted sales for Thursday to forecast Friday.
If the model also needs future meter readings, you must specify how to
handle that observed column. See [lag and calendar features](../how-to/features.ipynb)
for an example of inspecting the training rows.

## When series end on different dates

If one store reports late, a shared cutoff leaves a gap at the end of
that store's history. A series-specific cutoff starts each forecast after
the last available target for that series. A common date makes sense when
you need every forecast to cover the same calendar days.
