# Which values can a forecast use?

A timestamp tells you when something happened. It may tell you little
about when you learned the result. A store can set Friday's price on
Wednesday and receive Wednesday's visitor count on Thursday. A backtest
needs to reproduce what the store knew when it made the forecast.

## Column roles

The **cutoff** is the last time the forecast can use the target. Each
other column has a role that determines how far it can extend beyond
the cutoff or how far it falls behind.

Suppose you forecast on Wednesday night. The store sets prices two days
ahead and receives visitor counts one day late.

| Column | Role | Tuesday | Wednesday | Thursday | Friday | Saturday |
| --- | --- | --- | --- | --- | --- | --- |
| Store region | `static` | Available | Available | Available | Available | Available |
| Price | `known`, lead of 2 | Available | Available | Available | Available | Hidden |
| Units sold | `target` | Available | Available | Hidden | Hidden | Hidden |
| Visitors | `observed`, delay of 1 | Available | Hidden | Hidden | Hidden | Hidden |

[`Panel.as_of`](../reference/api/zukunft.md#zukunft.Panel.as_of) keeps
the rows and replaces hidden values with nulls. A null target before the
cutoff means the history is incomplete. A null target after the cutoff
marks a value to predict.

A known column without a lead must have values for the full horizon.
[`Fitted.missing`](../reference/api/zukunft.md#zukunft.Fitted.missing)
reports gaps within the declared lead. For example, a missing Thursday
price appears in the report. Saturday's price falls outside the lead.

## Series that end on different dates

When all series end together, zukunft uses their last target date by
default. If stores report on different dates, choose a cutoff explicitly.

| Setting | Forecast start |
| --- | --- |
| `cutoff="series"` | Each store starts one period after its own last target. |
| `cutoff="latest"` | Every store starts one period after the latest target in the panel. Earlier stores can have gaps in their history. |
| A specific date or index | Every store starts one period after the specified cutoff. Later target values stay hidden. |

## How a lag changes with the forecast step

Friday is two days after the Wednesday cutoff. A one-day lag for Friday
would normally read Thursday's sales. Those sales are still unknown, so a
direct model uses the most recent available value.

| Feature for Friday | Value the model uses | Distance from Friday |
| --- | --- | ---: |
| `zk.lag("units", 1)` | Wednesday's sales | 2 days |
| `zk.lag("units", 7)` | Last Friday's sales | 7 days |
| `zk.lag("visitors", 1)` | Tuesday's visitor count | 3 days |

For a direct forecast, zukunft uses the larger of the requested lag and
the forecast step plus any reporting delay. When one model predicts a
block of steps, the last step sets the limit. A rolling mean over a lag
uses the values after this adjustment.

A recursive model can use its prediction for Thursday when it forecasts
Friday. To reuse an observed input, such as the visitor count, the model
needs a rule for holding the last observation.

[Set leads and delays](../how-to/availability.ipynb) to inspect the store
example, or [compare direct and recursive models](../tutorials/tabular.ipynb)
on monthly airline traffic.
