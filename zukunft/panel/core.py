"""A lazy panel and the data available at each forecast origin."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, TypedDict, Unpack

import polars as pl
from attrs import evolve, field, frozen

from . import grid, validation
from .frequency import (
    Cutoff,
    Length,
    check_frequency,
    frequency_family,
    offset,
    parse_duration,
    step_distance,
)
from .roles import Names, Roles, check_columns, resolve_names, resolve_offsets

if TYPE_CHECKING:
    from zukunft.features import Feature
    from zukunft.hierarchy import Aggregation, Hierarchy


class PanelChanges(TypedDict, total=False):
    """Fields accepted by Panel.replace."""

    frame: pl.LazyFrame | pl.DataFrame
    keys: Names
    time: str
    freq: str
    target: str
    static: Names | None
    known: Names | None
    observed: Names | None
    weight: str | None
    lead: Mapping[str, Length] | None
    delay: Mapping[str, Length] | None
    cutoff: Cutoff
    _hierarchy: Hierarchy | None
    _omitted: tuple[str, ...]


@frozen(init=False, slots=False)
class Panel:
    """Declare one regularly spaced target for each combination of keys.

    Parameters
    ----------
    frame
        A long Polars frame with time, target and covariate columns.
    keys
        Columns that jointly identify a series.
    time
        Timestamp or integer index column.
    freq
        Polars interval between rows, such as '1d' or '1i'.
    target
        Single numeric column to forecast.
    static
        Names or selector for fixed series attributes.
    known
        Names or selector for covariates supplied in advance.
    observed
        Names or selector for covariates measured historically.
    lead
        Number of future steps available for each limited known column.
    delay
        Number of steps before each delayed observation becomes available.
    weight
        Optional sample weight column.
    cutoff
        Forecast origin, 'series', 'latest' or None for a common last target.

    Returns
    -------
    Panel
        Immutable metadata and a lazy query.

    Examples
    --------
    >>> data = pl.DataFrame({"id": [1, 1], "t": [1, 2], "y": [2, 4]})
    >>> p = Panel(data, keys="id", time="t", freq="1i", target="y")
    >>> p.as_of(1).frame.collect()["y"].to_list()
    [2, None]
    """

    frame: pl.LazyFrame = field(eq=id)
    keys: tuple[str, ...]
    time: str
    freq: str
    target: str
    static: tuple[str, ...]
    known: tuple[str, ...]
    observed: tuple[str, ...]
    weight: str | None
    lead: Mapping[str, int]
    delay: Mapping[str, int]
    cutoff: Cutoff
    _hierarchy: Hierarchy | None = field(default=None, repr=False, alias="_hierarchy")
    _omitted: tuple[str, ...] = field(default=(), repr=False, alias="_omitted")
    _masked: pl.LazyFrame | None = field(default=None, init=False, repr=False, eq=False)
    _starts: pl.DataFrame | None = field(default=None, init=False, repr=False, eq=False)
    _eager_height: int | None = field(default=None, init=False, repr=False, eq=False)

    def __init__(
        self,
        frame: pl.LazyFrame | pl.DataFrame,
        *,
        keys: Names,
        time: str,
        freq: str,
        target: str,
        static: Names | None = (),
        known: Names | None = (),
        observed: Names | None = (),
        weight: str | None = None,
        lead: Mapping[str, Length] | None = None,
        delay: Mapping[str, Length] | None = None,
        cutoff: Cutoff = None,
        _hierarchy: Hierarchy | None = None,
        _omitted: tuple[str, ...] = (),
    ) -> None:
        if not isinstance(frame, (pl.LazyFrame, pl.DataFrame)):
            raise TypeError("Panel requires a Polars DataFrame or LazyFrame.")
        lf = frame.lazy()
        schema = lf.collect_schema()
        keys = resolve_names(schema, keys)
        static = resolve_names(schema, static)
        known = resolve_names(schema, known)
        observed = resolve_names(schema, observed)
        roles = Roles(keys, time, target, static, known, observed, weight)
        check_columns(schema, roles, hierarchical=_hierarchy is not None)
        check_frequency(freq, schema[time])

        self.__attrs_init__(
            frame=lf,
            keys=keys,
            time=time,
            freq=freq,
            target=target,
            static=static,
            known=known,
            observed=observed,
            weight=weight,
            lead=resolve_offsets("lead", lead, "known", known, freq),
            delay=resolve_offsets("delay", delay, "observed", observed, freq),
            cutoff=cutoff,
            _hierarchy=_hierarchy,
            _omitted=_omitted,
        )
        if isinstance(frame, pl.DataFrame):
            object.__setattr__(self, "_eager_height", frame.height)

    @property
    def roles(self) -> Roles:
        """Return the column names a model can read."""
        return Roles(
            self.keys, self.time, self.target, self.static, self.known, self.observed, self.weight
        )

    @property
    def dtype(self) -> pl.DataType:
        """Return the data type of the time column."""
        return self.frame.collect_schema()[self.time]

    def replace(self, **changes: Unpack[PanelChanges]) -> Panel:
        """Return a variant, resolving any new selectors and checking the schema."""
        return evolve(self, **changes)

    def __getstate__(self) -> dict[str, object]:
        """Keep the public frame and discard the cached execution plan."""
        # A saved panel needs only its public frame, never a second copy of
        # the same data in the input's original row order.
        return {k: v for k, v in vars(self).items() if k not in ("_masked", "_starts")}

    def __setstate__(self, state: dict[str, object]) -> None:
        """Restore a saved panel without its transient execution plans."""
        vars(self).update(_masked=None, _starts=None, **state)

    @property
    def _unsorted(self) -> pl.LazyFrame:
        """Skip the final presentation sort when row order is immaterial."""
        return self._masked if self._masked is not None else self.frame

    @property
    def _has_fixed_cutoff(self) -> bool:
        return self.cutoff not in (None, "series", "latest")

    def _last_target(self) -> pl.Expr:
        return pl.col(self.time).filter(pl.col(self.target).is_not_null()).max()

    def cutoffs(self) -> pl.LazyFrame:
        """Resolve the last training timestamp for each series."""
        if self._has_fixed_cutoff:
            cuts = (
                self._unsorted.select(self.keys)
                .unique()
                .with_columns(pl.lit(self.cutoff).cast(self.dtype).alias("cutoff"))
            )
        else:
            cuts = self.frame.group_by(self.keys).agg(self._last_target().alias("cutoff"))
            if self.cutoff == "latest":
                cuts = cuts.with_columns(pl.col("cutoff").max())
        return cuts.sort(self.keys)

    def with_cutoff(self, frame: pl.LazyFrame | None = None) -> pl.LazyFrame:
        """Attach each series cutoff to its rows."""
        if self._has_fixed_cutoff:
            cut = pl.lit(self.cutoff).cast(self.dtype)
        else:
            last = self._last_target()
            cut = last if self.cutoff == "latest" else last.over(self.keys)
        return (self.frame if frame is None else frame).with_columns(cut.alias("cutoff"))

    def indexed(self, *, sort: bool = True) -> pl.LazyFrame:
        """Index observations relative to the cutoff, starting the forecast at step one."""
        index = step_distance(pl.col("cutoff"), pl.col(self.time), self.freq, self.dtype)
        source = self.frame if sort else self._unsorted
        frame = self.with_cutoff(source).with_columns(index.alias("__step"))
        # as_of already sorted its public plan. Neither appended column
        # changes row order, and any frame replacement invalidates _masked.
        return frame if not sort or self._masked is not None else frame.sort(*self.keys, self.time)

    def as_of(self, cutoff: Cutoff) -> Panel:
        """Mask each time-dependent role beyond its availability boundary."""
        if self._masked is not None and (cutoff is None or cutoff == self.cutoff):
            return self
        panel = self if cutoff is None else self.replace(cutoff=cutoff)
        limits = {
            self.target: 0,
            **{name: -self.delay.get(name, 0) for name in self.observed},
            **self.lead,
        }
        if self.weight:
            limits[self.weight] = 0
        calendar = frequency_family(parse_duration(self.freq)[1]) == "months"

        def available(n: int) -> pl.Expr:
            if calendar and n:
                # February can be shorter than the month on either side.
                return (
                    step_distance(pl.col("cutoff"), pl.col(self.time), self.freq, self.dtype) <= n
                )
            return pl.col(self.time) <= offset(pl.col("cutoff"), n, self.freq)

        frame = (
            panel.with_cutoff()
            .with_columns(
                pl.when(available(n)).then(pl.col(name)).alias(name) for name, n in limits.items()
            )
            .drop("cutoff")
        )
        result = panel.replace(frame=frame.sort(*self.keys, self.time))
        # Retain the same plan before the final presentation sort. A replace()
        # automatically invalidates it, including when a new frame has fresh
        # observations beyond the same cutoff.
        object.__setattr__(result, "_masked", frame)
        return result

    def future(self, h: Length) -> pl.LazyFrame:
        """Build the key and time grid for the requested forecast horizon."""
        return grid.future_grid(self, h)

    def history_grid(self) -> pl.LazyFrame:
        """Build a complete time grid from each series start through its cutoff."""
        return grid.history_grid(self)

    def extend(self, h: Length) -> Panel:
        """Add missing future rows through horizon h, copying static attributes."""
        return grid.add_rows(self, self.future(h), future=True)

    def aggregate(
        self,
        hier: Hierarchy,
        method: Aggregation = "sum",
        covariates: Mapping[str, Aggregation] | None = None,
    ) -> Panel:
        """Add aggregate series at each hierarchy level."""
        return hier.aggregate_panel(self, method=method, covariates=covariates)

    def featurize(self, features: Sequence[Feature], step: Length = 1) -> pl.LazyFrame:
        """Build the role-safe feature frame with lags clamped at step."""
        from zukunft.features import featurize

        return featurize(self, features, step=step)

    def validate(self) -> pl.DataFrame:
        """Report grid, coverage and static attribute problems by series."""
        return validation.validate(self)

    def expanding_starts(self, last: Cutoff) -> pl.DataFrame | None:
        """Find common series starts that can be reused across expanding folds."""
        return validation.expanding_starts(self, last)

    def fold(self, cutoff: Cutoff, starts: pl.DataFrame | None) -> Panel:
        """Create an as-of panel with optional precomputed starts for validation."""
        train = self.as_of(cutoff)
        if starts is not None:
            object.__setattr__(train, "_starts", starts)
        return train

    def profile(self) -> pl.DataFrame:
        """Summarize non-null length, zero share, demand interval and squared CV."""
        y = pl.col(self.target).cast(pl.Float64)
        demand = y.filter(y != 0)
        return (
            self.with_cutoff()
            .filter(pl.col(self.time) <= pl.col("cutoff"))
            .group_by(self.keys)
            .agg(
                y.count().alias("length"),
                (y == 0).mean().alias("zero_share"),
                pl.when(demand.count() > 0).then(y.count() / demand.count()).alias("adi"),
                pl.when(demand.mean() != 0)
                .then((demand.std() / demand.mean()).pow(2))
                .alias("cv2"),
            )
            .sort(self.keys)
            .collect()
        )
