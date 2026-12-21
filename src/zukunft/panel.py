"""Role declarations, regular time grids and the availability boundary."""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping, Sequence
from datetime import date, datetime
from typing import TYPE_CHECKING, TypedDict, Unpack

import polars as pl
import polars.selectors as cs
from attrs import evolve, field, frozen

if TYPE_CHECKING:
    from .features import Feature
    from .hierarchy import Aggregation, Hierarchy

__all__ = ["Panel", "Roles"]

Names = str | Sequence[str] | cs.Selector
Length = int | str
Cutoff = int | date | datetime | str | None
_RESERVED = frozenset("model cutoff step pred actual fold sample scenario level".split())
_UNITS = {
    "ns": 1,
    "us": 1_000,
    "ms": 1_000_000,
    "s": 10**9,
    "m": 60 * 10**9,
    "h": 3600 * 10**9,
    "d": 86400 * 10**9,
    "w": 604800 * 10**9,
    "mo": 1,
    "q": 3,
    "y": 12,
    "i": 1,
}


def parse_duration(freq: str) -> tuple[int, str]:
    match = re.fullmatch(r"([1-9]\d*)(ns|us|ms|s|m|h|d|w|mo|q|y|i)", freq)
    if not match:
        raise ValueError(
            f"Invalid frequency {freq!r}. Use a positive Polars interval such as '1d' or '1i'."
        )
    return int(match[1]), match[2]


def frequency_family(unit: str) -> str:
    if unit == "i":
        return "index"
    return "months" if unit in ("mo", "q", "y") else "time"


def steps(value: Length, freq: str) -> int:
    """Resolve a nonnegative length to an exact number of panel steps."""
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    if isinstance(value, str):
        n, u = parse_duration(value)
        f, v = parse_duration(freq)
        count, rem = divmod(n * _UNITS[u], f * _UNITS[v])
        if frequency_family(u) == frequency_family(v) and not rem:
            return count
    raise ValueError(f"Length {value!r} must be a nonnegative whole number of steps of {freq}.")


def offset(expr: pl.Expr, n: int, freq: str) -> pl.Expr:
    """Move a time expression by a signed number of steps."""
    size, unit = parse_duration(freq)
    if not n:
        return expr
    if unit == "i":
        return expr + size * n
    return expr.dt.offset_by(f"{size * n}{unit}")


def step_distance(start: pl.Expr, end: pl.Expr, freq: str, dtype: pl.DataType) -> pl.Expr:
    size, unit = parse_duration(freq)
    if unit == "i":
        distance = end.cast(pl.Int64) - start.cast(pl.Int64)
        return distance if size == 1 else distance // size
    if frequency_family(unit) == "months":
        months = (end.dt.year() - start.dt.year()) * 12 + end.dt.month() - start.dt.month()
        return months.cast(pl.Int64) // (size * _UNITS[unit])
    if unit in ("w", "d"):
        if dtype != pl.Date:
            end, start = end.dt.date(), start.dt.date()
        return (end - start).dt.total_days() // (size * (7 if unit == "w" else 1))
    return (end - start).dt.total_nanoseconds() // (size * _UNITS[unit])


def resolve_names(schema: pl.Schema, names: Names | None) -> tuple[str, ...]:
    if names is None:
        return ()
    if isinstance(names, str):
        return (names,)
    if isinstance(names, cs.Selector):
        return tuple(cs.expand_selector(schema, names))
    return tuple(names)


def reserved_names(name: str) -> bool:
    return name in _RESERVED or bool(
        re.search(r"_lag\d+$", name) or re.fullmatch(r"q\d+(?:\.\d+)?", name)
    )


@frozen(eq=False)
class Offsets(Mapping[str, int]):
    """Immutable offsets that also survive pickle serialization."""

    pairs: tuple[tuple[str, int], ...]

    def __iter__(self) -> Iterator[str]:
        return (name for name, _ in self.pairs)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, key: str) -> int:
        for name, value in self.pairs:
            if key == name:
                return value
        raise KeyError(key)


@frozen
class Roles:
    """Column roles after selector resolution.

    Parameters
    ----------
    keys
        Columns that jointly identify a series.
    time
        Timestamp column name.
    target
        Single numeric column to forecast.
    static
        Fixed attributes of each series.
    known
        Covariates supplied in advance.
    observed
        Covariates measured historically.
    weight
        Optional column of sample weights.

    Returns
    -------
    Roles
        A description of the columns in a panel or batch.

    Examples
    --------
    >>> Roles(("store",), "day", "sales").target
    'sales'
    """

    keys: tuple[str, ...]
    time: str
    target: str
    static: tuple[str, ...] = ()
    known: tuple[str, ...] = ()
    observed: tuple[str, ...] = ()
    weight: str | None = None


class PanelChanges(TypedDict, total=False):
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
        if not keys:
            raise ValueError("Panel needs at least one key column.")
        occupied = [time, target, *keys, *static, *known, *observed]
        if weight is not None:
            occupied.append(weight)
        for name in occupied:
            if not isinstance(name, str) or name not in schema:
                raise ValueError(
                    f"Panel column {name!r} is missing. Declare an existing column name."
                )
            if occupied.count(name) > 1:
                raise ValueError(f"Panel column {name!r} has duplicate roles. Assign it only once.")
        for name in schema:
            if reserved_names(name) and not (name == "level" and _hierarchy is not None):
                raise ValueError(
                    f"Panel column {name!r} is reserved. Rename it before constructing the panel."
                )
        for name in (target, weight):
            if name is not None and not (schema[name].is_numeric() or schema[name] == pl.Null):
                raise ValueError(f"Panel column {name!r} must be numeric.")
        unit = parse_duration(freq)[1]
        dtype = schema[time]
        if dtype.is_integer():
            if unit != "i":
                raise ValueError("Integer panel time requires a frequency such as '1i'.")
        elif dtype == pl.Date or isinstance(dtype, pl.Datetime):
            if unit == "i" or (dtype == pl.Date and unit not in {"d", "w", "mo", "q", "y"}):
                raise ValueError(f"Panel frequency {freq!r} is incompatible with {dtype}.")
        else:
            raise ValueError("Panel time must be a Date, Datetime or integer column.")

        def offsets(
            opt: str, mapping: Mapping[str, Length] | None, role: str, columns: tuple[str, ...]
        ) -> Offsets:
            pairs = []
            for name, value in (mapping or {}).items():
                if name not in columns:
                    raise ValueError(f"Panel {opt} for {name!r} requires a {role} column.")
                pairs.append((name, steps(value, freq)))
            return Offsets(tuple(pairs))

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
            lead=offsets("lead", lead, "known", known),
            delay=offsets("delay", delay, "observed", observed),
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

    def cutoffs(self) -> pl.LazyFrame:
        """Resolve the last training timestamp for each series."""
        time = pl.col(self.time)
        if self.cutoff in (None, "series", "latest"):
            last = time.filter(pl.col(self.target).is_not_null()).max().alias("cutoff")
            cuts = self.frame.group_by(self.keys).agg(last)
            if self.cutoff == "latest":
                cuts = cuts.with_columns(pl.col("cutoff").max())
        else:
            source = self._masked if self._masked is not None else self.frame
            cuts = (
                source.select(self.keys)
                .unique()
                .with_columns(pl.lit(self.cutoff).cast(self.dtype).alias("cutoff"))
            )
        return cuts.sort(self.keys)

    def with_cutoff(self, frame: pl.LazyFrame | None = None) -> pl.LazyFrame:
        """Attach each series cutoff to its rows."""
        if self.cutoff in (None, "series", "latest"):
            last = pl.col(self.time).filter(pl.col(self.target).is_not_null()).max()
            cut = last if self.cutoff == "latest" else last.over(self.keys)
        else:
            cut = pl.lit(self.cutoff).cast(self.dtype)
        return (self.frame if frame is None else frame).with_columns(cut.alias("cutoff"))

    def indexed(self, *, sort: bool = True) -> pl.LazyFrame:
        """Index observations relative to the cutoff, starting the forecast at step one."""
        index = step_distance(pl.col("cutoff"), pl.col(self.time), self.freq, self.dtype)
        source = self._masked if not sort else self.frame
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

    def _grid(self, frame: pl.LazyFrame, start: pl.Expr, end: pl.Expr) -> pl.LazyFrame:
        dtype = self.dtype
        if dtype.is_integer():
            grid = pl.int_ranges(
                start.cast(pl.Int64), end.cast(pl.Int64) + 1, parse_duration(self.freq)[0]
            )
        elif dtype == pl.Date:
            grid = pl.date_ranges(start, end, self.freq)
        else:
            assert isinstance(dtype, pl.Datetime)
            grid = pl.datetime_ranges(
                start, end, self.freq, time_unit=dtype.time_unit, time_zone=dtype.time_zone
            )
        return (
            frame.with_columns(grid.alias(self.time))
            .explode(self.time)
            .with_columns(pl.col(self.time).cast(dtype))
        )

    def future(self, h: Length) -> pl.LazyFrame:
        """Build the key and time grid for the requested forecast horizon."""
        n = steps(h, self.freq)
        cut = pl.col("cutoff")
        size, unit = parse_duration(self.freq)
        if frequency_family(unit) == "months":
            # Use the series' original day as the anchor. Offsetting a February
            # cutoff directly would shift a January 31 series onto March 28.
            origin = pl.col("_zk_origin")
            delta = step_distance(origin, cut, self.freq, self.dtype) + pl.col("step")
            period = pl.concat_str(delta * size, pl.lit(unit))
            return (
                self.with_cutoff()
                .group_by(self.keys)
                .agg(pl.col(self.time).min().alias("_zk_origin"), cut.first())
                .with_columns(pl.int_ranges(1, n + 1, dtype=pl.UInt32).alias("step"))
                .explode("step")
                .select(*self.keys, origin.dt.offset_by(period).alias(self.time), cut, "step")
                .sort(*self.keys, self.time)
            )
        return (
            self._grid(self.cutoffs(), cut, offset(cut, n, self.freq))
            .filter(pl.col(self.time) > cut)
            .with_columns(
                pl.col(self.time).cum_count().over(self.keys, order_by=self.time).alias("step")
            )
            .sort(*self.keys, self.time)
        )

    def history_grid(self) -> pl.LazyFrame:
        """Build a complete time grid from each series start through its cutoff."""
        limits = (
            self.with_cutoff()
            .group_by(self.keys)
            .agg(pl.col(self.time).min().alias("_zk_start"), pl.col("cutoff").first())
        )
        return self._grid(limits, pl.col("_zk_start"), pl.col("cutoff")).select(
            *self.keys, self.time
        )

    def _add_rows(self, grid: pl.LazyFrame, *, future: bool = False) -> Panel:
        index = [*self.keys, self.time]
        existing = self._masked if self._masked is not None else self.frame
        if future and self.cutoff not in (None, "series", "latest"):
            # A future grid cannot intersect the training history. Keep
            # historical rows out of the membership lookup altogether.
            existing = existing.filter(pl.col(self.time) > pl.lit(self.cutoff).cast(self.dtype))
        new = grid.select(index).join(
            existing.select(index), on=index, how="anti", nulls_equal=True
        )
        if self.static:
            labels = self.frame.group_by(self.keys).agg(
                pl.col(name).sort_by(self.time).drop_nulls().first() for name in self.static
            )
            new = new.join(labels, on=self.keys, how="left", nulls_equal=True)
        return self.replace(frame=pl.concat([self.frame, new], how="diagonal").sort(index))

    def extend(self, h: Length) -> Panel:
        """Add missing future rows through horizon h, copying static attributes."""
        return self._add_rows(self.future(h), future=True)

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
        from .features import featurize

        return featurize(self, features, step=step)

    def validate(self) -> pl.DataFrame:
        """Report grid, coverage and static attribute problems by series."""
        t = pl.col(self.time)
        index = [*self.keys, self.time]
        hist = self.with_cutoff().filter((t <= pl.col("cutoff")).fill_null(True))
        size, unit = parse_duration(self.freq)
        fixed_grid = unit == "i" or (self.dtype == pl.Date and unit in {"w", "d"})
        if (
            fixed_grid
            and size == 1
            and unit != "w"
            and self._masked is not None
            and self.cutoff not in (None, "series", "latest")
            and not self.static
        ):
            quick = self._validate_unit_grid(self._masked)
            if quick is not None:
                return quick
        diagnostics: list[pl.Expr] = []
        if fixed_grid:
            # Count occupied slots without constructing every expected row. A
            # duplicate and an unrelated gap must not cancel each other out.
            width = size * (7 if unit == "w" else 1)
            tick = t.cast(pl.Int64)
            end = pl.col("cutoff").max().cast(pl.Int64)
            expected = (end - tick.min()) // width + 1
            outside = (
                t.filter((tick - tick.min()) % width != 0).n_unique()
                if width > 1
                else pl.lit(0, pl.UInt32)
            )
            diagnostics = [
                expected.alias("_zk_expected"),
                outside.alias("off_grid"),
            ]
        report = hist.group_by(self.keys).agg(
            pl.when(pl.col(self.target).is_not_null()).then(t).max().alias("last_target"),
            pl.col(self.target).filter(t.is_not_null()).count().alias("length"),
            pl.len().alias("_zk_rows"),
            t.n_unique().alias("_zk_unique"),
            pl.any_horizontal(
                [pl.col(s).drop_nulls().n_unique() > 1 for s in self.static] or [pl.lit(False)]
            ).alias("varying_static"),
            t.is_null().any().alias("null_time"),
            *diagnostics,
        )
        distinct = pl.col("_zk_unique")
        report = report.with_columns((pl.col("_zk_rows") - distinct).alias("duplicates"))
        if fixed_grid:
            occupied = distinct - pl.col("null_time").cast(pl.UInt32) - pl.col("off_grid")
            report = report.with_columns(
                (pl.col("_zk_expected") - occupied).cast(pl.UInt32).alias("gaps"),
            )
        else:
            actual = hist.select(index).drop_nulls(self.time).unique()
            grid = self.history_grid().drop_nulls(self.time)
            for left, right, name in ((grid, actual, "gaps"), (actual, grid, "off_grid")):
                counts = (
                    left.join(right, how="anti", on=index, nulls_equal=True)
                    .group_by(self.keys)
                    .len(name=name)
                )
                report = report.join(counts, on=self.keys, how="left", nulls_equal=True)
        last = pl.col("last_target")
        return (
            report.select(
                *self.keys,
                last,
                "length",
                "duplicates",
                "varying_static",
                "null_time",
                pl.col("gaps", "off_grid").fill_null(0),
                (pl.col("length") < 2).alias("short"),
                (last < last.max()).fill_null(True).alias("lagging"),
            )
            .sort(self.keys)
            .collect()
        )

    def _unit_spans(self, frame: pl.LazyFrame) -> pl.DataFrame:
        # On contiguous input the difference between timestamp and row number
        # is constant per series. This proves uniqueness without hashing every
        # timestamp. Interleaved keys or gaps may break the condition, in
        # which case validate() counts distinct slots in the general plan.
        t = pl.col(self.time)
        y = pl.col(self.target)
        cutoff = pl.lit(self.cutoff).cast(self.dtype)
        delta = pl.col("_zk_delta")
        return (
            frame.filter((t <= cutoff).fill_null(True))
            .select(*self.keys, self.time, self.target)
            .with_columns((t.cast(pl.Int64) - pl.int_range(pl.len())).alias("_zk_delta"))
            .group_by(self.keys)
            .agg(
                pl.when(y.is_not_null()).then(t).max().alias("last_target"),
                y.count().alias("length"),
                t.min().cast(pl.Int64).alias("_start"),
                pl.len().alias("_rows"),
                (t.is_null().any() | (delta.max() != delta.min())).alias("_uncertain"),
            )
            .collect()
        )

    def expanding_starts(self, last: Cutoff) -> pl.DataFrame | None:
        """Find common series starts that can be reused across expanding folds."""
        # A complete, immutable unit grid stays complete at every earlier
        # cutoff. Verify its timestamps and null counts once. Keep only the
        # start times, never target values or full-history statistics.
        if (
            self._eager_height is None
            or self.static
            or not (self.freq == "1i" or (self.freq == "1d" and self.dtype == pl.Date))
        ):
            return None
        spans = self.replace(cutoff=last)._unit_spans(self.frame)
        end = pl.lit(last).cast(self.dtype).cast(pl.Int64)
        incomplete = (
            pl.col("_uncertain")
            | (pl.col("length") != pl.col("_rows"))
            | (pl.col("_rows") != end - pl.col("_start") + 1)
        )
        if spans.select(incomplete.any()).item():
            return None
        return spans.select(*self.keys, "_start")

    def fold(self, cutoff: Cutoff, starts: pl.DataFrame | None) -> Panel:
        """Create an as-of panel with optional precomputed starts for validation."""
        train = self.as_of(cutoff)
        if starts is not None:
            object.__setattr__(train, "_starts", starts)
        return train

    def _validate_unit_grid(self, frame: pl.LazyFrame) -> pl.DataFrame | None:
        cutoff = pl.lit(self.cutoff).cast(self.dtype)
        if self._starts is None:
            observed = self._unit_spans(frame)
            if observed["_uncertain"].any():
                return None
        else:
            end = cutoff.cast(pl.Int64)
            count = (end - pl.col("_start") + 1).cast(pl.UInt32)
            observed = self._starts.filter(pl.col("_start") <= end).with_columns(
                cutoff.alias("last_target"), count.alias("length"), count.alias("_rows")
            )
        last = pl.col("last_target")
        return observed.select(
            *self.keys,
            last,
            "length",
            pl.lit(0, pl.UInt32).alias("duplicates"),
            pl.lit(False).alias("varying_static"),
            pl.lit(False).alias("null_time"),
            (cutoff.cast(pl.Int64) - pl.col("_start") + 1 - pl.col("_rows"))
            .cast(pl.UInt32)
            .alias("gaps"),
            pl.lit(0, pl.UInt32).alias("off_grid"),
            (pl.col("length") < 2).alias("short"),
            (last < last.max()).fill_null(True).alias("lagging"),
        ).sort(self.keys)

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
