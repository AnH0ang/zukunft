"""Panel frequencies, exact step counts and time offsets."""

import re
from datetime import date, datetime

import polars as pl

type Length = int | str
type Cutoff = int | date | datetime | str | None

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
    """Split a positive Polars interval into its multiple and unit."""
    match = re.fullmatch(r"([1-9]\d*)([a-z]+)", freq)
    if not match or match[2] not in _UNITS:
        raise ValueError(
            f"Invalid frequency {freq!r}. Use a positive Polars interval such as '1d' or '1i'."
        )
    return int(match[1]), match[2]


def frequency_family(unit: str) -> str:
    """Identify intervals that share a common scale."""
    if unit == "i":
        return "index"
    return "months" if unit in ("mo", "q", "y") else "time"


def check_frequency(freq: str, dtype: pl.DataType) -> None:
    """Check that the interval can advance the panel's time column."""
    _, unit = parse_duration(freq)
    if dtype.is_integer():
        if unit != "i":
            raise ValueError("Integer panel time requires a frequency such as '1i'.")
        return
    if dtype != pl.Date and not isinstance(dtype, pl.Datetime):
        raise ValueError("Panel time must be a Date, Datetime or integer column.")
    if unit == "i" or (dtype == pl.Date and unit not in {"d", "w", "mo", "q", "y"}):
        raise ValueError(f"Panel frequency {freq!r} is incompatible with {dtype}.")


def steps(value: Length, freq: str) -> int:
    """Resolve a nonnegative length to an exact number of panel steps."""
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    if isinstance(value, str):
        amount, unit = parse_duration(value)
        size, step_unit = parse_duration(freq)
        if frequency_family(unit) == frequency_family(step_unit):
            count, remainder = divmod(amount * _UNITS[unit], size * _UNITS[step_unit])
            if not remainder:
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
    """Count steps between two timestamps using calendar days and months where applicable."""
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
