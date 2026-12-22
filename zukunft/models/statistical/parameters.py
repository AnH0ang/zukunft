"""Validation and duration conversion shared by statistical specifications."""

from __future__ import annotations

from collections.abc import Sequence

from attrs import Attribute

from zukunft.panel import Length, parse_duration, steps

type Lengths = Length | tuple[Length, ...]
type Durations = dict[str, int | tuple[int, ...]]


def normalize_lengths(value: Length | Sequence[Length]) -> Lengths:
    """Freeze explicit periods while retaining scalar orders and durations."""
    return value if isinstance(value, (str, int)) else tuple(value)


def period_size(value: Length) -> int:
    """Check a period's syntax before the panel frequency is known."""
    return parse_duration(value)[0] if isinstance(value, str) else steps(value, "1i")


def resolve_lengths(value: Lengths, freq: str) -> int | tuple[int, ...]:
    """Convert an order or a set of explicit durations to panel steps."""
    if isinstance(value, tuple):
        return tuple(steps(period, freq) for period in value)
    return steps(value, freq)


def positive_integer[T: Length](_: object, attribute: Attribute[T], value: int) -> None:
    """Require a positive integer order or count, excluding booleans."""
    if type(value) is not int or value < 1:
        raise ValueError(f"{attribute.name} requires a positive integer")


def smoothing_weight[T: float | None](
    _: object, attribute: Attribute[T], value: float | None
) -> None:
    """Keep specified smoothing weights in the closed unit interval."""
    if value is not None and not 0 <= value <= 1:
        raise ValueError(f"{attribute.name} must be between 0 and 1")
