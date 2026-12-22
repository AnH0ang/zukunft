import polars as pl
import pytest

from zukunft import Panel


@pytest.fixture
def linear_panel():
    """Two series in reverse order with slopes one and two."""
    frame = pl.DataFrame(
        {
            "id": ["a"] * 6 + ["b"] * 6,
            "t": list(range(6)) * 2,
            "y": [1, 2, 3, 4, 5, 6, 2, 4, 6, 8, 10, 12],
            "x": range(12, 24),
            "group": ["A"] * 6 + ["B"] * 6,
        }
    )
    return Panel(
        frame.reverse(), keys="id", time="t", freq="1i", target="y", known="x", static="group"
    )
