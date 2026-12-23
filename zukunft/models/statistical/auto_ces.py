"""Select a complex exponential smoother for the observed series."""

from __future__ import annotations

from attrs import field, frozen, validators

from .base import Statistical


@frozen
class AutoCES(Statistical):
    """Select a complex exponential smoother for the observed series.

    Each forecast error updates the real and imaginary parts of a complex
    state. The real part predicts the level, and the imaginary part influences
    how the level evolves. By default, the model compares the available
    seasonal and nonseasonal forms using the corrected Akaike information
    criterion (AICc).

    Parameters
    ----------
    model
        Choose ``"Z"`` to select by AICc, ``"N"`` for no seasonality, or
        ``"S"``, ``"P"`` or ``"F"`` for simple, partial or full seasonality.
        A seasonal fit needs at least two cycles.
    season
        Cycle length in steps or a duration that divides into whole steps.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    AutoCES
        An immutable model specification for a Forecaster.

    References
    ----------
    [Ivan Svetunkov et al. (2022). "Complex exponential
    smoothing"](https://doi.org/10.1002/nav.22074).
    """

    model: str = field(default="Z", validator=validators.in_(("Z", "N", "S", "P", "F")))

    _components = True

    def __attrs_post_init__(self) -> None:
        """Check that a seasonal model has a period."""
        if self.model in ("S", "P", "F") and self.season == 1:
            raise ValueError("seasonal AutoCES requires season > 1")
