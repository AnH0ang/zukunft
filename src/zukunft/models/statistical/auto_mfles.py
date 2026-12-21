"""Choose the boosting configuration on a temporal validation window."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .mfles import MFLES


@dataclass(frozen=True)
class AutoMFLES(MFLES):
    """Choose the boosting configuration on a temporal validation window.

    Parameters
    ----------
    max_rounds
        Maximum number of boosting rounds.
    test_size
        Number of observations per validation window in the automatic search.
    season
        One period or a list of distinct periods, in steps or durations.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    AutoMFLES
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.AutoMFLES(season=[7, 30])
    """

    test_size: int = 6

    def __post_init__(self) -> None:
        """Check the validation horizon."""
        super().__post_init__()
        if type(self.test_size) is not int or self.test_size < 1:
            raise ValueError("test_size requires a positive integer")

    def settings(self) -> dict[str, Any]:
        """Use the holdout length as the kernel’s validation horizon."""
        args = super().settings()
        args["horizon"] = args.pop("test_size")
        return args
