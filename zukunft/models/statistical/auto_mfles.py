"""Choose the boosting configuration on a temporal validation window."""

from __future__ import annotations

from attrs import field, frozen

from .kernels import Settings
from .mfles import MFLES
from .parameters import positive_integer


@frozen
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

    test_size: int = field(default=6, validator=positive_integer)

    def settings(self) -> Settings:
        """Use the holdout length as the kernel’s validation horizon."""
        args = super().settings()
        args["horizon"] = args.pop("test_size")
        return args
