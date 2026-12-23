"""Choose the boosting configuration on a temporal validation window."""

from __future__ import annotations

from attrs import field, frozen

from .kernels import Settings
from .mfles import MFLES
from .parameters import positive_integer


@frozen
class AutoMFLES(MFLES):
    """Choose the boosting configuration on a temporal validation window.

    Each candidate fits trend, optional Fourier terms and smoothers to
    successive residuals. AutoMFLES selects the configuration with the
    lowest symmetric mean absolute percentage error on up to two holdout
    windows. It then refits that configuration on the full history.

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

    References
    ----------
    [Tyler Blume (2024). "MFLES"](https://github.com/tblume1992/MFLES).

    [Nixtla. "MFLES"](https://nixtlaverse.nixtla.io/statsforecast/docs/models/mfles.html).
    """

    test_size: int = field(default=6, validator=positive_integer)

    def settings(self) -> Settings:
        """Use the holdout length as the kernel’s validation horizon."""
        args = super().settings()
        args["horizon"] = args.pop("test_size")
        return args
