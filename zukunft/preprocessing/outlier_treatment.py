"""Apply a detector's suggested bounds to the training target."""

from __future__ import annotations

import polars as pl
from attrs import field, frozen, validators

from zukunft.outliers import Detector
from zukunft.panel import Panel

from .pipeline import Stage

__all__ = ["outliers"]


@frozen
class Outliers(Stage):
    kind = "outliers"
    detector: Detector
    method: str = field(validator=validators.in_(("clip", "null", "replace", "mask")))

    def apply(self, panel: Panel, history: pl.LazyFrame) -> pl.LazyFrame:
        bounds = self.detector.detect(panel.replace(frame=history))
        target = pl.col(panel.target)
        replacement = {
            "clip": target.clip(pl.col("lower"), pl.col("upper")),
            "null": None,
            "mask": None,
            "replace": pl.col("pred"),
        }[self.method]
        return (
            history.join(
                bounds.drop("actual", "score"),
                on=[*panel.keys, panel.time],
                how="left",
                nulls_equal=True,
            )
            .with_columns(
                pl.when(pl.col("is_outlier"))
                .then(replacement)
                .otherwise(target)
                .alias(panel.target)
            )
            .drop("pred", "lower", "upper", "is_outlier")
        )


def outliers(detector: Detector, method: str = "clip", *, name: str = "outliers") -> Outliers:
    """Clip, replace or null unusual target values.

    Parameters
    ----------
    detector
        Configured outlier detection rule.
    method
        Treatment for detected values. Choose 'clip', 'replace', 'null' or 'mask'.
    name
        Unique stage name.

    Returns
    -------
    Stage
        An outlier treatment stage.

    Examples
    --------
    >>> from zukunft.outliers import hampel
    >>> stage = outliers(hampel(7), method="clip")
    """
    return Outliers(name, detector, method)
