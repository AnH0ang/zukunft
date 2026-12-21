"""Executable checks for extensions and leakage."""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
from polars.testing import assert_frame_equal

from .features import iter_features
from .forecaster import Forecaster
from .panel import Cutoff, Panel
from .transforms import check_transform

if TYPE_CHECKING:
    from .forecaster.engine import Trainable

__all__ = ["check_transform", "check_model", "check_leakage"]


def check_model(model: Trainable, panel: Panel | None = None, h: int = 2) -> None:
    """Train a model on a small panel and check its prediction contract.

    Parameters
    ----------
    model
        Local or global model to exercise.
    panel
        Optional panel for testing the model.
    h
        Number of future steps to request.

    Returns
    -------
    None
        Raises on contract violations.

    Examples
    --------
    >>> import zukunft as zk
    >>> zk.testing.check_model(zk.models.Naive())
    """
    if panel is None:
        panel = Panel(
            pl.DataFrame(
                {
                    "id": [1] * 48 + [2] * 48,
                    "t": list(range(48)) * 2,
                    "y": [float(i % 7) for i in range(96)],
                }
            ),
            keys="id",
            time="t",
            target="y",
            freq="1i",
        )
    fc = Forecaster({"test": model})
    fitted = fc.fit(panel, h)
    result = fitted.predict()
    expected = panel.future(h).select(*panel.keys, panel.time).collect()
    assert_frame_equal(result.select(*panel.keys, panel.time), expected)
    assert_frame_equal(result, fitted.predict())


def check_leakage(fc: Forecaster, panel: Panel, cutoff: Cutoff = None, h: int = 1) -> None:
    """Detect features that change when unreadable future observations are masked.

    Parameters
    ----------
    fc
        Forecaster whose features should be checked.
    panel
        Unmasked data including observations beyond the test cutoff.
    cutoff
        Last timestamp visible to the masked feature plan.
    h
        Number of future steps to compare.

    Returns
    -------
    None
        Raises when masking changes a future feature.

    Examples
    --------
    >>> import zukunft as zk
    >>> d = zk.datasets.air_passengers()
    >>> fc = zk.Forecaster({"last": zk.models.Naive()})
    >>> zk.testing.check_leakage(fc, d.panel, h=2)
    """
    if cutoff is None:
        from .splits import holdout

        cutoff = holdout(h).cutoffs(panel)["cutoff"].item()
    masked = panel.as_of(cutoff)
    for name, m in fc.models.items():
        features = getattr(m, "features", ())
        if not features:
            continue
        columns = [
            expr.meta.output_name()
            for expr, scope in iter_features(features)
            if scope is None or not scope.full_history
        ]
        for step in range(1, h + 1):
            ids = [*panel.keys, panel.time]
            keys = masked.future(h).filter(pl.col("step") == step).select(ids)

            def design(p: Panel) -> pl.DataFrame:
                return (
                    p.featurize(features, step)
                    .join(keys, on=ids, how="semi", nulls_equal=True)
                    .select(*ids, *columns)
                    .sort(ids)
                    .collect()
                )

            try:
                assert_frame_equal(design(panel), design(masked))
            except AssertionError as e:
                raise AssertionError(
                    f"Feature leakage in {name} at step {step}. Check lag shifts and scopes. {e}"
                ) from e
