"""Copying immutable settings across forecasting operations."""

import polars as pl
import pytest

import zukunft as zk


@pytest.mark.parametrize(
    "original, field, value",
    [
        (zk.models.Chronos("checkpoint"), "context", 48),
        (zk.models.Bag(zk.models.MLP()), "seeds", (3, 5)),
        (zk.adjustments.clip(lower=0), "upper", 10),
        (zk.adjustments.reconcile(zk.Hierarchy([], ["id"])), "method", "ols"),
        (
            zk.Tuned(lambda trial: zk.Forecaster({"last": zk.models.Naive()}), 2, zk.metrics.mae()),
            "n_trials",
            5,
        ),
        (zk.splits.holdout(2), "gap", 1),
    ],
)
def test_replace_preserves_type_and_original_settings(original, field, value):
    previous = getattr(original, field)
    changed = original.replace(**{field: value})
    assert type(changed) is type(original)
    assert getattr(changed, field) == value
    assert getattr(original, field) == previous


def test_replace_kernel_capabilities_keeps_expressions():
    model = zk.models.kernel(
        fit=lambda y, x: y.last(),
        predict=lambda state, h, x: pl.concat_list([state] * h),
        capabilities=zk.Capabilities(local=True),
    )
    changed = model.replace(capabilities=model.capabilities.replace(requires_h=False))
    assert model.capabilities.requires_h
    assert not changed.capabilities.requires_h
    assert changed.fit is model.fit
    assert changed.predict is model.predict
