"""BATS switches, replay and seasonal period handling."""

import numpy as np
import polars as pl
import pytest
from numpy.testing import assert_allclose
from polars.testing import assert_frame_equal

from zukunft import models


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"use_box_cox": 1}, "use_box_cox"),
        ({"use_arma_errors": None}, "use_arma_errors"),
        ({"use_trend": False, "use_damped_trend": True}, "requires a trend"),
        ({"box_cox_bounds": (1, 0)}, "box_cox_bounds"),
        ({"box_cox_bounds": (0, np.inf)}, "box_cox_bounds"),
        ({"season": [3, 3]}, "distinct"),
    ],
)
def test_bats_invalid_settings(kwargs, message):
    with pytest.raises(ValueError, match=message):
        models.BATS(**kwargs)


def test_bats_durations_and_required_history():
    model = models.BATS(season=["1d", "12h"]).bind("1h")
    assert model.season == (24, 12)
    history = pl.DataFrame({"id": "a", "t": range(16), "y": range(16)})
    with pytest.raises(ValueError, match="complete cycle"):
        model.fit_frame(history, ["id"], "t", "y")
    with pytest.raises(ValueError, match="positive observations"):
        models.BATS(use_box_cox=True).fit_frame(history, ["id"], "t", "y")


def test_bats_replays_fixed_parameters_and_handles_nonpositive_targets():
    t = np.arange(48)
    y = np.sin(t / 3) + np.random.default_rng(3).normal(size=len(t))
    history = pl.DataFrame({"id": "A", "t": t, "y": y})
    model = models.BATS(season=4, use_arma_errors=False)
    state = model.fit_frame(history, ["id"], "t", "y")
    assert state["levels"][0][0] == 0
    assert_frame_equal(model.update_frame(state, history, ["id"], "t", "y"), state)
    future = pl.DataFrame({"id": "A", "t": range(48, 56)})
    points = model.predict_frame(state, future, ["id"], "t")
    updated = model.update_frame(
        state, history.vstack(points.rename({"pred": "y"})), ["id"], "t", "y"
    )
    assert_allclose(updated["params"][0], state["params"][0])
    assert_allclose(updated["fitted"][0][-8:], points["pred"])


def test_bats_constant_is_an_exact_level():
    history = pl.DataFrame({"id": "A", "t": range(18), "y": 2.0})
    model = models.BATS(season=3)
    state = model.fit_frame(history, ["id"], "t", "y")
    future = pl.DataFrame({"id": "A", "t": range(18, 24)})
    result = model.predict_frame(state, future, ["id"], "t", [0.1, 0.9])
    assert_allclose(result.select("pred", "q0.1", "q0.9"), 2.0)
