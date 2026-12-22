"""Smoke-test an installed distribution without importing the source tree."""

from pathlib import Path
from tempfile import TemporaryDirectory

from polars.testing import assert_frame_equal

import zukunft as zk

data = zk.datasets.air_passengers()
spec = zk.Forecaster({"seasonal": zk.models.SeasonalNaive(season=data.season)})
train = data.train.replace(frame=data.train.frame.tail(48))
fit = spec.fit(train, h=data.h, quantiles=zk.interval(0.8))
frame = fit.predict()
assert frame.height == 12
assert frame["pred"][0] == 360.0
assert frame["q0.1"][0] < frame["pred"][0] < frame["q0.9"][0]
with TemporaryDirectory() as directory:
    fit.save(Path(directory))
    assert_frame_equal(zk.load(directory).predict(), frame)
