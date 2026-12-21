"""Replay Nixtla's published AirPassengers quantiles through its Python client."""

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import zukunft as zk

DATA = Path(__file__).parent / "data"
FIXTURE = json.loads((DATA / "timegpt_manifest.json").read_text())


def test_recorded_timegpt(monkeypatch):
    pytest.importorskip("nixtla")
    import httpx

    panel = zk.datasets.air_passengers().panel
    y = panel.frame.collect()["y"].to_list()
    h = FIXTURE["reported_rows"]
    outputs = pl.read_parquet(DATA / "timegpt.parquet").to_dict(as_series=False)
    model = FIXTURE["model"]
    requests = []
    # Only the first five months of the 12-step run are published. Recreate
    # the interval fields consumed by Nixtla's own quantile conversion.
    intervals = {
        f"{'lo' if q < 50 else 'hi'}-{abs(100 - 2 * q)}": outputs[f"TimeGPT-q-{q}"]
        for q in range(10, 100, 10)
        if q != 50
    }

    def send(self, request, **kwargs):
        path = request.url.path
        if path.endswith("/model_params"):
            return httpx.Response(
                200, json={"detail": {"input_size": len(y), "horizon": 12}}, request=request
            )
        assert path.endswith("/forecast")
        payload = json.loads(request.content)
        assert payload["model"] == model and payload["h"] == h
        assert payload["series"]["y"] == y
        assert set(payload["level"]) == {0, 20, 40, 60, 80}
        requests.append(path)
        return httpx.Response(
            200,
            json={"mean": outputs["TimeGPT"], "intervals": intervals, "weights_x": None},
            request=request,
        )

    monkeypatch.setattr(httpx.Client, "send", send)
    levels = [i / 10 for i in range(1, 10)]
    spec = zk.models.TimeGPT(model, context=len(y), api_key="offline")
    result = spec.fit(panel, h, levels).predict(panel.extend(h), h, levels)
    assert len(requests) == 1
    assert [t.isoformat() for t in result["time"]] == outputs["timestamp"]
    np.testing.assert_allclose(result["pred"], outputs["TimeGPT"], rtol=1e-5)
    for q in levels:
        np.testing.assert_allclose(result[f"q{q}"], outputs[f"TimeGPT-q-{int(q * 100)}"], rtol=1e-5)
