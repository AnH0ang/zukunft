"""Small local checkpoints for neural integration tests."""

import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def gpt2_checkpoint(tmp_path: Path) -> Path:
    """Write a one-layer GPT-2 checkpoint without any external model downloads."""
    safetensors = pytest.importorskip("safetensors.numpy")
    rng = np.random.default_rng(42)
    width = 16
    config = dict(
        model_type="gpt2", n_embd=width, n_layer=1, n_head=2, n_positions=64, vocab_size=512
    )
    (tmp_path / "config.json").write_text(json.dumps(config))
    # Language-model checkpoints can include a transformer prefix, a
    # separate token readout and a cached attention mask.
    weights = {
        "lm_head.weight": np.zeros((512, width), dtype=np.float32),
        "transformer.h.0.attn.bias": np.ones((1, 1, 64, 64), dtype=np.bool_),
    }
    for layer, shape in {
        "wte": (512, width),
        "wpe": (64, width),
        "h.0.attn.c_attn": (width, 3 * width),
        "h.0.attn.c_proj": (width, width),
        "h.0.mlp.c_fc": (width, 4 * width),
        "h.0.mlp.c_proj": (4 * width, width),
    }.items():
        weights[layer + ".weight"] = rng.normal(0, 0.02, shape).astype(np.float32)
        if layer.startswith("h."):
            weights[layer + ".bias"] = np.zeros(shape[-1], dtype=np.float32)
    for layer in ("h.0.ln_1", "h.0.ln_2", "ln_f"):
        weights[layer + ".weight"] = np.ones(width, dtype=np.float32)
        weights[layer + ".bias"] = np.zeros(width, dtype=np.float32)
    safetensors.save_file(weights, tmp_path / "model.safetensors")
    return tmp_path
