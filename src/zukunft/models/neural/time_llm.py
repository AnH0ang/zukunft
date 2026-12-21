"""Reprogram temporal patches into a frozen language model."""

from __future__ import annotations

from typing import TYPE_CHECKING

from attrs import frozen

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from jax import Array

    from .network import Network


@frozen(kw_only=True)
class TimeLLM(Neural):
    """Reprogram temporal patches into a frozen language model.

    Parameters
    ----------
    context
        Number of previous time steps per window.
    loss
        Point, quantile or distribution training objective.
    scaler
        Per-window normalization method. Use None to retain input units.
    max_updates
        Maximum number of optimizer updates.
    batch_size
        Number of sampled windows per update.
    learning_rate
        Initial step size for Adam.
    checkpoint
        Local directory or Hugging Face identifier for a GPT-2 checkpoint
        containing config.json and model.safetensors.
    revision
        Hub revision to load.
    patch_len
        Number of observations in a patch.

    Returns
    -------
    TimeLLM
        Network specification for a Forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> model = zk.models.TimeLLM(context=24, max_updates=10)
    """

    checkpoint: str = "openai-community/gpt2"
    revision: str | None = None
    patch_len: int = 8

    def build_network(self, shape: NetworkShape) -> Network:
        """Load the frozen checkpoint and build trainable alignment and forecast layers."""
        import math

        from flax import linen as nn

        from .network import Network

        c, h, d, _, _ = shape
        patch = min(c, self.patch_len)
        checkpoint, revision = self.checkpoint, self.revision

        class TimeLLMNetwork(Network):
            loads_checkpoint = True

            @nn.compact
            def __call__(
                self,
                x: Array,
                mask: Array | None = None,
                cov: Array | None = None,
                *,
                training: bool = False,
            ) -> Array:
                language = self.variable(
                    "frozen", "language", _load_gpt2, checkpoint, revision
                ).value
                dictionary = language["wte.weight"]
                width = dictionary.shape[1]
                patches = x[..., : c // patch * patch].reshape(-1, c // patch, patch)
                tokens = nn.Dense(width, name="align")(patches)
                weights = nn.softmax(tokens @ dictionary.T / math.sqrt(width))
                encoded = _encode_gpt2(weights @ dictionary, language)
                out = nn.Dense(h * d, name="head")(encoded[:, -1])
                return out.reshape(*x.shape[:2], h, d)

        return TimeLLMNetwork(shape)


def _load_gpt2(checkpoint: str, revision: str | None) -> dict[str, Array]:
    """Read the frozen GPT-2 weights once when initializing the Flax variables."""
    import json
    from pathlib import Path

    import jax.numpy as jnp

    try:
        from safetensors import safe_open
    except ImportError as e:
        raise ImportError("Install safetensors to load TimeLLM checkpoints") from e

    def resolve(name: str) -> Path:
        root = Path(checkpoint)
        if root.is_dir():
            return root / name
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(checkpoint, name, revision=revision))

    config = json.loads(resolve("config.json").read_text())
    if config.get("model_type") != "gpt2":
        raise ValueError("TimeLLM requires a GPT-2 checkpoint")
    weights = {"epsilon": jnp.asarray(config.get("layer_norm_epsilon", 1e-5), dtype=jnp.float32)}
    with safe_open(resolve("model.safetensors"), framework="numpy") as source:
        for name in source.keys():
            key = name.removeprefix("transformer.")
            if not key.startswith(("wte.", "wpe.", "h.", "ln_f.")):
                continue
            # Earlier checkpoints include large causal masks which Flax builds per window.
            if key.endswith((".attn.bias", ".attn.masked_bias")):
                continue
            value = source.get_tensor(name)
            if key == "wte.weight":
                value = value[::128]
            elif key.endswith(".attn.c_attn.bias"):
                # Store head dimensions with the weights so reload is independent of the hub.
                value = value.reshape(3, config["n_head"], -1)
            weights[key] = jnp.asarray(value, dtype=jnp.float32)
    return weights


def _encode_gpt2(tokens: Array, weights: dict[str, Array]) -> Array:
    """Apply the frozen causal encoder to continuous patch embeddings."""
    import jax.numpy as jnp
    from flax import linen as nn
    from jax import lax

    def norm(x: Array, name: str) -> Array:
        centered = x - x.mean(axis=-1, keepdims=True)
        variance = jnp.mean(centered**2, axis=-1, keepdims=True)
        z = centered * lax.rsqrt(variance + weights["epsilon"])
        return z * weights[name + ".weight"] + weights[name + ".bias"]

    def project(x: Array, name: str) -> Array:
        return x @ weights[name + ".weight"] + weights[name + ".bias"]

    if tokens.shape[1] > weights["wpe.weight"].shape[0]:
        raise ValueError("TimeLLM patch count exceeds the checkpoint's maximum sequence length")
    x = tokens + weights["wpe.weight"][: tokens.shape[1]]
    mask = nn.make_causal_mask(x[..., 0])
    layers = sum(name.endswith(".attn.c_attn.bias") for name in weights)
    for i in range(layers):
        block = f"h.{i}."
        z = norm(x, block + "ln_1")
        bias = weights[block + "attn.c_attn.bias"]
        maps = z @ weights[block + "attn.c_attn.weight"]
        qkv = maps.reshape(*z.shape[:2], *bias.shape) + bias
        q, k, v = jnp.moveaxis(qkv, 2, 0)
        attended = nn.dot_product_attention(q, k, v, mask=mask)
        x = x + project(attended.reshape(x.shape), block + "attn.c_proj")
        hidden = project(norm(x, block + "ln_2"), block + "mlp.c_fc")
        x = x + project(nn.gelu(hidden, approximate=True), block + "mlp.c_proj")
    return norm(x, "ln_f")
