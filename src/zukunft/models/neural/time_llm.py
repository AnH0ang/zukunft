"""Reprogram temporal patches into a frozen language model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ._base import Neural, _Shape

if TYPE_CHECKING:
    from torch import nn


@dataclass(frozen=True, kw_only=True)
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
        Local path or hub identifier for the frozen language model.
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

    def _build(self, shape: _Shape) -> nn.Module:
        import math

        from torch import Tensor, nn

        class TimeLLMNetwork(nn.Module):
            def __init__(self, m: TimeLLM, c: int, h: int, d: int):
                super().__init__()
                from importlib import import_module

                try:
                    AutoModel = import_module("transformers").AutoModel
                except ImportError as e:
                    raise ImportError("Install transformers to use TimeLLM") from e

                self.h, self.d = h, d
                self.language = AutoModel.from_pretrained(
                    m.checkpoint, revision=m.revision
                ).requires_grad_(False)
                width = self.language.get_input_embeddings().weight.shape[-1]
                self.patch = min(c, m.patch_len)
                self.align = nn.Linear(self.patch, width)
                self.head = nn.Linear(width, h * d)

            def forward(self, x: Tensor) -> Tensor:
                tokens = self.align(x.flatten(0, 1).unfold(-1, self.patch, self.patch))
                dictionary = self.language.get_input_embeddings().weight[::128]
                weights = (tokens @ dictionary.T / math.sqrt(tokens.size(-1))).softmax(-1)
                encoded = self.language(inputs_embeds=weights @ dictionary).last_hidden_state
                return self.head(encoded[:, -1]).reshape(*x.shape[:-1], self.h, self.d)

        return TimeLLMNetwork(self, shape.context, shape.horizon, shape.outputs)
