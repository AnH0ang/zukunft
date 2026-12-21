"""Patch alignment to a frozen language model."""

from __future__ import annotations

import math
from typing import Any

from torch import Tensor, nn


class _Language(nn.Module):
    def __init__(self, m: Any, c: int, h: int, d: int):
        super().__init__()
        from importlib import import_module

        try:
            AutoModel = import_module("transformers").AutoModel
        except ImportError as e:
            raise ImportError("Install transformers to use TimeLLM") from e

        self.h, self.d = h, d
        self.language = AutoModel.from_pretrained(m.checkpoint, revision=m.revision).requires_grad_(
            False
        )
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
