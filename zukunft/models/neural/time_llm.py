"""Reprogram temporal patches into a frozen language model."""

from __future__ import annotations

from typing import TYPE_CHECKING

from attrs import frozen

from .base import NetworkShape, Neural

if TYPE_CHECKING:
    from .network import Network


@frozen(kw_only=True)
class TimeLLM(Neural):
    """Map time series patches into a frozen language model’s embedding space.

    This adaptation projects non-overlapping patches of the history into weighted
    combinations of a subset of the model’s token embeddings. The frozen language
    model processes those embeddings in order. A trainable linear layer maps the last
    hidden state to the forecast horizon.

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

    References
    ----------
    [Ming Jin et al. (2023). "Time-LLM: Time Series Forecasting by Reprogramming Large
    Language Models"](https://arxiv.org/abs/2310.01728).
    """

    checkpoint: str = "openai-community/gpt2"
    revision: str | None = None
    patch_len: int = 8

    def build_network(self, shape: NetworkShape) -> Network:
        """Load the frozen checkpoint and build trainable alignment and forecast layers."""
        import math

        from torch import Tensor, nn

        from .network import Network

        c, h, d, _, _ = shape

        class TimeLLMNetwork(Network):
            def __init__(self, m: TimeLLM):
                super().__init__(shape)
                from importlib import import_module

                try:
                    AutoModel = import_module("transformers").AutoModel
                except ImportError as e:
                    raise ImportError("Install transformers to use TimeLLM") from e

                self.language = AutoModel.from_pretrained(
                    m.checkpoint, revision=m.revision
                ).requires_grad_(False)
                width = self.language.get_input_embeddings().weight.shape[-1]
                self.patch = min(c, m.patch_len)
                self.align = nn.Linear(self.patch, width)
                self.head = nn.Linear(width, h * d)

            def forward(
                self, x: Tensor, mask: Tensor | None = None, cov: Tensor | None = None
            ) -> Tensor:
                tokens = self.align(x.flatten(0, 1).unfold(-1, self.patch, self.patch))
                dictionary = self.language.get_input_embeddings().weight[::128]
                weights = (tokens @ dictionary.T / math.sqrt(tokens.size(-1))).softmax(-1)
                encoded = self.language(inputs_embeds=weights @ dictionary).last_hidden_state
                return self.head(encoded[:, -1]).reshape(*x.shape[:-1], self.h, self.d)

        return TimeLLMNetwork(self)
