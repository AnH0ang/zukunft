"""Recurrent layers shared by the sequence encoders and temporal fusion model."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from flax import linen as nn
from jax import Array


class StackedRNN(nn.Module):
    """Run a stack of recurrent layers with optional dropout between layers."""

    cell: Callable[[int], nn.RNNCellBase]
    width: int
    layers: int
    dropout: float = 0.0

    @nn.compact
    def __call__(
        self, sequence: Array, carry: tuple[Any, ...] | None = None, *, training: bool = False
    ) -> tuple[Array, tuple[Any, ...]]:
        """Return the encoded sequence and the final state of each layer."""
        states = []
        for i in range(self.layers):
            if i:
                sequence = nn.Dropout(self.dropout)(sequence, deterministic=not training)
            layer = nn.RNN(self.cell(self.width), return_carry=True)
            state, sequence = layer(sequence, initial_carry=None if carry is None else carry[i])
            states.append(state)
        return sequence, tuple(states)
