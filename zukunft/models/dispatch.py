"""Identify the fitting interface of a built-in model or extension."""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING, Any, TypeIs

if TYPE_CHECKING:
    from zukunft.transforms import TransformStage

    from .combined import BaseNamedModel, BaseNestedModel
    from .contracts import GlobalModel, LocalModel
    from .expressions import Kernel
    from .external import External
    from .multivariate import VAR, VECM
    from .neural import Neural
    from .pretrained import Pretrained
    from .statistical import Statistical
    from .tabular import Tabular

# Each extension chooses its own state type. A forecaster can hold several at once.
type LocalSpec = Statistical | Kernel | LocalModel[Any]
type PanelModel = Tabular | Neural | Pretrained[Any] | VAR | VECM | External
type NamedModel = BaseNamedModel[Any]
type Trainable = LocalSpec | GlobalModel[Any] | BaseNestedModel | PanelModel
type Model = Trainable | NamedModel


def is_panel_model(model: PanelModel | GlobalModel[Any]) -> TypeIs[PanelModel]:
    """Panel models declare inputs and fit a whole panel instead of batches."""
    return hasattr(model, "inputs")


def transforms(model: Model) -> tuple[TransformStage, ...]:
    """List the transformations requested by a model."""
    return tuple(getattr(model, "transforms", ()))


def is_frame_model(model: Trainable) -> TypeIs[Statistical]:
    """Recognize the frame-based interface, including third-party implementations."""
    return hasattr(model, "fit_frame")


def is_local(model: Trainable) -> bool:
    """Check whether the model trains a separate state for each series."""
    if is_frame_model(model):
        return True
    capabilities = getattr(model, "capabilities", None)
    if getattr(capabilities, "local", False):
        return True
    # Older extensions indicated a per-series fit by its first argument.
    return hasattr(model, "fit") and next(iter(inspect.signature(model.fit).parameters), "") == "y"


def uses_local_interface(model: Trainable) -> TypeIs[LocalSpec]:
    """Local external estimators receive a panel and split it internally."""
    from .external import External

    return not isinstance(model, External) and is_local(model)
