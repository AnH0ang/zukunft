"""Model capabilities and the panel columns a model can read."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, Self, TypeIs

from attrs import evolve, frozen

if TYPE_CHECKING:
    from zukunft.panel import Panel


@frozen
class Capabilities:
    """Declare supported roles and what must be fixed at training time.

    Parameters
    ----------
    local
        Train separately on each series.
    static
        Whether the model reads fixed attributes.
    known
        Whether the model reads covariates supplied in advance.
    observed
        Whether the model reads historical covariates.
    quantiles
        Whether the model can return native quantiles.
    sampling
        Whether the model can draw native sample paths.
    requires_h
        Whether the horizon must be fixed at training time.
    requires_quantiles
        Whether the quantile levels must be fixed at training time.

    Returns
    -------
    Capabilities
        Model contract for the forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> zk.Capabilities(local=True, requires_h=False).local
    True
    """

    local: bool = False
    static: bool = True
    known: bool = True
    observed: bool = True
    quantiles: bool = False
    sampling: bool = False
    requires_h: bool = True
    requires_quantiles: bool = False

    def replace(self, **changes: bool) -> Self:
        """Return a copy with the named settings changed."""
        return evolve(self, **changes)


def role_inputs(capabilities: Capabilities, panel: Panel) -> tuple[str, ...]:
    """Select the target and all columns in the supported roles."""
    return (
        panel.target,
        *(panel.static if capabilities.static else ()),
        *(panel.known if capabilities.known else ()),
        *(panel.observed if capabilities.observed else ()),
    )


class HasCapabilities(Protocol):
    """Models may provide capabilities through a field or a property."""

    # Do not install a descriptor on subclasses that set the field in __init__.
    if TYPE_CHECKING:

        @property
        def capabilities(self) -> Capabilities:
            """Return the model's declared capabilities."""
            ...


class HasInputs(Protocol):
    """A model that declares which panel columns it reads."""

    def inputs(self, panel: Panel) -> tuple[str, ...]:
        """Return the input column names in model order."""
        ...


def _declares_inputs(model: HasInputs | HasCapabilities) -> TypeIs[HasInputs]:
    return hasattr(model, "inputs")


def inputs(model: HasInputs | HasCapabilities, panel: Panel) -> tuple[str, ...]:
    """Resolve the columns a model consumes from a panel."""
    if _declares_inputs(model):
        return model.inputs(panel)
    return role_inputs(model.capabilities, panel)
