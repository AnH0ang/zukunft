"""Show the constructors that attrs generates for public zukunft classes."""

from inspect import Parameter, isclass, ismodule, signature

import attrs
import griffe

import zukunft


def _parameter(field, parameter):
    default = field.default
    if default is attrs.NOTHING:
        value = None
    elif isinstance(default, attrs.Factory):
        value = f"{default.factory.__name__}()"
    elif isinstance(default, type):
        value = f"{default.__module__}.{default.__qualname__}"
    else:
        value = repr(default)
    # A converter can accept more types than the stored attribute.
    annotation = parameter.annotation
    return griffe.Parameter(
        parameter.name,
        annotation=field.type if annotation is Parameter.empty else annotation,
        kind=griffe.ParameterKind[parameter.kind.name.lower()],
        default=value,
    )


class AttrsSignatures(griffe.Extension):
    """Supply generated signatures while leaving hand-written constructors intact."""

    def on_package(self, *, pkg, **kwargs):
        if pkg.name != "zukunft":
            return

        exports = (getattr(zukunft, name) for name in zukunft.__all__)
        for module in (zukunft, *filter(ismodule, exports)):
            for name in module.__all__:
                cls = getattr(module, name)
                if not isclass(cls) or not attrs.has(cls):
                    continue
                path = f"{cls.__module__}.{cls.__name__}".removeprefix("zukunft.")
                node = pkg.get_member(path)
                if "__init__" in node.members:
                    continue

                fields = {field.alias: field for field in attrs.fields(cls) if field.init}
                params = griffe.Parameters(
                    griffe.Parameter("self", kind=griffe.ParameterKind.positional_or_keyword),
                    *(_parameter(fields[p.name], p) for p in signature(cls).parameters.values()),
                )
                node.set_member("__init__", griffe.Function("__init__", parameters=params))
