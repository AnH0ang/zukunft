"""Supply the constructors that attrs generates at runtime to the API reference."""

import inspect
import sys

import attrs
import griffe

import zukunft


class AttrsSignatures(griffe.Extension):
    """Keep the source docstrings and add signatures for generated constructors."""

    def on_class(self, *, cls: griffe.Class, **kwargs: object) -> None:
        if cls.package.name != zukunft.__name__ or "__init__" in cls.members:
            return

        # Only inspect modules loaded by the public API, leaving optional backends alone.
        model = getattr(sys.modules.get(cls.module.path), cls.name, None)
        if not inspect.isclass(model) or not attrs.has(model):
            return

        fields = {field.alias: field for field in attrs.fields(model) if field.init}
        params = griffe.Parameters(
            griffe.Parameter("self", kind=griffe.ParameterKind.positional_or_keyword)
        )
        for name, param in inspect.signature(model).parameters.items():
            field = fields[name]
            annotation = param.annotation
            if annotation is inspect.Parameter.empty:
                annotation = field.type
            default = param.default
            if default is inspect.Parameter.empty:
                value = None
            elif default is attrs.NOTHING:
                value = f"{field.default.factory.__name__}()"
            elif isinstance(default, type):
                value = inspect.formatannotation(default)
            else:
                value = repr(default)
            params.add(
                griffe.Parameter(
                    name,
                    annotation=annotation,
                    kind=griffe.ParameterKind[param.kind.name.lower()],
                    default=value,
                )
            )
        cls.set_member("__init__", griffe.Function("__init__", parameters=params))
