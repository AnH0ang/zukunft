"""Keep implementation details out of the runtime-inspected API reference."""

from griffe import Class, Extension


class PublicAPI(Extension):
    """Keep generated constructors while hiding special attributes and protocol placeholders."""

    def on_class_members(self, *, cls: Class, **kwargs) -> None:
        for name, member in list(cls.members.items()):
            if name == "__init__" and not member.is_alias:
                continue
            if name.startswith("__"):
                cls.del_member(name)
