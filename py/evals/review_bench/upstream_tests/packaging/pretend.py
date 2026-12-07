"""Minimal stand-in for the `pretend` test helper (only `stub`, the part test_version.py uses).
Magic methods go on a fresh class and are called without self, like pretend does."""


def stub(**kwargs):
    magic = {k: v for k, v in kwargs.items() if k.startswith("__") and k.endswith("__")}
    cls = type("stub", (), {k: (lambda fn: lambda self, *a, **kw: fn(*a, **kw))(v) for k, v in magic.items()})
    obj = cls()
    for k, v in kwargs.items():
        if k not in magic:
            setattr(obj, k, v)
    return obj
