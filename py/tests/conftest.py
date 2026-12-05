import inspect
from typing import Any, Awaitable, Callable

from keel.db import Db, run
from keel.testing import fresh_db, reset


def db_test(fn: Callable[[Db], Awaitable[Any]]) -> Callable[[], None]:
    """Run an async test body against a freshly reset test database, in its own event loop."""

    def wrapper() -> None:
        async def main() -> None:
            db = await fresh_db()
            try:
                await reset(db)
                await fn(db)
            finally:
                await db.close()

        run(main())

    wrapper.__name__ = fn.__name__
    wrapper.__doc__ = fn.__doc__
    wrapper.__signature__ = inspect.Signature()  # type: ignore[attr-defined]
    return wrapper
