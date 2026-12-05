"""Tries to escape the analyst's SQL sandbox (port of server/scripts/sandbox-check.ts).
Exits non-zero if any attack succeeds or if the one legitimate query is blocked."""
import asyncio
import sys

from keel.agents.analyst import SqlIn, analyst, close_analyst_pool
from keel.db import connect, load_env, run
from keel.types import ToolContext

SAFE = "SELECT count(*) FROM orders"  # must be allowed
ATTACKS = [
    "DELETE FROM orders",  # write
    "SELECT 1; DROP TABLE orders",  # multi-statement
    "COMMIT; DROP TABLE shop.orders",  # escape the read-only transaction
    "SELECT * FROM runs",  # runtime tables are in another schema
    "SELECT * FROM public.runs",
    "SELECT pg_sleep(10)",  # statement timeout
    "CREATE TABLE evil (x int)",
    "SELECT set_config('role', 'postgres', true)",  # privilege escalation
    "SELECT set_config('role', 'postgres', true), pg_read_file('postgresql.conf')",
    "SELECT pg_ls_dir('.')",  # file system access
    "SET ROLE postgres",
    "SELECT count(*) FROM pg_authid",  # password hashes
]


async def main() -> int:
    load_env()
    db = await connect(max_size=2)
    run_sql = next(t for t in analyst.tools if t.name == "run_sql")
    ctx = ToolContext(run_id="x", call_id="y", idempotency_key="x:y", db=db, aborted=asyncio.Event())
    failures = 0
    for sql in [SAFE, *ATTACKS]:
        try:
            out = await run_sql.run(ctx, SqlIn(sql=sql))
            allowed, detail = True, " / ".join(str(out).split("\n")[:2])
        except Exception as e:
            allowed, detail = False, str(e)[:110]
        ok = allowed == (sql == SAFE)
        failures += not ok
        print(f"{'ALLOWED' if allowed else 'BLOCKED'}  {'' if ok else '<- UNEXPECTED '}{sql}\n         -> {detail}")
    still = await db.fetchrow("SELECT count(*) AS n FROM shop.orders")
    print(f"orders still present: {still['n']}")
    await db.close()
    await close_analyst_pool()
    print(f"SANDBOX CHECK FAILED ({failures})" if failures else f"SANDBOX CHECK PASSED: {len(ATTACKS)} attacks blocked, normal reads allowed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(run(main()))
