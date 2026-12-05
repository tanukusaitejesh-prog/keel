"""Worker process for the chaos test: runs the scripted test agents until it is killed."""
from __future__ import annotations

import asyncio
import os

from keel.db import connect, run
from keel.runtime import RuntimeOptions
from keel.testing import TEST_DB_URL, agents, remote, scripted
from keel.worker import Worker


async def main() -> None:
    db = await connect(TEST_DB_URL, max_size=8)

    async def record(key: str) -> None:
        await db.execute(
            "INSERT INTO test_remote (key, deliveries) VALUES (%s, 1) ON CONFLICT (key) DO UPDATE SET deliveries = test_remote.deliveries + 1",
            (key,),
        )

    remote.record = record
    opts = RuntimeOptions(
        db=db,
        agents=agents(),
        providers=scripted(int(os.environ.get("LATENCY_MS", "200"))),
        lease_ms=int(os.environ.get("LEASE_MS", "1500")),
    )
    Worker(opts, concurrency=4).start()
    await asyncio.Event().wait()  # run until the chaos script kills this process


if __name__ == "__main__":
    run(main())
