"""Worker loops: claim a run, drive it until it ends, pauses or parks, repeat."""
from __future__ import annotations

import asyncio
import logging
import os
import socket
import uuid
from dataclasses import dataclass, field
from typing import Callable

from .runtime import RunOutcome, RuntimeOptions, claim_run, execute_run

log = logging.getLogger("keel.worker")


@dataclass
class Worker:
    opts: RuntimeOptions
    concurrency: int = 1
    poll_ms: int = 250
    owner: str | None = None
    on_outcome: Callable[[str, RunOutcome], None] | None = None
    _stopping: bool = field(default=False, init=False)
    _loops: list[asyncio.Task[None]] = field(default_factory=list, init=False)

    def start(self) -> "Worker":
        owner = self.owner or f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:6]}"
        self._loops = [asyncio.create_task(self._loop(f"{owner}#{i}")) for i in range(self.concurrency)]
        return self

    async def _loop(self, slot: str) -> None:
        while not self._stopping:
            run = None
            try:
                run = await claim_run(self.opts.db, slot, self.opts.lease_ms)
            except Exception as err:
                if not self._stopping:
                    log.error("claim failed: %s", err)
            if run is None:
                await asyncio.sleep(self.poll_ms / 1000)
                continue
            try:
                outcome = await execute_run(run, slot, self.opts)
                if self.on_outcome:
                    self.on_outcome(run.id, outcome)
            except Exception:
                log.exception("run %s crashed the loop", run.id)

    async def stop(self) -> None:
        """Finish the step each loop is on, then return."""
        self._stopping = True
        await asyncio.gather(*self._loops, return_exceptions=True)


def start_worker(opts: RuntimeOptions, concurrency: int = 1, poll_ms: int = 250, owner: str | None = None,
                 on_outcome: Callable[[str, RunOutcome], None] | None = None) -> Worker:
    return Worker(opts, concurrency, poll_ms, owner, on_outcome).start()
