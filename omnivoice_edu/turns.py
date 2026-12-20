"""One GPU, many callers: everyone waits in one fair queue and nobody is turned away.

Every model in this server (OmniVoice, Whisper, the phoneme model) runs through ``turns.run``. Requests are served
strictly in the order they arrived, one at a time, so

* a long film never starves a short one (``threading.Lock`` gives no order at all),
* a caller that gave up while waiting is skipped, not computed for nobody,
* when another program has filled the GPU, the request waits for room and tries again. It never answers with a
  smaller model or a lower setting.

The queue lives on the event loop, so waiting requests use no worker threads and ``/health`` always answers.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Callable, Optional

import torch
from fastapi import Request
from fastapi.concurrency import run_in_threadpool

from .config import settings
from .errors import CallerGone, GpuBusy

logger = logging.getLogger(__name__)


class Turns:
    """A first-come, first-served queue for the GPU."""

    def __init__(self, gpu_wait: float, retry_every: float = 10.0):
        self._lock: Optional[asyncio.Lock] = None
        self._gpu_wait = gpu_wait
        self._retry_every = retry_every
        self.waiting = 0
        self.running: Optional[str] = None
        self.done = 0
        self.longest_wait = 0.0
        self.last_used = time.monotonic()

    def state(self) -> dict:
        return {
            "waiting": self.waiting,
            "running": self.running,
            "done": self.done,
            "longest_wait_s": round(self.longest_wait, 1),
        }

    async def run(
        self, what: str, request: Optional[Request], fn: Callable, *args: Any
    ):
        """``fn(*args)`` in a worker thread, when every earlier request has finished."""
        if self._lock is None:  # made on the running loop
            self._lock = asyncio.Lock()
        came = time.monotonic()
        self.waiting += 1
        try:
            await self._lock.acquire()  # asyncio.Lock wakes its waiters in order
        finally:
            self.waiting -= 1
        try:
            waited = time.monotonic() - came
            self.longest_wait = max(self.longest_wait, waited)
            if request is not None and await request.is_disconnected():
                logger.info(
                    "%s: the caller left after %.0f s in the queue, skipped",
                    what,
                    waited,
                )
                raise CallerGone("The caller left while waiting in the queue")
            if waited > 5:
                logger.info("%s: waited %.0f s for its turn", what, waited)
            self.running = what
            # Shielded: if this request is cancelled, the next one still waits until the GPU is really free.
            job = asyncio.ensure_future(self._run_when_there_is_room(what, fn, args))
            try:
                return await asyncio.shield(job)
            except asyncio.CancelledError:
                await asyncio.wait([job])
                raise
        finally:
            self.running = None
            self.done += 1
            self.last_used = time.monotonic()
            self._lock.release()

    async def _run_when_there_is_room(self, what: str, fn: Callable, args: tuple):
        give_up = time.monotonic() + self._gpu_wait
        while True:
            try:
                return await run_in_threadpool(fn, *args)
            except torch.OutOfMemoryError:
                # leave the except block before freeing: the traceback holds the failed call's tensors
                pass
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if time.monotonic() >= give_up:
                raise GpuBusy(
                    f"The GPU had no room for {what} in {self._gpu_wait:.0f} s: another program is using its memory"
                )
            logger.warning(
                "%s: no room on the GPU, trying again in %.0f s",
                what,
                self._retry_every,
            )
            await asyncio.sleep(self._retry_every)


turns = Turns(gpu_wait=settings.gpu_wait)
