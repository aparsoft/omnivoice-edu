"""The process callers talk to. It holds every request and keeps a healthy GPU process (the *worker*) behind it.

Why two processes: on 21 Dec 2026 the GPU link of the server broke twice ("CUDA error: unknown error"). After such an
error CUDA fails on every later call of that process, whatever it does; only a new process can use the GPU again. The
server went on answering errors to everybody, with ``/health`` saying "ok", until someone restarted it by hand.

Now the worker (``api.py``) checks the GPU after a failed call. When the GPU is lost it leaves, this process starts a
new one, and the requests that were running or waiting are asked again in their order. The caller only waits longer.

Two workers when they are needed: one worker does one thing at a time and leaves most of the GPU idle, and two do about
twice the work in the same time (measured 26 Dec 2026). So when callers have been waiting for ``BUSY_FOR`` seconds and
the machine has room, ``Pool`` starts a helper beside the first worker; after ``IDLE_FOR`` seconds without work it is
stopped again. Each request goes to the worker with the fewest requests.

* No torch here: this process never touches the GPU, so nothing of it can break with it.
* A request that itself breaks the GPU ``MAX_LOST`` times is refused, so it cannot stop everyone else for ever.
* ``MAX_RESTARTS`` within ``RESTART_WINDOW`` seconds means a restart does not help: the server ends, as it did before.
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import sys
import tempfile
import time
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Optional, Sequence

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from .config import settings

logger = logging.getLogger(__name__)

LOST_HEADER = "x-gpu-lost"  # the worker's answer to the request that found the GPU gone
MAX_LOST = 3
MAX_RESTARTS = 5
RESTART_WINDOW = 600.0
BUSY_FOR = 5.0  # s that callers must have been waiting before a helper is started
IDLE_FOR = 300.0  # s without a request after which the helper is stopped
AGAIN_AFTER = 600.0  # s before another try when a helper did not start or kept failing
GPU_ROOM = 9.0  # GB of the GPU that must be free for a helper (it uses about 5.5)
RAM_ROOM = 6.0  # GB of memory that must be free (it uses about 3)
_HOP = {"host", "content-length", "connection", "transfer-encoding", "keep-alive"}


class Down(Exception):
    """There is no worker and there will be none."""


class Worker:
    """The GPU process: started, watched, and replaced when it ends."""

    def __init__(self, command: Optional[Sequence[str]] = None, pause: float = 10.0):
        self._dir = tempfile.TemporaryDirectory(prefix="omnivoice-")
        self.socket = str(Path(self._dir.name) / "worker.sock")
        self._command = [*(command or [sys.executable, "-m", "omnivoice_edu", "--worker"]), self.socket]
        self._pause = pause  # s before the second and later restarts, times their number
        self._ready = asyncio.Event()
        self._proc: Optional[asyncio.subprocess.Process] = None
        self._ends: deque[float] = deque(maxlen=MAX_RESTARTS)
        self._stopping = False
        self.failed: Optional[str] = None
        self.asked = 0  # requests it has now: the one it works on and those that wait in its queue
        self.last_asked = time.monotonic()
        self.restarts = 0
        self.last_restart: Optional[str] = None
        self.http = httpx.AsyncClient(
            transport=httpx.AsyncHTTPTransport(
                uds=self.socket, limits=httpx.Limits(max_connections=None, max_keepalive_connections=0)
            ),
            base_url="http://worker",
            timeout=None,
        )

    def is_ready(self) -> bool:
        return self._ready.is_set() and self._proc is not None and self._proc.returncode is None

    async def ready(self) -> None:
        """Wait for a worker that answers. Raises ``Down`` when there will be none."""
        while not self.is_ready():
            if self.failed:
                raise Down(self.failed)
            try:
                await asyncio.wait_for(self._ready.wait(), 1.0)
            except asyncio.TimeoutError:
                continue
            if not self.is_ready():  # it has just ended: ``keep`` clears the flag in a moment
                await asyncio.sleep(0.05)

    async def _start(self) -> bool:
        Path(self.socket).unlink(missing_ok=True)
        self._proc = await asyncio.create_subprocess_exec(*self._command)
        while self._proc.returncode is None:
            try:
                if (await self.http.get("/health", timeout=10)).status_code == 200:
                    self._ready.set()
                    return True
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.2)
        return False

    async def keep(self) -> None:
        """Start the worker and start another one each time it ends, until ``stop``."""
        first = True
        while not self._stopping:
            up = await self._start()
            if up:
                logger.info("The GPU process is ready (pid %s)", self._proc.pid)
            code = await self._proc.wait()
            self._ready.clear()
            if self._stopping:
                return
            if first and not up:
                self.failed = f"The GPU process did not start (exit {code})"
                return
            first = False
            now = time.monotonic()
            self._ends.append(now)
            self.restarts += 1
            self.last_restart = datetime.now().isoformat(timespec="seconds")
            recent = sum(now - t < RESTART_WINDOW for t in self._ends)
            if recent >= MAX_RESTARTS:
                self.failed = f"The GPU process ended {recent} times in {RESTART_WINDOW / 60:.0f} minutes (exit {code})"
                logger.error("%s: giving up", self.failed)
                return
            logger.warning("The GPU process ended (exit %s): starting a new one, waiting requests are kept", code)
            await asyncio.sleep(self._pause * (recent - 1))

    async def stop(self) -> None:
        self._stopping = True
        if self._proc and self._proc.returncode is None:
            self._proc.terminate()
            try:
                await asyncio.wait_for(self._proc.wait(), 20)
            except asyncio.TimeoutError:
                self._proc.kill()
        await self.http.aclose()
        self._dir.cleanup()


async def has_room() -> bool:
    """Whether the machine can carry a helper: GPU memory, memory, and a load the processors keep up with."""
    try:
        ask = ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]
        proc = await asyncio.create_subprocess_exec(
            *ask, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL
        )
        try:
            out, _ = await asyncio.wait_for(proc.communicate(), 10)
        except asyncio.TimeoutError:
            proc.kill()
            return False
        gpu = int(settings.device.partition(":")[2] or 0)
        gpu_free = float(out.decode().splitlines()[gpu]) / 1024
        memory = dict(line.split(":") for line in Path("/proc/meminfo").read_text().splitlines())
        free = float(memory["MemAvailable"].split()[0]) / 2**20
        load = os.getloadavg()[0] / (os.cpu_count() or 1)
    except (OSError, ValueError, IndexError, KeyError):  # no NVIDIA GPU, or not Linux: one worker is right
        return False
    return gpu_free >= GPU_ROOM and free >= RAM_ROOM and load <= 1.25


class Pool:
    """The first worker, always there, and a helper while it is needed."""

    def __init__(
        self,
        command: Optional[Sequence[str]] = None,
        pause: float = 10.0,
        most: int = 1,
        room=has_room,
        busy_for: float = BUSY_FOR,
        idle_for: float = IDLE_FOR,
    ):
        self._new = lambda: Worker(command, pause)
        self._most, self._room, self._busy_for, self._idle_for = most, room, busy_for, idle_for
        self._keepers: dict[Worker, asyncio.Task] = {}
        self._not_before = 0.0
        self.first = self._new()
        self.workers = [self.first]

    def start(self, worker: Worker) -> asyncio.Task:
        self._keepers[worker] = asyncio.create_task(worker.keep())
        return self._keepers[worker]

    async def pick(self) -> Worker:
        """The ready worker with the fewest requests. Raises ``Down`` when there will be none."""
        while True:
            ready = [w for w in self.workers if w.is_ready()]
            if ready:
                return min(ready, key=lambda w: w.asked)
            await self.first.ready()

    async def watch(self) -> None:
        """Start a helper when callers wait, stop it when nobody does."""
        busy, last = 0.0, time.monotonic()  # s that callers waited; a moment without one takes only half as much off
        while True:
            await asyncio.sleep(min(1.0, self._busy_for / 4))
            now = time.monotonic()
            step, last = now - last, now
            for w in self.workers[1:]:
                if w.failed:
                    logger.error("The helper is given up: %s", w.failed)
                    self._not_before = now + AGAIN_AFTER
                    await self._remove(w)
                elif w.is_ready() and not w.asked and now - w.last_asked > self._idle_for:
                    logger.info("The helper had no work for %.0f s: stopped", self._idle_for)
                    await self._remove(w)
            waiting = sum(w.asked for w in self.workers) > len(self.workers)
            busy = min(busy + step, self._busy_for) if waiting else max(busy - step / 2, 0.0)
            if len(self.workers) >= self._most or busy < self._busy_for or now < self._not_before:
                continue
            if not self.first.is_ready():  # it is being replaced: one thing at a time
                continue
            if not await self._room():
                self._not_before = time.monotonic() + 15 * min(1.0, self._busy_for)
                continue
            logger.info("Callers are waiting and there is room: starting a helper")
            helper = self._new()
            self.workers.append(helper)
            self.start(helper)

    async def _remove(self, worker: Worker) -> None:
        self.workers.remove(worker)  # first, so no request is given to it any more
        await worker.stop()
        self._keepers.pop(worker).cancel()

    async def stop(self) -> None:
        await asyncio.gather(*(w.stop() for w in self.workers))
        for task in self._keepers.values():
            task.cancel()


def _answer(r: httpx.Response) -> Response:
    headers = {k: v for k, v in r.headers.items() if k.lower() not in _HOP}
    return Response(r.content, status_code=r.status_code, headers=headers)


async def _caller_left(request: Request) -> None:
    while (await request.receive())["type"] != "http.disconnect":  # the body is read: only this is left to come
        pass


async def _unless_left(request: Request, work):
    """``work``'s result, or None when the caller closed the connection first (the worker then skips the request)."""
    job, left = asyncio.ensure_future(work), asyncio.ensure_future(_caller_left(request))
    try:
        await asyncio.wait({job, left}, return_when=asyncio.FIRST_COMPLETED)
        return await job if job.done() else None
    finally:
        for t in (job, left):
            t.cancel()
        await asyncio.gather(job, left, return_exceptions=True)


async def forward(request: Request) -> Response:
    pool: Pool = request.app.state.pool
    body = await request.body()
    path = request.url.path + (f"?{request.url.query}" if request.url.query else "")
    headers = [(k, v) for k, v in request.headers.items() if k.lower() not in _HOP]

    async def ask() -> Response:
        lost = 0
        while True:
            worker = await pool.pick()
            worker.asked += 1
            try:
                r = await worker.http.request(request.method, path, content=body, headers=headers)
            except httpx.TransportError:  # the worker ended under it, which is not this request's doing: ask the next one
                await asyncio.sleep(0.1)
                continue
            finally:
                worker.asked -= 1
                worker.last_asked = time.monotonic()
            if LOST_HEADER not in r.headers:
                return _answer(r)
            lost += 1
            if lost >= MAX_LOST:
                return JSONResponse({"detail": f"The GPU was lost {lost} times on this request: {r.text[:300]}"}, 500)
            logger.warning("%s: the GPU was lost, asked again after the restart", path)
            await asyncio.sleep(1.0)  # the worker leaves within half a second

    try:
        answer = await _unless_left(request, ask())
    except Down as e:
        return JSONResponse({"detail": str(e)}, 503)
    return answer or Response(status_code=499)


async def _report(worker: Worker) -> Optional[httpx.Response]:
    if worker.is_ready():
        try:
            return await worker.http.get("/health", timeout=8)
        except httpx.HTTPError:
            pass
    return None


async def health(request: Request) -> JSONResponse:
    """The first worker's own report, the queues of all workers together, and how often one was replaced. Answers at
    once, also during a restart."""
    pool: Pool = request.app.state.pool
    workers = list(pool.workers)
    answers = await asyncio.gather(*(_report(w) for w in workers))
    more = {
        "restarts": sum(w.restarts for w in workers),
        "last_restart": max((w.last_restart for w in workers if w.last_restart), default=None),
        "workers": [{"ready": w.is_ready(), "requests": w.asked, "restarts": w.restarts} for w in workers],
    }
    answer = next((r for r in answers if r is not None), None)
    if answer is not None:
        try:
            told = answer.json()
            queues = [r.json().get("queue") for r in answers if r is not None]
        except ValueError:
            told, queues = None, []
        if told is not None:
            queues = [q for q in queues if q]
            if len(queues) > 1:
                told["queue"] = {
                    "waiting": sum(q["waiting"] for q in queues),
                    "running": ", ".join(q["running"] for q in queues if q["running"]) or None,
                    "done": sum(q["done"] for q in queues),
                    "longest_wait_s": max(q["longest_wait_s"] for q in queues),
                }
            return JSONResponse({**told, **more}, answer.status_code)
    failed = pool.first.failed
    return JSONResponse({"status": "failed" if failed else "restarting", **more}, 503 if failed else 200)


def make_app(command: Optional[Sequence[str]] = None, pause: float = 10.0, most: Optional[int] = None, **how) -> Starlette:
    """``most``: how many workers at the same time, ``settings.workers`` when left out. ``how``: see ``Pool``."""

    @asynccontextmanager
    async def lifespan(app: Starlette):
        pool = app.state.pool = Pool(command, pause, settings.workers if most is None else most, **how)
        keeper = pool.start(pool.first)
        watcher = asyncio.create_task(pool.watch())

        def ended(task: asyncio.Task) -> None:  # no first worker any more: end, and the next caller starts a clean server
            if not pool.first._stopping:
                os.kill(os.getpid(), signal.SIGTERM)

        def watch_ended(task: asyncio.Task) -> None:
            if not task.cancelled() and task.exception():
                logger.error("No helper will be started or stopped any more", exc_info=task.exception())

        watcher.add_done_callback(watch_ended)
        try:
            await pool.first.ready()
            keeper.add_done_callback(ended)
            yield
        except Down as e:
            raise RuntimeError(str(e)) from None
        finally:
            watcher.cancel()
            await pool.stop()

    every = ["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"]
    return Starlette(
        routes=[Route("/health", health), Route("/{path:path}", forward, methods=every)], lifespan=lifespan
    )
