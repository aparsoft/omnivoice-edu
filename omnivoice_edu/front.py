"""The process callers talk to. It holds every request and keeps a healthy GPU process (the *worker*) behind it.

Why two processes: on 21 Dec 2026 the GPU link of the server broke twice ("CUDA error: unknown error"). After such an
error CUDA fails on every later call of that process, whatever it does; only a new process can use the GPU again. The
server went on answering errors to everybody, with ``/health`` saying "ok", until someone restarted it by hand.

Now the worker (``api.py``) checks the GPU after a failed call. When the GPU is lost it leaves, this process starts a
new one, and the requests that were running or waiting are asked again in their order. The caller only waits longer.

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

logger = logging.getLogger(__name__)

LOST_HEADER = "x-gpu-lost"  # the worker's answer to the request that found the GPU gone
MAX_LOST = 3
MAX_RESTARTS = 5
RESTART_WINDOW = 600.0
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
    worker: Worker = request.app.state.worker
    body = await request.body()
    path = request.url.path + (f"?{request.url.query}" if request.url.query else "")
    headers = [(k, v) for k, v in request.headers.items() if k.lower() not in _HOP]

    async def ask() -> Response:
        lost = 0
        while True:
            await worker.ready()
            try:
                r = await worker.http.request(request.method, path, content=body, headers=headers)
            except httpx.TransportError:  # the worker ended under it, which is not this request's doing: ask the next one
                await asyncio.sleep(0.1)
                continue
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


async def health(request: Request) -> JSONResponse:
    """The worker's own report and how often it was replaced. Answers at once, also during a restart."""
    worker: Worker = request.app.state.worker
    more = {"restarts": worker.restarts, "last_restart": worker.last_restart}
    if worker.is_ready():
        try:
            r = await worker.http.get("/health", timeout=8)
            return JSONResponse({**r.json(), **more}, r.status_code)
        except (httpx.HTTPError, ValueError):
            pass
    return JSONResponse({"status": "failed" if worker.failed else "restarting", **more}, 503 if worker.failed else 200)


def make_app(command: Optional[Sequence[str]] = None, pause: float = 10.0) -> Starlette:
    @asynccontextmanager
    async def lifespan(app: Starlette):
        worker = app.state.worker = Worker(command, pause)
        keeper = asyncio.create_task(worker.keep())

        def ended(task: asyncio.Task) -> None:  # no worker any more: end, and the next caller starts a clean server
            if not worker._stopping:
                os.kill(os.getpid(), signal.SIGTERM)

        try:
            await worker.ready()
            keeper.add_done_callback(ended)
            yield
        except Down as e:
            raise RuntimeError(str(e)) from None
        finally:
            await worker.stop()
            keeper.cancel()

    every = ["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"]
    return Starlette(
        routes=[Route("/health", health), Route("/{path:path}", forward, methods=every)], lifespan=lifespan
    )
