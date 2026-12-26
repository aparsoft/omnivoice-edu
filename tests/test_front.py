"""The front process: a lost GPU process is replaced and nobody's request is lost. No GPU needed.

Run: python -m tests.test_front            (add ``--gpu`` for one more: a real CUDA error, about 1 GB of GPU memory)
"""

import signal
import socket
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]

# A stand-in for api.py: the same queue and the same GpuLost handler, and work that is told how to fail.
WORKER = """
import asyncio, os, sys, time
sys.path.insert(0, {root!r})
import torch, uvicorn
from pathlib import Path
from fastapi import FastAPI, Request
from omnivoice_edu import api, turns as t
from omnivoice_edu.__main__ import end_with_parent
end_with_parent()
box = Path({box!r}); real = {real!r}
with open(box / "starts", "a") as f: f.write("x")
if (box / "never").exists(): sys.exit(3)
app = FastAPI(exception_handlers={{t.GpuLost: api._gpu_lost_handler}})
broken = []
if not real:
    t.gpu_is_lost = lambda: bool(broken)

def work(n, how):
    with open(box / "log", "a") as f: f.write(f"{{n}} ")
    once = box / f"done-{{n}}"
    if how == "always" or (how in ("once", "die") and not once.exists()):
        once.touch()
        if how == "die": os._exit(9)
        if real:
            x = torch.zeros(4, device="cuda")
            x[torch.tensor([99], device="cuda")] += 1  # out of range: CUDA fails for good in this process
            torch.cuda.synchronize()
        broken.append(1)
        raise RuntimeError("CUDA error: unknown error")
    if how == "bad": raise ValueError("bad recording")
    time.sleep(0.4 if how == "slow" else 0.05)
    return float((torch.ones(8, device="cuda") * 2).sum()) if real else n

@app.post("/work/{{n}}")
async def do(n: int, request: Request, how: str = ""):
    body = await request.body()
    try:
        return {{"n": n, "got": await t.turns.run("work", request, work, n, how), "body": len(body), "pid": os.getpid()}}
    except ValueError as e:
        return api.JSONResponse({{"detail": str(e)}}, 400)

@app.get("/health")
async def health(): return {{"status": "ok", "pid": os.getpid()}}
uvicorn.run(app, uds=sys.argv[-1], log_level="warning")
"""


class _Server:
    def __init__(self, never=False, real=False, app="pause=0"):
        self.never, self.real, self.app = never, real, app

    def __enter__(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.box = Path(self.tmp.name)
        if self.never:
            (self.box / "never").touch()
        (self.box / "worker.py").write_text(WORKER.format(root=str(ROOT), box=self.tmp.name, real=self.real))
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}"
        code = (
            "import asyncio, sys, uvicorn; from omnivoice_edu.front import make_app\n"
            "async def yes(): return True\n"
            "async def no(): return False\n"
            f"uvicorn.run(make_app([sys.executable, {str(self.box / 'worker.py')!r}], {self.app}), "
            f"host='127.0.0.1', port={self.port}, log_level='warning')"
        )
        self.err = open(self.box / "err", "w")
        self.proc = subprocess.Popen([sys.executable, "-c", code], cwd=ROOT, stdout=self.err, stderr=self.err)
        end = time.monotonic() + 60
        while time.monotonic() < end and self.proc.poll() is None:
            try:
                requests.get(self.url + "/health", timeout=2)
                break
            except requests.ConnectionError:
                time.sleep(0.1)
        return self

    def __exit__(self, *_):
        if self.proc.poll() is None:
            self.proc.terminate()
            self.proc.wait(30)
        self.err.close()
        self.tmp.cleanup()

    def ask(self, n, how="", timeout=90):
        return requests.post(f"{self.url}/work/{n}", params={"how": how}, data=b"abc", timeout=timeout)

    def health(self):
        return requests.get(self.url + "/health", timeout=5).json()

    def starts(self):
        return len((self.box / "starts").read_text())


def _lost_once_while_many_wait(real):
    with _Server(real=real) as s:
        before = s.health()["pid"]
        with ThreadPoolExecutor(12) as pool:
            jobs = [pool.submit(s.ask, n, "once" if n == 3 else "") for n in range(12)]
            seen = set()
            while not all(j.done() for j in jobs):
                seen.add(s.health()["status"])  # answers at once, also during the restart
                time.sleep(0.05)
        answers = [j.result() for j in jobs]
        assert [a.status_code for a in answers] == [200] * 12, [a.text for a in answers]
        assert all(a.json()["got"] == (16.0 if real else n) and a.json()["body"] == 3 for n, a in enumerate(answers))
        after = s.health()
        assert after["restarts"] == 1 and after["pid"] != before and after["last_restart"], after
        assert "restarting" in seen, seen


def test_a_lost_gpu_costs_nobody_their_answer():
    _lost_once_while_many_wait(real=False)


def test_a_worker_that_dies_without_a_word_is_replaced_too():
    with _Server() as s:
        assert s.ask(1, "die").json()["got"] == 1
        assert s.health()["restarts"] == 1


def test_a_request_that_always_breaks_the_gpu_is_refused_and_the_next_one_is_served():
    with _Server() as s:
        r = s.ask(1, "always")
        assert r.status_code == 500 and "lost 3 times" in r.json()["detail"], r.text
        assert s.ask(2).json()["got"] == 2


def test_an_ordinary_error_is_passed_on_and_restarts_nothing():
    with _Server() as s:
        r = s.ask(1, "bad")
        assert r.status_code == 400 and r.json() == {"detail": "bad recording"}
        assert s.health()["restarts"] == 0 and s.starts() == 1


def test_a_caller_that_left_is_skipped():
    with _Server() as s:
        with ThreadPoolExecutor(8) as pool:
            busy = [pool.submit(s.ask, n) for n in range(100, 130)]
            try:
                s.ask(7, timeout=0.2)
            except requests.Timeout:
                pass
            assert all(b.result().status_code == 200 for b in busy)
        time.sleep(0.3)
        assert " 7 " not in " " + (s.box / "log").read_text()


def test_it_gives_up_after_five_restarts_that_did_not_help():
    with _Server() as s:
        s.ask(1, "always")
        s.ask(2, "always")
        s.proc.wait(30)
        assert s.starts() == 5, s.starts()


def test_a_worker_that_never_starts_ends_the_server():
    with _Server(never=True) as s:
        assert s.proc.wait(30) != 0 and s.starts() == 1


HELPED = "pause=0, most=2, room=yes, busy_for=0.4, idle_for=1.5"


def _crowd(s, n=30, how="slow"):
    """(status codes, the pids that answered, the most workers seen) of ``n`` requests at once."""
    with ThreadPoolExecutor(n) as pool:
        jobs, most = [pool.submit(s.ask, k, how) for k in range(n)], 0
        while not all(j.done() for j in jobs):
            most = max(most, len(s.health()["workers"]))
            time.sleep(0.05)
    answers = [j.result() for j in jobs]
    assert all(a.json().get("n", k) == k for k, a in enumerate(answers))
    return [a.status_code for a in answers], {a.json().get("pid") for a in answers}, most


def test_a_helper_comes_when_callers_wait_and_leaves_when_nobody_does():
    with _Server(app=HELPED) as s:
        assert len(s.health()["workers"]) == 1
        with ThreadPoolExecutor(6) as pool:  # six callers, each asks again when it is answered
            got = list(pool.map(lambda c: [s.ask(k, "slow").json()["pid"] for k in range(12)], range(6)))
        assert len({p for pids in got for p in pids}) == 2 and s.starts() == 2
        helper = ({p for pids in got for p in pids} - {s.health()["pid"]}).pop()
        end = time.monotonic() + 20
        while len(s.health()["workers"]) > 1 and time.monotonic() < end:
            time.sleep(0.1)
        time.sleep(0.5)
        assert len(s.health()["workers"]) == 1 and not Path(f"/proc/{helper}").exists()
        assert s.ask(1).status_code == 200


def test_no_helper_without_room_or_when_one_worker_is_the_limit():
    for app in (HELPED.replace("yes", "no"), HELPED.replace("most=2", "most=1")):
        with _Server(app=app) as s:
            codes, pids, most = _crowd(s, 10)
            assert codes == [200] * 10 and len(pids) == 1 and most == 1 and s.starts() == 1


def test_with_two_workers_a_lost_gpu_still_costs_nobody_their_answer():
    with _Server(app=HELPED) as s:
        _crowd(s, 10)
        with ThreadPoolExecutor(12) as pool:
            jobs = [pool.submit(s.ask, n, "die" if n == 50 else "once" if n == 53 else "slow") for n in range(48, 60)]
        answers = [j.result() for j in jobs]
        assert [a.status_code for a in answers] == [200] * 12, [a.text for a in answers]
        assert [a.json()["n"] for a in answers] == list(range(48, 60))


def test_no_worker_is_left_behind():
    for how in (signal.SIGTERM, signal.SIGKILL):
        with _Server() as s:
            pid = s.health()["pid"]
            s.proc.send_signal(how)
            s.proc.wait(30)
            end = time.monotonic() + 15
            while Path(f"/proc/{pid}").exists() and time.monotonic() < end:
                time.sleep(0.1)
            assert not Path(f"/proc/{pid}").exists(), how


if __name__ == "__main__":
    from tests.runner import run_tests

    if "--gpu" in sys.argv:

        def test_a_real_cuda_error_costs_nobody_their_answer():
            _lost_once_while_many_wait(real=True)

    run_tests(globals())
