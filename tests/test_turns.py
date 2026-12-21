"""The GPU queue: order, callers that left, a full GPU. No GPU needed.

Run: python -m tests.test_turns
"""

import asyncio
import threading
import time

import torch

from omnivoice_edu.errors import CallerGone, GpuBusy
from omnivoice_edu.turns import Turns


class _Caller:
    def __init__(self, gone=False):
        self.gone = gone

    async def is_disconnected(self):
        return self.gone


def test_served_in_order_and_one_at_a_time():
    order, inside, most = [], [0], [0]
    guard = threading.Lock()

    def work(n):
        with guard:
            inside[0] += 1
            most[0] = max(most[0], inside[0])
        time.sleep(0.005)
        order.append(n)
        with guard:
            inside[0] -= 1
        return n

    async def go():
        t = Turns(gpu_wait=1)
        out = await asyncio.gather(*(t.run("x", None, work, n) for n in range(60)))  # more than anyio's 40 threads
        assert out == list(range(60)) and t.state()["done"] == 60 and t.waiting == 0 and t.running is None

    asyncio.run(go())
    assert order == list(range(60)), order
    assert most[0] == 1


def test_the_event_loop_stays_free_while_many_wait():
    async def go():
        t = Turns(gpu_wait=1)
        jobs = [asyncio.create_task(t.run("x", None, time.sleep, 0.01)) for _ in range(50)]
        await asyncio.sleep(0.02)
        came = time.monotonic()
        await asyncio.sleep(0)
        assert time.monotonic() - came < 0.01 and t.waiting > 30
        await asyncio.gather(*jobs)

    asyncio.run(go())


def test_a_caller_that_left_is_skipped_and_the_next_is_served():
    ran = []

    async def go():
        t = Turns(gpu_wait=1)
        first = asyncio.create_task(t.run("x", _Caller(), time.sleep, 0.03))
        await asyncio.sleep(0.005)
        gone = asyncio.create_task(t.run("x", _Caller(gone=True), ran.append, "gone"))
        here = asyncio.create_task(t.run("x", _Caller(), ran.append, "here"))
        await first
        try:
            await gone
            raise AssertionError("a caller that left was served")
        except CallerGone:
            pass
        await here

    asyncio.run(go())
    assert ran == ["here"]


def test_a_full_gpu_is_waited_for():
    tries = []

    def work():
        tries.append(1)
        if len(tries) < 3:
            raise torch.OutOfMemoryError("full")
        return "done"

    assert asyncio.run(Turns(gpu_wait=5, retry_every=0.01).run("x", None, work)) == "done"
    assert len(tries) == 3


def test_a_gpu_that_stays_full_fails_by_name_and_frees_the_queue():
    def full():
        raise torch.OutOfMemoryError("full")

    async def go():
        t = Turns(gpu_wait=0.05, retry_every=0.01)
        try:
            await t.run("word times", None, full)
            raise AssertionError("no error")
        except GpuBusy as e:
            assert "word times" in str(e)
        assert await t.run("x", None, lambda: 7) == 7

    asyncio.run(go())


def test_a_failed_job_frees_the_queue():
    async def go():
        t = Turns(gpu_wait=1)
        try:
            await t.run("x", None, lambda: 1 / 0)
            raise AssertionError("no error")
        except ZeroDivisionError:
            pass
        assert await t.run("x", None, lambda: 7) == 7

    asyncio.run(go())


def test_a_cancelled_request_keeps_the_gpu_until_its_work_ends():
    done = []

    def slow():
        time.sleep(0.05)
        done.append("slow")

    async def go():
        t = Turns(gpu_wait=1)
        a = asyncio.create_task(t.run("x", None, slow))
        await asyncio.sleep(0.01)
        b = asyncio.create_task(t.run("x", None, done.append, "next"))
        a.cancel()
        await asyncio.gather(a, b, return_exceptions=True)

    asyncio.run(go())
    assert done == ["slow", "next"], done


def test_a_lost_gpu_stops_the_queue_and_an_ordinary_error_does_not():
    from omnivoice_edu import turns as module
    from omnivoice_edu.errors import GpuLost

    def fails():
        raise RuntimeError("CUDA error: unknown error")

    async def go():
        t = Turns(gpu_wait=1)
        module.gpu_is_lost = lambda: False
        try:
            await t.run("x", None, fails)
            raise AssertionError("no error")
        except RuntimeError as e:
            assert not isinstance(e, GpuLost)
        assert await t.run("x", None, lambda: 5) == 5  # the queue goes on
        module.gpu_is_lost = lambda: True
        try:
            await t.run("x", None, fails)
            raise AssertionError("no error")
        except GpuLost as e:
            assert "unknown error" in str(e)
        try:  # nobody is served by a process whose GPU is gone
            await asyncio.wait_for(t.run("x", None, lambda: 5), 0.1)
            raise AssertionError("served")
        except asyncio.TimeoutError:
            pass

    before = module.gpu_is_lost
    try:
        asyncio.run(go())
    finally:
        module.gpu_is_lost = before


if __name__ == "__main__":
    from tests.runner import run_tests

    run_tests(globals())
