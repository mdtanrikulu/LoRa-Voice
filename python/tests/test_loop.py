from __future__ import annotations

import logging
import threading

import pytest

from lora_voice.loop import EventLoop, Worker


def test_actions_run_in_order_of_time() -> None:
    loop = EventLoop()
    order: list[str] = []
    done = threading.Event()
    now = loop.now()
    loop.call_at(now + 0.05, lambda: (order.append("later"), done.set()))  # type: ignore[func-returns-value]
    loop.post(lambda: order.append("first"))
    loop.post(lambda: order.append("second"))
    loop.start()
    assert done.wait(5)
    assert order == ["first", "second", "later"]
    assert loop.now() >= now + 0.05
    loop.stop()


def test_loop_survives_failing_actions(caplog: pytest.LogCaptureFixture) -> None:
    loop = EventLoop()
    done = threading.Event()
    loop.post(lambda: 1 // 0)  # type: ignore[arg-type,return-value]
    loop.post(done.set)
    with caplog.at_level(logging.ERROR):
        loop.start()
        assert done.wait(5)
    loop.stop()
    assert "ZeroDivisionError" in caplog.text


def test_stopped_loop_drops_waiting_actions() -> None:
    loop = EventLoop()
    running, release = threading.Event(), threading.Event()
    done: list[str] = []

    def block() -> None:
        running.set()
        release.wait()

    loop.start()
    loop.post(block)
    assert running.wait(5)
    loop.post(lambda: done.append("waited"))
    threading.Timer(0.05, release.set).start()
    loop.stop()
    assert done == []
    EventLoop().stop()


def test_worker_refuses_work_beyond_its_capacity() -> None:
    worker = Worker("test", capacity=2)
    running, release = threading.Event(), threading.Event()
    done: list[int] = []

    def block() -> None:
        running.set()
        release.wait()

    assert worker.submit(block)
    assert running.wait(5)
    assert worker.submit(lambda: done.append(1))
    assert worker.submit(lambda: done.append(2))
    assert not worker.submit(lambda: done.append(3))
    release.set()
    finished = threading.Event()
    while not worker.submit(finished.set):
        pass
    assert finished.wait(5)
    assert done == [1, 2]
    worker.stop()


def test_stopping_a_worker_drops_what_is_waiting() -> None:
    worker = Worker("test", capacity=1)
    running, release = threading.Event(), threading.Event()

    def block() -> None:
        running.set()
        release.wait()

    worker.submit(block)
    assert running.wait(5)
    done: list[str] = []
    assert worker.submit(lambda: done.append("waited"))
    threading.Timer(0.05, release.set).start()
    worker.stop()
    assert done == []
