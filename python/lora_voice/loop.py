"""The threads a node runs on.

All decisions are taken on one thread, the event loop, so the node's state needs
no locks. Slow work, which is sending and speaking, happens on workers.
"""

from __future__ import annotations

import contextlib
import heapq
import itertools
import logging
import queue
import threading
import time
from collections.abc import Callable
from typing import Protocol, TypeAlias

logger = logging.getLogger(__name__)

# The profile exchange has periods of up to a week, which must not stand still while
# the computer sleeps. time.monotonic() does on Linux and macOS.
_CLOCK = getattr(time, "CLOCK_BOOTTIME", getattr(time, "CLOCK_MONOTONIC", None))

Action: TypeAlias = Callable[[], None]


class Scheduler(Protocol):
    """Runs actions one at a time, now or later."""

    def now(self) -> float: ...

    def post(self, action: Action) -> None: ...

    def call_at(self, when: float, action: Action) -> None: ...


class Executor(Protocol):
    """Runs slow actions in order."""

    def submit(self, action: Action) -> bool:
        """Queue an action, or return ``False`` if too many are waiting."""
        ...


class EventLoop:
    """A :class:`Scheduler` on its own thread."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._actions: list[tuple[float, int, Action]] = []
        self._order = itertools.count()
        self._stopping = False
        self._thread = threading.Thread(target=self._run, name="lora-voice-loop", daemon=True)

    def now(self) -> float:
        return time.monotonic() if _CLOCK is None else time.clock_gettime(_CLOCK)

    def post(self, action: Action) -> None:
        self.call_at(self.now(), action)

    def call_at(self, when: float, action: Action) -> None:
        with self._condition:
            heapq.heappush(self._actions, (when, next(self._order), action))
            self._condition.notify()

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        """End the thread. Actions that have not started are dropped."""
        with self._condition:
            self._stopping = True
            self._condition.notify()
        if self._thread.is_alive():
            self._thread.join()

    def _run(self) -> None:
        while (action := self._next()) is not None:
            _run_safely(action)

    def _next(self) -> Action | None:
        with self._condition:
            while not self._stopping:
                if not self._actions:
                    self._condition.wait()
                elif (delay := self._actions[0][0] - self.now()) > 0:
                    self._condition.wait(min(delay, threading.TIMEOUT_MAX))
                else:
                    return heapq.heappop(self._actions)[2]
            return None


class Worker:
    """An :class:`Executor` with one thread and a bounded queue."""

    def __init__(self, name: str, capacity: int) -> None:
        self._queue: queue.Queue[Action] = queue.Queue(capacity)
        self._stopping = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"lora-voice-{name}", daemon=True)
        self._thread.start()

    def submit(self, action: Action) -> bool:
        try:
            self._queue.put_nowait(action)
        except queue.Full:
            return False
        return True

    def stop(self, timeout: float | None = None) -> None:
        """Finish the current action and drop the others."""
        self._stopping.set()
        # Wakes the thread. If the queue is full, it is not waiting.
        with contextlib.suppress(queue.Full):
            self._queue.put_nowait(lambda: None)
        self._thread.join(timeout)

    def _run(self) -> None:
        while not self._stopping.is_set():
            action = self._queue.get()
            if not self._stopping.is_set():
                _run_safely(action)


def _run_safely(action: Action) -> None:
    """Keep the thread alive whatever happens in one action."""
    try:
        action()
    except Exception:
        logger.exception("unexpected error")
