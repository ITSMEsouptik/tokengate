"""In-memory rate limits and token budgets.

Deliberately in-process: the service must run as a single instance.
Moving to several instances means moving this state to Redis.
"""
from __future__ import annotations

import time
from collections import deque
from datetime import datetime, timezone


class SlidingWindowLimiter:
    """Allows at most `limit` events per `window_s` seconds per subject.

    Invariant: every stored queue holds at least one event. The sweep relies on it.
    """

    def __init__(self, window_s: float = 60.0, clock=time.monotonic):
        self.window_s = window_s
        self.clock = clock
        self._events: dict[str, deque[float]] = {}
        self._last_sweep = clock()

    @property
    def size(self) -> int:
        """Subjects currently tracked (for tests and monitoring)."""
        return len(self._events)

    def allow(self, subject: str, limit: int) -> bool:
        now = self.clock()
        if now - self._last_sweep >= self.window_s:
            self._sweep(now)
        q = self._events.get(subject, deque())
        while q and now - q[0] >= self.window_s:
            q.popleft()  # trims the stored queue in place
        if not q:
            # Trimmed to empty: forget the subject now, or a refusal below would leave
            # an empty queue stored and break the invariant (the sweep reads q[-1]).
            self._events.pop(subject, None)
        if len(q) >= limit:
            return False
        q.append(now)
        self._events[subject] = q  # stored only once it holds an event
        return True

    def _sweep(self, now: float) -> None:
        # Forget subjects whose newest event is a full window old: their queue
        # would be empty on their next request anyway, so no decision changes.
        # O(subjects), but at most once per window, so cheap per request.
        self._events = {s: q for s, q in self._events.items() if now - q[-1] < self.window_s}
        self._last_sweep = now

    def retry_after(self, subject: str) -> int:
        q = self._events.get(subject)
        if not q:
            return 0
        return max(1, int(self.window_s - (self.clock() - q[0])) + 1)


class DailyBudget:
    """Counts spend in INR per subject per UTC day.

    A request first reserves its worst case (try_reserve), then either settles to
    the real cost or releases the hold. Reserved amounts count as spent, so requests
    running at the same time cannot all pass a check that only one of them fits.
    """

    def __init__(self, today=lambda: datetime.now(timezone.utc).date().isoformat()):
        self.today = today
        self._used: dict[tuple[str, str], float] = {}
        self._day = today()

    @property
    def size(self) -> int:
        """(subject, day) entries currently tracked (for tests and monitoring)."""
        return len(self._used)

    def used(self, subject: str) -> float:
        return self._used.get((subject, self.today()), 0.0)  # reading never creates an entry

    def remaining(self, subject: str, limit: float) -> float:
        return max(0.0, limit - self.used(subject))

    def _set(self, subject: str, value: float) -> None:
        day = self.today()
        if day != self._day:
            # A new UTC day: nothing reads earlier days again, so drop them.
            self._used = {k: v for k, v in self._used.items() if k[1] == day}
            self._day = day
        self._used[(subject, day)] = value

    def add(self, subject: str, amount: float) -> None:
        self._set(subject, self.used(subject) + max(0.0, amount))

    def try_reserve(self, subject: str, amount: float, limit: float) -> bool:
        # Check and hold with no await in between: on one event loop nothing else
        # can run between these lines, so the pair is atomic without a lock.
        if self.remaining(subject, limit) < amount:
            return False
        self.add(subject, amount)
        return True

    def release(self, subject: str, reserved: float) -> None:
        # Clamp at 0: a hold taken before midnight and released after it would
        # otherwise push the new day below zero and grant extra budget.
        self._set(subject, max(0.0, self.used(subject) - reserved))

    def settle(self, subject: str, reserved: float, actual: float) -> None:
        """Swap the reservation for the real cost of what the backend reported."""
        self.release(subject, reserved)
        self.add(subject, actual)
