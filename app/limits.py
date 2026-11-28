"""In-memory rate limits and token budgets.

Deliberately in-process: the service runs as a single Cloud Run instance
(max-instances=1). Moving to several instances means moving this state to Redis.
"""
from __future__ import annotations

import time
from collections import defaultdict, deque
from datetime import datetime, timezone


class SlidingWindowLimiter:
    """Allows at most `limit` events per `window_s` seconds per subject."""

    def __init__(self, window_s: float = 60.0, clock=time.monotonic):
        self.window_s = window_s
        self.clock = clock
        self._events: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, subject: str, limit: int) -> bool:
        now = self.clock()
        q = self._events[subject]
        while q and now - q[0] >= self.window_s:
            q.popleft()
        if len(q) >= limit:
            return False
        q.append(now)
        return True

    def retry_after(self, subject: str) -> int:
        q = self._events.get(subject)
        if not q:
            return 0
        return max(1, int(self.window_s - (self.clock() - q[0])) + 1)


class DailyTokenBudget:
    """Counts tokens per subject per UTC day."""

    def __init__(self, today=lambda: datetime.now(timezone.utc).date().isoformat()):
        self.today = today
        self._used: dict[tuple[str, str], int] = defaultdict(int)

    def used(self, subject: str) -> int:
        return self._used[(subject, self.today())]

    def remaining(self, subject: str, limit: int) -> int:
        return max(0, limit - self.used(subject))

    def add(self, subject: str, tokens: int) -> None:
        self._used[(subject, self.today())] += max(0, tokens)
