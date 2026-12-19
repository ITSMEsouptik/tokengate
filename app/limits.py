"""In-memory rate limits and token budgets.

Deliberately in-process: the service must run as a single instance.
Moving to several instances means moving this state to Redis.
"""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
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

    def _set(self, subject: str, value: float, day: str | None = None) -> None:
        day = day or self.today()
        if day > self._day:  # ISO dates sort by time: only a newer day drops the older ones
            # A new UTC day: nothing reads earlier days again, so drop them.
            self._used = {k: v for k, v in self._used.items() if k[1] == day}
            self._day = day
        self._used[(subject, day)] = value

    def add(self, subject: str, amount: float, day: str | None = None) -> None:
        """Add to `day` (default today): a reservation passes the day it checked, so a midnight
        between its check and its hold cannot file the hold under another day."""
        day = day or self.today()
        self._set(subject, self._used.get((subject, day), 0.0) + max(0.0, amount), day)

    def try_reserve(self, subject: str, amount: float, limit: float) -> bool:
        # Check and hold with no await in between: on one event loop nothing else
        # can run between these lines, so the pair is atomic without a lock.
        if self.remaining(subject, limit) < amount:
            return False
        self.add(subject, amount)
        return True

    def release(self, subject: str, reserved: float, day: str | None = None) -> None:
        """Give back a hold. One taken on an earlier `day` is not in today's total: taking it
        off here would erase another call's real spend today, so it does nothing."""
        today = self.today()  # one reading: a midnight in between cannot copy one day into another
        if day is not None and day != today:
            return
        # Clamp at 0 all the same, for callers that do not say which day the hold was taken.
        self._set(subject, max(0.0, self._used.get((subject, today), 0.0) - reserved), today)

    def settle(self, subject: str, reserved: float, actual: float, day: str | None = None) -> None:
        """Swap the reservation for the real cost of what the backend reported. The cost goes to
        today, when the call log records the call, so a restore after a restart agrees."""
        self.release(subject, reserved, day)
        self.add(subject, actual)  # its own single reading of today


def _this_month() -> tuple[int, int]:
    now = datetime.now(timezone.utc)
    return (now.year, now.month)


class MonthlyBudget:
    """One INR total of hosted spend per UTC calendar month, shared by every key.

    A limit of 0 or less means no ceiling: spend is still counted, nothing is refused.
    A new month starts at 0. A hold remembers the month it was taken in: releasing it in
    a later month leaves the new month alone, and settling it there adds only the real
    cost, which is when the call log records the call (its `ts`), so the restore agrees.
    """

    def __init__(self, limit: float = 0.0, month=_this_month):
        self.limit = limit
        self.month = month
        self._period = month()
        self._used = 0.0

    @property
    def enabled(self) -> bool:
        return self.limit > 0

    def period(self) -> tuple[int, int]:
        """The current (year, month); a change of month resets the total to 0."""
        current = self.month()
        if current != self._period:
            self._period, self._used = current, 0.0
        return current

    def used(self) -> float:
        self.period()
        return self._used

    def remaining(self) -> float:
        if not self.enabled:
            return math.inf
        return max(0.0, self.limit - self.used())

    def _left(self) -> float:
        """What is left of the month last read by period(), without reading the clock again."""
        return math.inf if not self.enabled else max(0.0, self.limit - self._used)

    def add(self, amount: float, period: tuple[int, int] | None = None) -> None:
        """Add to this month. A `period` that is no longer the current month adds nothing:
        that month's total is gone, and its hold was never in this one."""
        current = self.period()  # one reading; moves to a new month first if one has begun
        if (period or current) != current:
            return
        self._used += max(0.0, amount)

    def _hold(self, amount: float) -> None:
        """Hold against the month last read by period(), without reading the clock again."""
        self._used += max(0.0, amount)

    def release(self, reserved: float, period: tuple[int, int]) -> None:
        """Give back a hold taken in `period`. A hold from an earlier month is not in this
        month's total: taking it off here would grant extra budget, so it does nothing."""
        if self.period() != period:
            return
        self._used = max(0.0, self._used - reserved)

    def settle(self, reserved: float, actual: float, period: tuple[int, int]) -> None:
        """Swap a hold taken in `period` for the real cost. After a rollover the old hold is
        not in the new total, so only the real cost is added: never below 0."""
        self.release(reserved, period)
        self.add(actual)


@dataclass
class Reservation:
    """A call's worst case, held against its key's day and the shared month.

    Settle or release once; later calls do nothing. `month_amount` is the hosted part
    of the hold (0 for a local-only chain): local calls never count against the month.
    """

    daily: DailyBudget
    monthly: MonthlyBudget
    subject: str
    amount: float
    month_amount: float
    month: tuple[int, int]
    day: str
    done: bool = False

    def release(self) -> None:
        if self.done:
            return
        self.done = True
        self.daily.release(self.subject, self.amount, self.day)
        self.monthly.release(self.month_amount, self.month)

    def settle(self, actual: float, month_actual: float | None = None) -> None:
        """`actual` goes to the key's day; `month_actual` (default `actual`) to the month:
        0 when a local backend answered."""
        if self.done:
            return
        self.done = True
        self.daily.settle(self.subject, self.amount, actual, self.day)
        self.monthly.settle(self.month_amount, actual if month_actual is None else month_actual, self.month)


def reserve_hosted(
    daily: DailyBudget, monthly: MonthlyBudget, subject: str, amount: float, daily_limit: float,
    month_amount: float | None = None,
) -> Reservation | str:
    """Hold `amount` against the key's day and `month_amount` (default `amount`) against
    the shared month, or neither.

    Returns the Reservation, or the budget that refused: "daily" or "monthly".
    Synchronous on purpose: with no await between the checks and the holds, calls
    running at the same time cannot all pass a check only one of them fits.
    """
    month_amount = amount if month_amount is None else month_amount
    month, day = monthly.period(), daily.today()  # one reading each: check, hold and label agree
    if max(0.0, daily_limit - daily._used.get((subject, day), 0.0)) < amount:
        return "daily"
    if monthly._left() < month_amount:
        return "monthly"
    daily.add(subject, amount, day)
    monthly._hold(month_amount)  # the month just checked: no second clock reading in between
    return Reservation(daily, monthly, subject, amount, month_amount, month, day)
