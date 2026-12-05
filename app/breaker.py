"""Per-backend health: a circuit breaker and a count of calls in flight.

Breaker states:
  closed     calls go through; `failures_to_open` failures in a row open it
  open       calls are skipped without waiting, until `cooldown_s` has passed
  half_open  one trial call goes through; success closes, failure opens again

In memory, like the limits: the gateway runs as one instance.
"""
from __future__ import annotations

import asyncio
import math
import time

from . import metrics

# Attempt outcomes that say the backend can't serve us. The same ones trigger fallback,
# except "http_4xx" other than 429: then the request is at fault and the backend answered.
# "auth_rejected" (our provider key refused) counts: a wrong key never fixes itself, so
# stop wasting calls on it. "empty_reply" doesn't: the backend answered (see router).
FAILURES = {"timeout", "connect_error", "bad_response", "bad_stream", "auth_rejected"}
STATE_VALUE = {"closed": 0, "open": 1, "half_open": 2}  # for the Prometheus gauge


def is_failure(outcome: str) -> bool:
    if outcome in FAILURES:
        return True
    if outcome.startswith("http_"):
        status = int(outcome.removeprefix("http_"))
        return status == 429 or status >= 500
    return False


class BackendHealth:
    def __init__(self, name: str, failures_to_open: int = 5, cooldown_s: float = 30.0,
                 max_in_flight: int | None = None, clock=time.monotonic):
        self.name = name
        self.failures_to_open = failures_to_open
        self.cooldown_s = cooldown_s
        self.max_in_flight = max_in_flight
        self.clock = clock
        self.state = "closed"
        self.failures = 0  # in a row
        self.opened_at = 0.0
        self.trial_running = False
        self.in_flight = 0
        # Set (and replaced) by release(), so callers waiting for a slot wake up. Created
        # lazily: the health object is built before the event loop runs.
        self._slot_freed: asyncio.Event | None = None
        self._set_state("closed")

    def admit(self) -> tuple[str | None, bool]:
        """Called before a call: (skip reason or None, is this the half-open trial?).

        On None the call goes ahead and counts as in flight until release().
        """
        if self.state == "open" and self.clock() - self.opened_at >= self.cooldown_s:
            self._set_state("half_open")
            # A fresh trial slot. A flag left from an earlier half-open period (a late result
            # closed the breaker while that trial still ran, then it opened again) would
            # otherwise block this period's trial until the old call ends: up to its timeout.
            self.trial_running = False
        if self.state == "open" or (self.state == "half_open" and self.trial_running):
            return "breaker_open", False
        # A full queue is checked after the breaker: a busy backend is not a broken one,
        # so it never counts as a failure below.
        if self.max_in_flight is not None and self.in_flight >= self.max_in_flight:
            return "queue_full", False
        trial = self.state == "half_open"
        self.trial_running = self.trial_running or trial  # only this call tests the backend
        self.in_flight += 1
        metrics.IN_FLIGHT.labels(self.name).set(self.in_flight)
        return None, trial

    def record(self, outcome: str, trial: bool = False) -> None:
        """The call's verdict on the backend: "ok", an attempt outcome, or "cancelled".

        `trial` comes from admit(). Only the trial's own result may end the trial: a slow
        call admitted before the breaker opened can finish while a trial is running.
        """
        if trial:
            self.trial_running = False
        if outcome == "cancelled":
            return  # says nothing about the backend; a cancelled trial frees the slot
        if is_failure(outcome):
            self.failures += 1
            # Open (again) only on news: the trial failing, or the limit reached while closed.
            # A call admitted earlier that fails while the breaker is already open or testing
            # says nothing new, so it doesn't restart the cooldown or cut the trial short.
            if trial or (self.state == "closed" and self.failures >= self.failures_to_open):
                self.opened_at = self.clock()
                self._set_state("open")
        else:
            # Any answer, even a 4xx, shows the backend is up.
            self.failures = 0
            self._set_state("closed")

    def release(self) -> None:
        """Called when the call is over. For a stream that is when it closes, not the first token."""
        self.in_flight -= 1
        metrics.IN_FLIGHT.labels(self.name).set(self.in_flight)
        freed, self._slot_freed = self._slot_freed, None
        if freed is not None:
            freed.set()  # wakes every waiter; they race for the slot in admit()

    async def wait_for_slot(self, deadline: float) -> bool:
        """Wait until fewer than max_in_flight calls run, or until `deadline` (loop time).

        True when a slot looks free: the caller must still win it with admit(), and wait
        again if another caller took it first.
        """
        loop = asyncio.get_running_loop()
        while self.max_in_flight is not None and self.in_flight >= self.max_in_flight:
            if self._slot_freed is None:
                self._slot_freed = asyncio.Event()
            try:
                # A deadline already past times out at once.
                await asyncio.wait_for(self._slot_freed.wait(), deadline - loop.time())
            except TimeoutError:
                return False
        return True

    def skipping(self) -> bool:
        """Would admit() skip this backend for its breaker right now? Changes nothing."""
        if self.state == "open":
            return self.clock() - self.opened_at < self.cooldown_s
        return self.state == "half_open" and self.trial_running

    def retry_after(self) -> int:
        """Seconds until this backend may be tried again (at least 1)."""
        if self.state == "open":
            return max(1, math.ceil(self.cooldown_s - (self.clock() - self.opened_at)))
        return 1

    def _set_state(self, state: str) -> None:
        self.state = state
        metrics.BREAKER_STATE.labels(self.name).set(STATE_VALUE[state])
