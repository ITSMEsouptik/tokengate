import random

from app.limits import DailyTokenBudget, SlidingWindowLimiter


def test_window_slides():
    now = [0.0]
    lim = SlidingWindowLimiter(window_s=60, clock=lambda: now[0])
    assert lim.allow("k", 2) and lim.allow("k", 2)
    assert not lim.allow("k", 2)
    now[0] = 61
    assert lim.allow("k", 2)


def test_budget_resets_on_new_day():
    day = ["2026-11-28"]
    b = DailyTokenBudget(today=lambda: day[0])
    b.add("k", 90)
    assert b.remaining("k", 100) == 10
    day[0] = "2026-11-29"
    assert b.remaining("k", 100) == 100


def test_idle_subjects_are_evicted_after_a_window():
    now = [0.0]
    lim = SlidingWindowLimiter(window_s=60, clock=lambda: now[0])
    for i in range(1000):  # e.g. a burst of one-off visitor IPs
        lim.allow(f"ip-{i}", 5)
    assert lim.size == 1000
    now[0] = 61
    lim.allow("new", 5)  # the first call after a full window sweeps
    assert lim.size == 1


def test_active_subjects_survive_the_sweep_and_keep_their_limit():
    now = [0.0]
    lim = SlidingWindowLimiter(window_s=60, clock=lambda: now[0])
    lim.allow("idle", 2)
    now[0] = 30
    assert lim.allow("busy", 2) and lim.allow("busy", 2)
    now[0] = 61  # "idle" is a full window old, "busy" only 31 s
    assert not lim.allow("busy", 2)  # still limited: its events were kept
    assert lim.size == 1


def test_refused_requests_do_not_create_entries():
    lim = SlidingWindowLimiter(window_s=60, clock=lambda: 0.0)
    assert not lim.allow("blocked", 0)
    assert lim.size == 0


def test_old_days_are_dropped_from_the_budget():
    day = ["2026-11-28"]
    b = DailyTokenBudget(today=lambda: day[0])
    for i in range(100):
        b.add(f"key-{i}", 10)
    assert b.size == 100
    day[0] = "2026-11-29"
    b.add("key-0", 5)  # the first write of a new day drops the old one
    assert b.size == 1
    assert b.remaining("key-0", 100) == 95


def test_reading_the_budget_does_not_create_entries():
    b = DailyTokenBudget(today=lambda: "2026-11-28")
    assert b.remaining("never-used", 100) == 100
    assert b.size == 0


def test_refusal_that_empties_a_queue_does_not_crash_the_sweep():
    # Two keys share a policy name (so one queue); one of them has rpm 0. Found on 2026-11-30:
    # the refused rpm-0 call trimmed the shared queue to empty and left it stored, and the
    # next sweep's q[-1] raised IndexError on every call until restart.
    now = [0.0]
    lim = SlidingWindowLimiter(window_s=60, clock=lambda: now[0])
    now[0] = 10
    assert lim.allow("team", 10)  # team's only event is at t=10
    now[0] = 65
    assert lim.allow("other", 10)  # sweep at 65 keeps team (55 s old)
    now[0] = 71
    assert not lim.allow("team", 0)  # no sweep due; trims team's expired event, refused
    assert lim.size == 1  # the emptied subject is gone, not stored as an empty queue
    now[0] = 130
    assert lim.allow("other", 10)  # next sweep must not crash
    assert lim.allow("team", 10)


def test_no_empty_queue_is_ever_stored_under_random_traffic():
    # The invariant the sweep relies on, checked after every call rather than at one
    # hand-picked timeline (a single timeline passes even with the bug if shifted a little).
    for seed in range(5):
        rng = random.Random(seed)
        now = [0.0]
        lim = SlidingWindowLimiter(window_s=60, clock=lambda now=now: now[0])  # bind this seed's clock
        for _ in range(5_000):
            now[0] += rng.choice([0, 0.5, 5, 30, 61])
            lim.allow(rng.choice(["a", "b", "c", "d"]), rng.choice([0, 1, 2, 5]))
            assert all(lim._events.values()), f"empty queue stored (seed {seed})"
