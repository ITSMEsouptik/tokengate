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
