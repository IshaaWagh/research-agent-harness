"""The run budget: limits, wrap-up and hard stops, with a fake clock."""

import pytest

from questbunny_harness.budget import Budget, Limits


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def make(**limits):
    clock = Clock()
    budget = Budget(Limits(**limits), clock=clock)
    budget.start()
    return budget, clock


def test_defaults_are_the_agreed_limits():
    limits = Limits()
    assert (limits.max_searches, limits.max_reads, limits.max_model_calls, limits.max_seconds) == (8, 6, 20, 600)
    assert limits.reserve_calls == 4  # one finish, the claim check and two corrections


@pytest.mark.parametrize(
    "bad",
    [
        {"max_searches": 0},
        {"max_reads": -1},
        {"max_model_calls": 3},  # not above the reserve
        {"max_seconds": 0},
        {"max_seconds": 100.0},  # not above the reserved 120 s
        {"max_tokens": 0},
    ],
)
def test_invalid_limits_are_rejected(bad):
    with pytest.raises(ValueError):
        Limits(**bad)


def test_nothing_is_wrapped_up_at_the_start():
    budget, _ = make()
    assert budget.wrap_up_reason() is None and budget.hard_stop_reason() is None


def test_wrap_up_starts_when_only_the_reserved_calls_are_left():
    budget, _ = make(max_model_calls=10)
    for _ in range(5):
        budget.note_call(None)
    assert budget.wrap_up_reason() is None
    budget.note_call(None)  # 6 used; 4 left for finish, the claim check and corrections
    assert "model-call budget" in budget.wrap_up_reason()
    assert budget.wrap_up and budget.stopped is None


def test_the_call_limit_is_a_hard_stop_only_when_asked_for():
    budget, _ = make(max_model_calls=5, reserve_calls=1)
    for _ in range(5):
        budget.note_call(None)
    assert budget.hard_stop_reason(include_calls=False) is None
    assert "model-call limit" in budget.hard_stop_reason()


def test_time_triggers_wrap_up_then_stop():
    budget, clock = make(max_seconds=300.0, reserve_seconds=60.0)
    clock.now += 239
    assert budget.wrap_up_reason() is None
    clock.now += 2
    assert "time budget" in budget.wrap_up_reason()
    assert budget.hard_stop_reason() is None
    clock.now += 60
    assert "time limit" in budget.hard_stop_reason()
    assert budget.exhausted_reason() == budget.stopped


def test_the_clock_does_not_run_before_start():
    clock = Clock()
    budget = Budget(Limits(), clock=clock)
    clock.now += 10_000
    assert budget.elapsed == 0 and budget.hard_stop_reason() is None


def test_tokens_are_added_up_and_limit_the_run():
    budget, _ = make(max_tokens=1000)
    budget.note_call({"input_tokens": 500, "output_tokens": 100})
    assert budget.total_tokens == 600 and budget.wrap_up_reason() is None
    budget.note_call({"input_tokens": 250})
    assert "token budget" in budget.wrap_up_reason()  # 850 is over 80%
    budget.note_call({"input_tokens": 200})
    assert "token limit" in budget.hard_stop_reason()


def test_tokens_are_unreported_when_gemini_gives_no_usage():
    budget, _ = make()
    budget.note_call(None)
    snap = budget.snapshot()
    assert snap["input_tokens"] is None and snap["model_calls"] == 1


def test_the_first_reason_is_remembered():
    budget, clock = make(max_model_calls=10)
    for _ in range(7):
        budget.note_call(None)
    first = budget.wrap_up_reason()
    clock.now += 590
    budget.wrap_up_reason()
    assert budget.wrap_up == first
