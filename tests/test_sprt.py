import itertools
import math
import random

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from goldprobe.sprt import Sprt

TEST = Sprt(0.9, 0.75, 0.05, 0.05)


def test_thresholds_and_steps():
    assert TEST.step_correct == pytest.approx(math.log(0.75 / 0.9))
    assert TEST.step_wrong == pytest.approx(math.log(0.25 / 0.1))
    assert TEST.fail_at == pytest.approx(math.log(0.95 / 0.05))
    assert TEST.pass_at == pytest.approx(math.log(0.05 / 0.95))
    assert TEST.llr(10, 3) == pytest.approx(3 * TEST.step_wrong + 7 * TEST.step_correct)
    # ceil(2.944 / 0.1823) = 17 correct in a row, ceil(2.944 / 0.9163) = 4 wrong in a row.
    assert TEST.shortest_pass == 17
    assert TEST.shortest_fail == 4
    assert TEST.decide(17, 0) == "pass"
    assert TEST.decide(16, 0) is None
    assert TEST.decide(4, 4) == "fail"
    assert TEST.decide(3, 3) is None


def test_run_stops_at_the_first_decision():
    run = TEST.run([True] * 30)
    assert (run.decision, run.items, run.wrong, run.seen) == ("pass", 17, 0, 30)
    assert run.to_pass is None and run.to_fail is None
    run = TEST.run([True, False, False, True, False, False, True, True])
    assert (run.decision, run.items, run.wrong) == ("fail", 6, 4)
    assert run.llr >= TEST.fail_at
    # A later run of mistakes does not change a decision already reached.
    assert TEST.run([True] * 17 + [False] * 10).decision == "pass"


def test_undecided_run_reports_what_would_settle_it():
    outcomes = [True] * 10 + [False]
    run = TEST.run(outcomes)
    assert (run.decision, run.items, run.wrong, run.seen) == ("undecided", 11, 1, 11)
    assert TEST.run(outcomes + [True] * run.to_pass).decision == "pass"
    assert TEST.run(outcomes + [True] * (run.to_pass - 1)).decision == "undecided"
    assert TEST.run(outcomes + [False] * run.to_fail).decision == "fail"
    assert TEST.run(outcomes + [False] * (run.to_fail - 1)).decision == "undecided"
    empty = TEST.run([])
    assert (empty.decision, empty.items, empty.llr) == ("undecided", 0, 0.0)
    assert (empty.to_pass, empty.to_fail) == (17, 4)


def test_truncation_ignores_later_answers():
    run = TEST.run([True] * 30, max_items=10)
    assert (run.decision, run.items, run.seen) == ("undecided", 10, 30)
    assert (run.to_pass, run.to_fail) == (None, None)
    open_run = TEST.run([True] * 8, max_items=10)
    assert (open_run.to_pass, open_run.to_fail) == (9, 5)


def brute_force(test, accuracy, horizon):
    """Enumerate every sequence of answers up to the horizon."""
    p_pass = p_fail = undecided = mean = 0.0
    for outcomes in itertools.product([True, False], repeat=horizon):
        run = test.run(outcomes)
        weight = math.prod(accuracy if ok else 1 - accuracy for ok in outcomes)
        mean += weight * run.items
        if run.decision == "pass":
            p_pass += weight
        elif run.decision == "fail":
            p_fail += weight
        else:
            undecided += weight
    return p_pass, p_fail, undecided, mean


@pytest.mark.parametrize("accuracy", [0.6, 0.75, 0.9, 0.97])
def test_exact_oc_matches_enumeration_of_every_sequence(accuracy):
    test = Sprt(0.9, 0.6, 0.1, 0.1)
    horizon = 14
    point = test.oc(accuracy, max_items=horizon)
    p_pass, p_fail, undecided, mean = brute_force(test, accuracy, horizon)
    assert point.p_pass == pytest.approx(p_pass, abs=1e-12)
    assert point.p_fail == pytest.approx(p_fail, abs=1e-12)
    assert point.p_undecided == pytest.approx(undecided, abs=1e-12)
    assert point.mean_items == pytest.approx(mean, abs=1e-10)
    assert len(point.stop_mass) <= horizon


@pytest.mark.parametrize("accuracy", [0.75, 0.85, 0.9])
def test_exact_oc_agrees_with_seeded_simulation(accuracy):
    rng = random.Random(20261224)
    runs = 20_000
    passed = items = 0
    for _ in range(runs):
        run = TEST.run(rng.random() < accuracy for _ in range(600))
        assert run.decision != "undecided"
        passed += run.decision == "pass"
        items += run.items
    point = TEST.oc(accuracy)
    error = math.sqrt(max(point.p_pass * point.p_fail, 1e-4) / runs)
    assert passed / runs == pytest.approx(point.p_pass, abs=4.5 * error)
    assert items / runs == pytest.approx(point.mean_items, rel=0.03)


def test_oc_at_the_extremes():
    sure = TEST.oc(1.0)
    assert sure.p_pass == 1.0 and sure.mean_items == TEST.shortest_pass
    assert sure.quantile(0.5) == 17 and sure.quantile(1.0) == 17
    hopeless = TEST.oc(0.0)
    assert hopeless.p_fail == 1.0 and hopeless.mean_items == TEST.shortest_fail
    truncated = TEST.oc(0.9, max_items=5)
    assert truncated.p_pass == 0.0
    assert truncated.p_undecided == pytest.approx(1 - truncated.p_fail)
    assert truncated.quantile(0.9) is None
    assert truncated.mean_items <= 5


probabilities = st.floats(0.05, 0.98)


@given(probabilities, probabilities, st.floats(0.01, 0.3), st.floats(0.01, 0.3))
@settings(max_examples=60, deadline=None)
def test_wald_bounds_on_the_real_error_rates(a, b, alpha, beta):
    p1, p0 = sorted((a, b))
    if p0 - p1 < 0.05:
        return
    test = Sprt(p0, p1, alpha, beta)
    at_p0 = test.oc(p0)
    at_p1 = test.oc(p1)
    for point in (at_p0, at_p1):
        assert point.p_pass + point.p_fail + point.p_undecided == pytest.approx(1.0, abs=1e-9)
        assert point.p_undecided < 1e-9
        assert sum(point.stop_mass) == pytest.approx(point.p_pass + point.p_fail, abs=1e-12)
    # Wald's inequalities for the test without truncation.
    assert at_p0.p_fail <= alpha / (1 - beta) + 1e-9
    assert at_p1.p_pass <= beta / (1 - alpha) + 1e-9
    assert at_p0.p_fail + at_p1.p_pass <= alpha + beta + 1e-9


def test_pass_probability_rises_with_accuracy():
    rates = [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99]
    curve = TEST.curve(rates)
    passes = [point.p_pass for point in curve]
    assert passes == sorted(passes)
    assert [point.accuracy for point in curve] == rates
    assert TEST.default_rates() == [0.675, 0.75, 0.825, 0.9, 0.975]
    assert Sprt(0.98, 0.9).default_rates() == [0.86, 0.9, 0.94, 0.98]


def test_quantiles_of_the_stopping_time():
    point = TEST.oc(0.9)
    median, late = point.quantile(0.5), point.quantile(0.9)
    assert median < point.mean_items < late
    assert sum(point.stop_mass[:median]) >= 0.5 > sum(point.stop_mass[: median - 1])


@pytest.mark.parametrize(
    "kwargs",
    [dict(p0=0.7, p1=0.9), dict(p0=0.9, p1=0.9), dict(p0=1.0, p1=0.5), dict(p0=0.9, p1=0.0),
     dict(p0=0.9, p1=0.7, alpha=0.0), dict(p0=0.9, p1=0.7, alpha=0.6, beta=0.5)],
)
def test_invalid_tests_are_rejected(kwargs):
    with pytest.raises(ValueError):
        Sprt(**kwargs)


def test_oc_rejects_bad_accuracy():
    with pytest.raises(ValueError):
        TEST.oc(1.2)
