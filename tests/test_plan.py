import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import stats

from goldprobe.plan import best_test, critical_count, find_plan


def brute_force(p0, p1, alpha, power, limit=400):
    """Smallest n for which some count c gives size <= alpha and power >= target."""
    for n in range(1, limit):
        for c in range(n):
            if stats.binom.cdf(c, n, p0) <= alpha and stats.binom.cdf(c, n, p1) >= power:
                return n
    return None


@pytest.mark.parametrize(
    "p0,p1,alpha,power",
    [(0.9, 0.75, 0.05, 0.9), (0.95, 0.8, 0.05, 0.8), (0.8, 0.6, 0.01, 0.9),
     (0.9, 0.5, 0.05, 0.95), (0.99, 0.9, 0.1, 0.9), (0.7, 0.6, 0.05, 0.8)],
)
def test_find_plan_is_the_smallest_exact_test(p0, p1, alpha, power):
    plan = find_plan(p0, p1, alpha, power)
    assert plan.n == brute_force(p0, p1, alpha, power)
    assert plan.size == pytest.approx(stats.binom.cdf(plan.flag_at_most, plan.n, p0), abs=1e-10)
    assert plan.power == pytest.approx(stats.binom.cdf(plan.flag_at_most, plan.n, p1), abs=1e-10)
    assert plan.size <= alpha and plan.power >= power
    assert (plan.p0, plan.p1, plan.alpha, plan.target_power) == (p0, p1, alpha, power)


def test_known_plan_and_share():
    plan = find_plan(0.9, 0.75, 0.05, 0.9)
    assert (plan.n, plan.flag_at_most) == (55, 45)
    assert plan.share(550) == pytest.approx(0.1)
    with pytest.raises(ValueError):
        plan.share(0)


def test_stable_n_is_where_power_stops_dipping():
    plan = find_plan(0.9, 0.75, 0.05, 0.9)
    assert plan.n <= plan.stable_n <= plan.checked_to
    assert plan.checked_to == 2 * plan.n
    for n in range(plan.stable_n, plan.checked_to + 1):
        assert best_test(n, 0.9, 0.75, 0.05)[2] >= 0.9
    if plan.stable_n > plan.n:
        assert best_test(plan.stable_n - 1, 0.9, 0.75, 0.05)[2] < 0.9


@given(st.integers(1, 300), st.floats(0.05, 0.99), st.sampled_from([0.01, 0.05, 0.1]))
@settings(max_examples=200, deadline=None)
def test_critical_count_is_the_largest_within_alpha(n, p0, alpha):
    c = critical_count(n, p0, alpha)
    assert -1 <= c < n
    if c >= 0:
        assert stats.binom.cdf(c, n, p0) <= alpha + 1e-12
    assert stats.binom.cdf(c + 1, n, p0) > alpha - 1e-12


@given(st.integers(2, 250), st.floats(0.3, 0.98), st.floats(0.05, 0.25))
@settings(max_examples=100, deadline=None)
def test_incremental_search_agrees_with_best_test(n, p0, gap):
    p1 = p0 - gap
    c, size, power = best_test(n, p0, p1, 0.05)
    assert size <= 0.05
    if c >= 0:
        assert size == pytest.approx(stats.binom.cdf(c, n, p0), abs=1e-10)
        assert power == pytest.approx(stats.binom.cdf(c, n, p1), abs=1e-10)
        assert power >= size
    else:
        assert (size, power) == (0.0, 0.0)


def test_more_power_or_closer_rates_need_more_items():
    sizes = [find_plan(0.9, 0.75, 0.05, power).n for power in (0.8, 0.9, 0.95, 0.99)]
    assert sizes == sorted(sizes) and len(set(sizes)) == 4
    assert find_plan(0.9, 0.8, 0.05, 0.9).n > find_plan(0.9, 0.7, 0.05, 0.9).n


def test_plan_errors():
    with pytest.raises(ValueError, match="too close"):
        find_plan(0.9, 0.89, 0.05, 0.9, max_n=200)
    for args in [(0.7, 0.9), (0.9, 0.9), (1.0, 0.9), (0.9, 0.0)]:
        with pytest.raises(ValueError):
            find_plan(*args)
    with pytest.raises(ValueError):
        find_plan(0.9, 0.7, alpha=0.0)
    with pytest.raises(ValueError):
        find_plan(0.9, 0.7, power=1.0)
    with pytest.raises(ValueError):
        best_test(0, 0.9, 0.7)
