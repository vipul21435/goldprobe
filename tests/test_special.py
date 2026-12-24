import itertools
import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import special as sp_special
from scipy import stats

from goldprobe.special import (
    beta_ppf,
    betainc,
    binom_cdf,
    binom_sf,
    log_beta,
    norm_sf,
    poisson_binomial_cdf,
    rank_sum_moments,
    rank_sum_sf,
)

shape = st.floats(min_value=0.2, max_value=3000.0)
unit = st.floats(min_value=0.0, max_value=1.0)


@pytest.mark.parametrize(
    "a,b,x",
    [(0.5, 0.5, 0.3), (1, 1, 0.25), (2, 5, 0.1), (5, 2, 0.9), (40.5, 3.5, 0.92),
     (300, 12, 0.97), (0.5, 200.5, 1e-4), (2500, 2500, 0.51), (1e4, 3, 0.9995)],
)
def test_betainc_matches_scipy(a, b, x):
    assert betainc(a, b, x) == pytest.approx(sp_special.betainc(a, b, x), rel=1e-9, abs=1e-13)


@given(shape, shape, unit)
@settings(max_examples=300, deadline=None)
def test_betainc_property(a, b, x):
    value = betainc(a, b, x)
    assert 0.0 <= value <= 1.0
    assert value == pytest.approx(sp_special.betainc(a, b, x), rel=1e-7, abs=1e-11)
    if 1e-6 < x < 1 - 1e-6:
        # Mirror identity I_x(a, b) = 1 - I_(1-x)(b, a), where 1 - x is representable.
        assert value + betainc(b, a, 1.0 - x) == pytest.approx(1.0, abs=1e-8)


def test_betainc_edges_and_errors():
    assert betainc(2, 3, 0.0) == 0.0
    assert betainc(2, 3, 1.0) == 1.0
    assert betainc(2, 3, -0.5) == 0.0
    with pytest.raises(ValueError):
        betainc(0, 1, 0.5)
    assert log_beta(2, 3) == pytest.approx(math.log(1 / 12))


@given(shape, shape, st.floats(min_value=1e-6, max_value=1 - 1e-6))
@settings(max_examples=300, deadline=None)
def test_beta_ppf_inverts_the_distribution_function(a, b, q):
    x = beta_ppf(q, a, b)
    assert 0.0 <= x <= 1.0
    # q lies between the distribution function just below and just above x.
    below = betainc(a, b, x * (1 - 1e-12))
    above = betainc(a, b, min(1.0, x * (1 + 1e-12)))
    assert below - 1e-10 <= q <= above + 1e-10
    assert x == pytest.approx(stats.beta.ppf(q, a, b), rel=1e-6, abs=1e-12)


def test_beta_ppf_edges():
    assert beta_ppf(0.0, 2, 3) == 0.0
    assert beta_ppf(1.0, 2, 3) == 1.0
    assert beta_ppf(0.5, 1, 1) == pytest.approx(0.5)
    # Sharp densities at either end, as met with perfect scores and half-integer shapes.
    for q, a, b in [(0.025, 0.5, 500.5), (0.975, 2000.5, 0.5), (0.5, 0.001, 0.001)]:
        assert beta_ppf(q, a, b) == pytest.approx(stats.beta.ppf(q, a, b), rel=1e-8)
    with pytest.raises(ValueError):
        beta_ppf(1.5, 1, 1)


@given(st.integers(1, 400), st.data())
@settings(max_examples=200, deadline=None)
def test_binomial_tails_match_scipy(n, data):
    k = data.draw(st.integers(-1, n + 1))
    p = data.draw(unit)
    assert binom_cdf(k, n, p) == pytest.approx(stats.binom.cdf(k, n, p), rel=1e-8, abs=1e-12)
    assert binom_sf(k, n, p) == pytest.approx(stats.binom.sf(k - 1, n, p), rel=1e-8, abs=1e-12)


def test_norm_sf():
    for z in (-3.0, -0.5, 0.0, 1.645, 4.2):
        assert norm_sf(z) == pytest.approx(stats.norm.sf(z), rel=1e-12)


def test_poisson_binomial_against_enumeration():
    probs = [0.9, 0.5, 0.75, 0.2, 0.99]
    for k in range(-1, 6):
        brute = 0.0
        for outcome in itertools.product([0, 1], repeat=len(probs)):
            if sum(outcome) <= k:
                pairs = zip(probs, outcome, strict=True)
                brute += math.prod(p if hit else 1 - p for p, hit in pairs)
        assert poisson_binomial_cdf(k, probs) == pytest.approx(brute, abs=1e-12)


@given(st.integers(1, 40), unit, st.data())
@settings(max_examples=100, deadline=None)
def test_poisson_binomial_with_equal_chances_is_binomial(n, p, data):
    k = data.draw(st.integers(0, n))
    assert poisson_binomial_cdf(k, [p] * n) == pytest.approx(binom_cdf(k, n, p), abs=1e-9)


def test_poisson_binomial_rejects_bad_probability():
    with pytest.raises(ValueError):
        poisson_binomial_cdf(1, [0.5, 1.2])
    with pytest.raises(ValueError):
        poisson_binomial_cdf(-1, [1.2])


def test_poisson_binomial_normal_approximation_for_long_sums():
    probs = [0.6 + 0.35 * ((i * 37) % 100) / 100 for i in range(1500)]
    mean = sum(probs)
    for k in (int(mean) - 40, int(mean) - 10, int(mean), int(mean) + 25):
        exact = poisson_binomial_cdf(k, probs, exact_up_to=2000)
        assert poisson_binomial_cdf(k, probs) == pytest.approx(exact, abs=0.004)
    assert poisson_binomial_cdf(1500, probs) == 1.0
    assert poisson_binomial_cdf(3, [1.0] * 1200) == 0.0
    assert poisson_binomial_cdf(1199, [1.0] * 1199 + [0.0]) == 1.0


def test_rank_sum_against_enumeration():
    n, k = 9, 4
    sums = [sum(c) for c in itertools.combinations(range(1, n + 1), k)]
    for w in range(min(sums) - 1, max(sums) + 2):
        expected = sum(s >= w for s in sums) / len(sums)
        assert rank_sum_sf(n, k, w) == pytest.approx(expected, abs=1e-12)
    mean, variance = rank_sum_moments(n, k)
    assert mean == pytest.approx(sum(sums) / len(sums))
    assert variance == pytest.approx(sum((s - mean) ** 2 for s in sums) / len(sums))


@given(st.integers(2, 25), st.data())
@settings(max_examples=100, deadline=None)
def test_rank_sum_matches_exact_mann_whitney(n, data):
    k = data.draw(st.integers(1, n - 1))
    chosen = data.draw(st.permutations(range(1, n + 1)))[:k]
    rest = [rank for rank in range(1, n + 1) if rank not in chosen]
    reference = stats.mannwhitneyu(chosen, rest, alternative="greater", method="exact").pvalue
    assert rank_sum_sf(n, k, sum(chosen)) == pytest.approx(reference, abs=1e-10)


def test_rank_sum_normal_approximation_and_errors():
    n, k = 60, 25
    mean, _ = rank_sum_moments(n, k)
    for w in (int(mean) - 80, int(mean), int(mean) + 120):
        exact = rank_sum_sf(n, k, w, exact_up_to=100)
        assert rank_sum_sf(n, k, w) == pytest.approx(exact, abs=0.004)
    assert rank_sum_sf(5, 0, 0) == 1.0
    assert rank_sum_sf(5, 2, 100) == 0.0
    with pytest.raises(ValueError):
        rank_sum_sf(3, 4, 5)
