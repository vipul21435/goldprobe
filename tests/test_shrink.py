import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import optimize, stats

from goldprobe.shrink import beta_binomial_loglik, fit_beta_binomial, nelder_mead


def draw_counts(seed, annotators, alpha, beta, low=20, high=80):
    rng = np.random.default_rng(seed)
    sizes = rng.integers(low, high, size=annotators)
    rates = rng.beta(alpha, beta, size=annotators)
    return [(int(rng.binomial(n, p)), int(n)) for n, p in zip(sizes, rates, strict=True)]


def scipy_fit(counts):
    k = np.array([c for c, _ in counts])
    n = np.array([m for _, m in counts])

    def negative(theta):
        mean = 1 / (1 + math.exp(-theta[0]))
        strength = math.exp(theta[1])
        return -stats.betabinom.logpmf(k, n, mean * strength, (1 - mean) * strength).sum()

    best = None
    for start in ([1.0, 1.0], [2.0, 3.0], [0.0, 5.0]):
        result = optimize.minimize(negative, start, method="Nelder-Mead",
                                   options={"xatol": 1e-9, "fatol": 1e-11, "maxiter": 5000})
        if best is None or result.fun < best.fun:
            best = result
    mean = 1 / (1 + math.exp(-best.x[0]))
    strength = math.exp(best.x[1])
    return mean * strength, (1 - mean) * strength, -best.fun


def test_loglik_matches_scipy_betabinom():
    counts = [(18, 20), (31, 40), (7, 9), (50, 50), (0, 3)]
    for alpha, beta in [(1.0, 1.0), (9.0, 1.5), (0.4, 0.7), (300.0, 20.0)]:
        reference = sum(stats.betabinom.logpmf(k, n, alpha, beta) for k, n in counts)
        assert beta_binomial_loglik(counts, alpha, beta) == pytest.approx(reference, rel=1e-10)


@pytest.mark.parametrize("seed,alpha,beta", [(1, 18.0, 2.0), (2, 6.0, 1.5), (3, 30.0, 6.0),
                                             (4, 2.0, 2.0)])
def test_fit_matches_a_scipy_optimiser(seed, alpha, beta):
    counts = draw_counts(seed, 40, alpha, beta)
    fit = fit_beta_binomial(counts)
    ref_alpha, ref_beta, ref_loglik = scipy_fit(counts)
    assert not fit.pooled
    assert fit.loglik == pytest.approx(ref_loglik, abs=1e-5)
    assert fit.loglik >= ref_loglik - 1e-6
    assert fit.alpha == pytest.approx(ref_alpha, rel=2e-3)
    assert fit.beta == pytest.approx(ref_beta, rel=2e-3)
    assert fit.mean == pytest.approx(ref_alpha / (ref_alpha + ref_beta), abs=1e-4)
    assert fit.annotators == 40


def test_reported_loglik_is_the_full_likelihood_at_the_fit():
    counts = draw_counts(9, 25, 10.0, 2.0) * 2  # repeated pairs are grouped in the search
    fit = fit_beta_binomial(counts)
    assert fit.loglik == pytest.approx(beta_binomial_loglik(counts, fit.alpha, fit.beta), abs=1e-8)


def test_fit_recovers_the_generating_prior_roughly():
    counts = draw_counts(11, 400, 18.0, 2.0, low=40, high=120)
    fit = fit_beta_binomial(counts)
    assert fit.mean == pytest.approx(0.9, abs=0.01)
    assert 12.0 < fit.strength < 32.0


def test_no_spread_gives_the_pooled_fit():
    counts = [(18, 20), (27, 30), (36, 40), (45, 50), (9, 10)]
    fit = fit_beta_binomial(counts)
    assert fit.pooled
    assert fit.mean == pytest.approx(0.9, abs=1e-6)
    for correct, n in counts:
        assert fit.shrunk(correct, n) == pytest.approx(0.9, abs=1e-4)
        assert fit.weight(n) < 1e-3
    # The pooled likelihood is the plain binomial one.
    binomial = sum(stats.binom.logpmf(k, n, 0.9) for k, n in counts)
    assert fit.loglik == pytest.approx(binomial, abs=1e-6)


def test_everyone_perfect_or_everyone_wrong_is_pooled():
    perfect = fit_beta_binomial([(10, 10), (25, 25), (7, 7)])
    assert perfect.pooled and perfect.shrunk(10, 10) > 0.999
    hopeless = fit_beta_binomial([(0, 10), (0, 25)])
    assert hopeless.pooled and hopeless.shrunk(0, 10) < 0.001
    low, high = perfect.interval(10, 10)
    assert 0.99 < low <= high <= 1.0


@given(st.lists(st.integers(1, 60).flatmap(lambda n: st.tuples(st.integers(0, n), st.just(n))),
                min_size=2, max_size=12))
@settings(max_examples=60, deadline=None)
def test_shrunk_estimate_lies_between_raw_and_prior_mean(counts):
    fit = fit_beta_binomial(counts)
    assert fit.alpha > 0 and fit.beta > 0
    assert fit.loglik >= beta_binomial_loglik(counts, 1.0, 1.0) - 1e-6
    for correct, n in counts:
        raw = correct / n
        shrunk = fit.shrunk(correct, n)
        assert min(raw, fit.mean) - 1e-9 <= shrunk <= max(raw, fit.mean) + 1e-9
        weight = fit.weight(n)
        assert shrunk == pytest.approx(weight * raw + (1 - weight) * fit.mean, abs=1e-9)
        low, high = fit.interval(correct, n, 0.9)
        assert 0.0 <= low <= high <= 1.0


def test_posterior_interval_matches_scipy():
    fit = fit_beta_binomial(draw_counts(5, 30, 12.0, 2.0))
    a, b = fit.posterior(17, 24)
    assert (a, b) == pytest.approx((fit.alpha + 17, fit.beta + 7))
    low, high = fit.interval(17, 24, 0.9)
    assert low == pytest.approx(stats.beta.ppf(0.05, a, b), abs=1e-9)
    assert high == pytest.approx(stats.beta.ppf(0.95, a, b), abs=1e-9)
    assert low < fit.shrunk(17, 24) < high
    with pytest.raises(ValueError):
        fit.interval(17, 24, 1.2)


def test_fit_argument_errors():
    with pytest.raises(ValueError, match="at least two"):
        fit_beta_binomial([(3, 4)])
    with pytest.raises(ValueError):
        fit_beta_binomial([(3, 4), (5, 4)])
    with pytest.raises(ValueError):
        fit_beta_binomial([(3, 4), (0, 0)])


def test_nelder_mead_finds_known_minima():
    point, value = nelder_mead(lambda v: (v[0] - 3) ** 2 + 2 * (v[1] + 1) ** 2 + 5, [0.0, 0.0])
    assert point == pytest.approx([3.0, -1.0], abs=1e-4)
    assert value == pytest.approx(5.0, abs=1e-8)

    def rosenbrock(v):
        return (1 - v[0]) ** 2 + 100 * (v[1] - v[0] ** 2) ** 2

    point, value = nelder_mead(rosenbrock, [-1.2, 1.0], max_iterations=5000)
    assert point == pytest.approx([1.0, 1.0], abs=1e-3)
    assert value < 1e-6
