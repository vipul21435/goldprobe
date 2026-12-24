import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import binom_test, proportion_confint

from goldprobe.intervals import (
    benjamini_hochberg,
    clopper_pearson,
    jeffreys,
    lower_tail_p,
    upper_bound,
)

counts = st.integers(1, 500).flatmap(lambda n: st.tuples(st.integers(0, n), st.just(n)))
levels = st.sampled_from([0.8, 0.9, 0.95, 0.99])


@given(counts, levels)
@settings(max_examples=200, deadline=None)
def test_clopper_pearson_matches_statsmodels_and_scipy(pair, confidence):
    k, n = pair
    low, high = clopper_pearson(k, n, confidence)
    ref_low, ref_high = proportion_confint(k, n, alpha=1 - confidence, method="beta")
    assert low == pytest.approx(0.0 if k == 0 else ref_low, abs=1e-9)
    assert high == pytest.approx(1.0 if k == n else ref_high, abs=1e-9)
    ci = stats.binomtest(k, n).proportion_ci(confidence_level=confidence, method="exact")
    assert (low, high) == pytest.approx((ci.low, ci.high), abs=1e-9)
    assert low <= k / n <= high


@given(counts, levels)
@settings(max_examples=200, deadline=None)
def test_jeffreys_matches_statsmodels_inside_and_scipy_at_the_ends(pair, confidence):
    k, n = pair
    low, high = jeffreys(k, n, confidence)
    tail = (1 - confidence) / 2
    if 0 < k < n:
        ref = proportion_confint(k, n, alpha=1 - confidence, method="jeffreys")
        assert (low, high) == pytest.approx(ref, abs=1e-9)
    if k == 0:
        assert low == 0.0
        assert high == pytest.approx(stats.beta.ppf(1 - tail, 0.5, n + 0.5), abs=1e-9)
    if k == n:
        assert high == 1.0
        assert low == pytest.approx(stats.beta.ppf(tail, n + 0.5, 0.5), abs=1e-9)
    cp_low, cp_high = clopper_pearson(k, n, confidence)
    assert cp_low - 1e-12 <= low <= high <= cp_high + 1e-12


@pytest.mark.parametrize("n,p", [(12, 0.9), (30, 0.8), (45, 0.97), (60, 0.5)])
def test_clopper_pearson_coverage_is_at_least_nominal(n, p):
    covered = 0.0
    for k in range(n + 1):
        low, high = clopper_pearson(k, n, 0.95)
        if low <= p <= high:
            covered += stats.binom.pmf(k, n, p)
    assert covered >= 0.95


@given(counts, levels)
@settings(max_examples=200, deadline=None)
def test_upper_bound_matches_scipy(pair, confidence):
    k, n = pair
    ci = stats.binomtest(k, n).proportion_ci(confidence_level=confidence, method="exact")
    one_sided = stats.binomtest(k, n, alternative="less").proportion_ci(
        confidence_level=confidence, method="exact"
    )
    assert upper_bound(k, n, confidence) == pytest.approx(one_sided.high, abs=1e-9)
    assert upper_bound(k, n, confidence) <= ci.high + 1e-12


@given(counts, st.floats(0.01, 0.99))
@settings(max_examples=200, deadline=None)
def test_lower_tail_p_matches_both_references(pair, threshold):
    k, n = pair
    ours = lower_tail_p(k, n, threshold)
    assert ours == pytest.approx(
        stats.binomtest(k, n, threshold, alternative="less").pvalue, rel=1e-8, abs=1e-12
    )
    assert ours == pytest.approx(
        binom_test(k, n, prop=threshold, alternative="smaller"), rel=1e-8, abs=1e-12
    )


@given(counts, st.floats(0.05, 0.95), st.sampled_from([0.01, 0.05, 0.1]))
@settings(max_examples=300, deadline=None)
def test_bound_below_threshold_exactly_when_the_test_rejects(pair, threshold, alpha):
    k, n = pair
    p_value = lower_tail_p(k, n, threshold)
    bound = upper_bound(k, n, 1 - alpha)
    if abs(p_value - alpha) > 1e-9 and abs(bound - threshold) > 1e-9:
        assert (bound < threshold) == (p_value < alpha)


@given(st.lists(st.floats(0.0, 1.0), min_size=1, max_size=40))
@settings(max_examples=200, deadline=None)
def test_benjamini_hochberg_matches_statsmodels(p_values):
    ours = benjamini_hochberg(p_values)
    reference = multipletests(p_values, method="fdr_bh")[1]
    assert ours == pytest.approx(list(reference), abs=1e-12)
    assert all(q >= p - 1e-15 and q <= 1.0 for p, q in zip(p_values, ours, strict=True))
    order = np.argsort(p_values, kind="stable")
    ranked = [ours[i] for i in order]
    assert ranked == sorted(ranked)


def test_benjamini_hochberg_by_hand_and_empty():
    assert benjamini_hochberg([]) == []
    adjusted = benjamini_hochberg([0.01, 0.04, 0.03, 0.2])
    assert adjusted == pytest.approx([0.04, 0.16 / 3, 0.16 / 3, 0.2])
    with pytest.raises(ValueError):
        benjamini_hochberg([0.2, 1.4])


def test_interval_argument_errors():
    for bad in [(5, 4), (-1, 4), (0, 0)]:
        with pytest.raises(ValueError):
            clopper_pearson(*bad)
        with pytest.raises(ValueError):
            jeffreys(*bad)
        with pytest.raises(ValueError):
            upper_bound(*bad)
    with pytest.raises(ValueError):
        clopper_pearson(3, 4, 1.0)
    with pytest.raises(ValueError):
        lower_tail_p(3, 4, 1.5)
    assert clopper_pearson(0, 10)[0] == 0.0
    assert clopper_pearson(10, 10)[1] == 1.0
    assert upper_bound(10, 10) == 1.0
