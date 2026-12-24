"""Exact intervals and tests for one annotator's accuracy, and the step-up FDR correction."""

from __future__ import annotations

from collections.abc import Sequence

from .special import beta_ppf, binom_cdf


def _check(correct: int, n: int, confidence: float) -> None:
    if n <= 0 or not 0 <= correct <= n:
        raise ValueError(f"need 0 <= correct <= n and n > 0, got {correct} of {n}")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must lie strictly between 0 and 1, got {confidence}")


def clopper_pearson(correct: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Exact two-sided interval for a binomial proportion.

    The lower limit L solves P(X >= correct | L) = alpha / 2 and the upper limit
    U solves P(X <= correct | U) = alpha / 2; both are beta quantiles.
    """
    _check(correct, n, confidence)
    tail = (1.0 - confidence) / 2.0
    low = 0.0 if correct == 0 else beta_ppf(tail, correct, n - correct + 1)
    high = 1.0 if correct == n else beta_ppf(1.0 - tail, correct + 1, n - correct)
    return low, high


def jeffreys(correct: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Equal-tailed interval from the Beta(correct + 1/2, n - correct + 1/2) posterior.

    As recommended for this interval, the lower limit is 0 when nothing is
    correct and the upper limit is 1 when everything is.
    """
    _check(correct, n, confidence)
    tail = (1.0 - confidence) / 2.0
    a, b = correct + 0.5, n - correct + 0.5
    low = 0.0 if correct == 0 else beta_ppf(tail, a, b)
    high = 1.0 if correct == n else beta_ppf(1.0 - tail, a, b)
    return low, high


def upper_bound(correct: int, n: int, confidence: float = 0.95) -> float:
    """One-sided Clopper-Pearson upper bound: accuracy is below it with the given confidence."""
    _check(correct, n, confidence)
    if correct == n:
        return 1.0
    return beta_ppf(confidence, correct + 1, n - correct)


def lower_tail_p(correct: int, n: int, threshold: float) -> float:
    """Exact p-value of "accuracy is at least ``threshold``": P(X <= correct | n, threshold).

    It is below alpha exactly when ``upper_bound(correct, n, 1 - alpha)`` is below the threshold.
    """
    _check(correct, n, 0.5)
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"the threshold must lie between 0 and 1, got {threshold}")
    return binom_cdf(correct, n, threshold)


def benjamini_hochberg(p_values: Sequence[float]) -> list[float]:
    """Benjamini-Hochberg adjusted p-values, in the order given.

    Rejecting every hypothesis whose adjusted value is at most q is the step-up
    procedure at false discovery rate q.
    """
    m = len(p_values)
    for p in p_values:
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"a p-value must lie between 0 and 1, got {p}")
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 1.0
    for position in range(m - 1, -1, -1):
        index = order[position]
        running = min(running, p_values[index] * m / (position + 1))
        adjusted[index] = running
    return adjusted
