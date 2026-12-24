"""How many gold items an annotator must see for a fixed-size exact binomial test.

The test flags an annotator whose number of correct gold answers is at most c.
Its size is P(X <= c | n, p0), the chance of flagging an annotator at the
acceptable accuracy p0, and its power is P(X <= c | n, p1) at the unacceptable
accuracy p1. For each n the largest c whose size is within alpha is used.
"""

from __future__ import annotations

from dataclasses import dataclass

from .special import binom_cdf


@dataclass(frozen=True)
class FixedPlan:
    """A fixed-size test.

    Flag when at most ``flag_at_most`` of ``n`` gold answers are correct.
    Because the count is whole, power does not rise steadily with n:
    ``stable_n`` is the smallest n from which every n up to ``checked_to``
    reaches the target power.
    """

    p0: float
    p1: float
    alpha: float
    target_power: float
    n: int
    flag_at_most: int
    size: float
    power: float
    stable_n: int
    checked_to: int

    def share(self, workload: int) -> float:
        """Gold items as a share of an annotator's workload of ``workload`` items."""
        if workload <= 0:
            raise ValueError(f"the workload must be positive, got {workload}")
        return self.n / workload


def _check(p0: float, p1: float, alpha: float) -> None:
    if not 0.0 < p1 < p0 < 1.0:
        raise ValueError(
            "need 0 < p1 < p0 < 1 (p1 the unacceptable accuracy, p0 the acceptable one), "
            f"got p0={p0}, p1={p1}"
        )
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie strictly between 0 and 1, got {alpha}")


def critical_count(n: int, p0: float, alpha: float) -> int:
    """Largest c with P(X <= c | n, p0) <= alpha, or -1 when even c = 0 is too large."""
    low, high = -1, n
    while high - low > 1:
        middle = (low + high) // 2
        if binom_cdf(middle, n, p0) <= alpha:
            low = middle
        else:
            high = middle
    return low


def best_test(n: int, p0: float, p1: float, alpha: float = 0.05) -> tuple[int, float, float]:
    """(c, size, power) of the best test on exactly n gold items; c = -1 means no test exists."""
    _check(p0, p1, alpha)
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    c = critical_count(n, p0, alpha)
    if c < 0:
        return -1, 0.0, 0.0
    return c, binom_cdf(c, n, p0), binom_cdf(c, n, p1)


def find_plan(
    p0: float, p1: float, alpha: float = 0.05, power: float = 0.9, max_n: int = 20_000
) -> FixedPlan:
    """Smallest n whose exact test has size at most ``alpha`` and power at least ``power``."""
    _check(p0, p1, alpha)
    if not 0.0 < power < 1.0:
        raise ValueError(f"power must lie strictly between 0 and 1, got {power}")
    c = -1
    first: tuple[int, int] | None = None
    last_short = 0
    checked_to = max_n
    n = 0
    while n < checked_to:
        n += 1
        # The critical count never falls and rises by at most one as n grows by one.
        if binom_cdf(c + 1, n, p0) <= alpha:
            c += 1
        reached = c >= 0 and binom_cdf(c, n, p1) >= power
        if reached and first is None:
            first = (n, c)
            checked_to = min(max_n, max(2 * n, n + 50))
        if not reached:
            last_short = n
    if first is None:
        raise ValueError(
            f"no test on up to {max_n} gold items tells accuracy {p1} from {p0} "
            f"with size {alpha} and power {power}; the two accuracies are too close"
        )
    n, c = first
    return FixedPlan(
        p0=p0,
        p1=p1,
        alpha=alpha,
        target_power=power,
        n=n,
        flag_at_most=c,
        size=binom_cdf(c, n, p0),
        power=binom_cdf(c, n, p1),
        stable_n=last_short + 1,
        checked_to=checked_to,
    )
