"""Beta, binomial and rank-sum probabilities in pure Python.

The regularised incomplete beta function is evaluated with its continued
fraction (DLMF 8.17.22) by the modified Lentz method. Exact binomial tails,
beta quantiles and every interval in the package are built on it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

_TINY = 1e-300
_EPS = 1e-15
_MAX_TERMS = 200_000


def log_beta(a: float, b: float) -> float:
    """ln B(a, b) for a, b > 0."""
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def _fraction(a: float, b: float, x: float) -> float:
    """1 + d1 / (1 + d2 / (1 + ...)) with the coefficients of DLMF 8.17.22."""
    value = 1.0
    c = 1.0
    d = 0.0
    for k in range(1, _MAX_TERMS):
        m = k // 2
        if k % 2:
            term = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))
        else:
            term = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m))
        d = 1.0 + term * d
        d = 1.0 / (d if abs(d) > _TINY else _TINY)
        c = 1.0 + term / c
        if abs(c) < _TINY:
            c = _TINY
        step = c * d
        value *= step
        if abs(step - 1.0) < _EPS:
            return value
    raise ArithmeticError(  # pragma: no cover
        f"incomplete beta did not converge for a={a}, b={b}, x={x}"
    )


def betainc(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta function I_x(a, b), the Beta(a, b) distribution function."""
    if a <= 0.0 or b <= 0.0:
        raise ValueError(f"beta parameters must be positive, got a={a}, b={b}")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    if x > (a + 1.0) / (a + b + 2.0):
        # The fraction converges quickly only below the mean; use the mirror image above it.
        return 1.0 - betainc(b, a, 1.0 - x)
    log_front = a * math.log(x) + b * math.log1p(-x) - log_beta(a, b) - math.log(a)
    return math.exp(log_front) / _fraction(a, b, x)


def beta_ppf(q: float, a: float, b: float) -> float:
    """Quantile of Beta(a, b): the x with I_x(a, b) = q.

    Newton steps on the distribution function, kept inside a bracket that
    shrinks at every step, so the search cannot leave (0, 1) or cycle.
    """
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"a probability must lie between 0 and 1, got {q}")
    if q == 0.0:
        return 0.0
    if q == 1.0:
        return 1.0
    low, high = 0.0, 1.0
    x = a / (a + b)
    log_norm = log_beta(a, b)
    for _ in range(300):
        error = betainc(a, b, x) - q
        if error == 0.0:
            return x
        if error > 0.0:
            high = x
        else:
            low = x
        log_density = (a - 1.0) * math.log(x) + (b - 1.0) * math.log1p(-x) - log_norm
        candidate = x - error * math.exp(-log_density) if log_density > -600.0 else -1.0
        if not low < candidate < high:
            candidate = 0.5 * (low + high)
        if abs(candidate - x) <= 1e-15 * candidate or high - low <= 1e-15 * high:
            return candidate
        x = candidate
    return x  # pragma: no cover


def binom_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X binomial(n, p)."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return betainc(n - k, k + 1, 1.0 - p)


def binom_sf(k: int, n: int, p: float) -> float:
    """P(X >= k) for X binomial(n, p). Note the inclusive bound."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    return betainc(k, n - k + 1, p)


def norm_sf(z: float) -> float:
    """Upper tail of the standard normal distribution."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def poisson_binomial_cdf(
    k: int, probabilities: Sequence[float], exact_up_to: int = 1000
) -> float:
    """P(S <= k) where S is a sum of independent Bernoulli trials with the given probabilities.

    Exact by convolution for up to ``exact_up_to`` trials; beyond that the
    normal approximation with a continuity correction.
    """
    for p in probabilities:
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"a probability must lie between 0 and 1, got {p}")
    if k < 0:
        return 0.0
    if k >= len(probabilities):
        return 1.0
    if len(probabilities) > exact_up_to:
        mean = sum(probabilities)
        variance = sum(p * (1.0 - p) for p in probabilities)
        if variance <= 0.0:
            return 1.0 if k >= mean else 0.0
        return norm_sf((mean - k - 0.5) / math.sqrt(variance))
    dist = [1.0]
    for p in probabilities:
        grown = [0.0] * (len(dist) + 1)
        for count, mass in enumerate(dist):
            grown[count] += mass * (1.0 - p)
            grown[count + 1] += mass * p
        dist = grown
    return min(1.0, sum(dist[: k + 1]))


def rank_sum_moments(n: int, k: int) -> tuple[float, float]:
    """Mean and variance of the sum of k ranks drawn without replacement from 1..n."""
    return k * (n + 1) / 2.0, k * (n - k) * (n + 1) / 12.0


def rank_sum_sf(n: int, k: int, w: int, exact_up_to: int = 40) -> float:
    """P(W >= w) for the sum W of k ranks drawn at random from 1..n (no ties).

    Exact by counting subsets when n <= ``exact_up_to``; beyond that the normal
    approximation with a continuity correction.
    """
    if not 0 <= k <= n:
        raise ValueError(f"need 0 <= k <= n, got k={k}, n={n}")
    smallest = k * (k + 1) // 2
    largest = k * (2 * n - k + 1) // 2
    if w <= smallest:
        return 1.0
    if w > largest:
        return 0.0
    if n > exact_up_to:
        mean, variance = rank_sum_moments(n, k)
        return norm_sf((w - 0.5 - mean) / math.sqrt(variance))
    # ways[j][s]: number of j-subsets of the ranks seen so far whose sum is s.
    ways = [[0] * (largest + 1) for _ in range(k + 1)]
    ways[0][0] = 1
    for rank in range(1, n + 1):
        for j in range(min(rank, k), 0, -1):
            below, here = ways[j - 1], ways[j]
            for s in range(largest - rank, -1, -1):
                if below[s]:
                    here[s + rank] += below[s]
    return sum(ways[k][w:]) / math.comb(n, k)
