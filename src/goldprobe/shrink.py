"""Empirical-Bayes shrinkage of annotator accuracies with a beta-binomial model.

Each annotator's true accuracy is taken to be a draw from Beta(alpha, beta);
the number correct of n gold answers is then beta-binomial. The two parameters
are fitted by maximum likelihood over all annotators, and an annotator's
posterior is Beta(alpha + correct, beta + n - correct).
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .special import beta_ppf, log_beta

_MAX_STRENGTH = 1e6
_MIN_STRENGTH = 1e-3
_EDGE = 1e-6


def _log_choose(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def beta_binomial_loglik(counts: Sequence[tuple[int, int]], alpha: float, beta: float) -> float:
    """Log-likelihood of (correct, n) pairs under a beta-binomial with the given parameters."""
    base = log_beta(alpha, beta)
    total = 0.0
    for correct, n in counts:
        total += _log_choose(n, correct) + log_beta(correct + alpha, n - correct + beta) - base
    return total


def _binomial_loglik(counts: Sequence[tuple[int, int]], p: float) -> float:
    total = 0.0
    for correct, n in counts:
        total += _log_choose(n, correct)
        if correct:
            total += correct * math.log(p)
        if n - correct:
            total += (n - correct) * math.log1p(-p)
    return total


def nelder_mead(
    f: Callable[[list[float]], float],
    start: Sequence[float],
    step: float = 0.5,
    tolerance: float = 1e-11,
    max_iterations: int = 2000,
) -> tuple[list[float], float]:
    """Minimise ``f`` by the Nelder-Mead simplex method. Returns the best point and its value."""
    n = len(start)
    simplex = [list(start)]
    for i in range(n):
        point = list(start)
        point[i] += step
        simplex.append(point)
    values = [f(point) for point in simplex]
    for _ in range(max_iterations):
        order = sorted(range(n + 1), key=values.__getitem__)
        simplex = [simplex[i] for i in order]
        values = [values[i] for i in order]
        spread = max(abs(simplex[-1][j] - simplex[0][j]) for j in range(n))
        if values[-1] - values[0] <= tolerance and spread <= 1e-7:
            break
        worst = simplex[-1]
        centre = [sum(point[j] for point in simplex[:-1]) / n for j in range(n)]

        def along(t: float, c: list[float] = centre, w: list[float] = worst) -> list[float]:
            return [ci + t * (ci - wi) for ci, wi in zip(c, w, strict=True)]

        reflected = along(1.0)
        f_reflected = f(reflected)
        if f_reflected < values[0]:
            expanded = along(2.0)
            f_expanded = f(expanded)
            if f_expanded < f_reflected:
                simplex[-1], values[-1] = expanded, f_expanded
            else:
                simplex[-1], values[-1] = reflected, f_reflected
        elif f_reflected < values[-2]:
            simplex[-1], values[-1] = reflected, f_reflected
        else:
            contracted = along(0.5 if f_reflected < values[-1] else -0.5)
            f_contracted = f(contracted)
            if f_contracted < min(f_reflected, values[-1]):
                simplex[-1], values[-1] = contracted, f_contracted
            else:
                best = simplex[0]
                simplex = [best] + [
                    [b + 0.5 * (x - b) for b, x in zip(best, point, strict=True)]
                    for point in simplex[1:]
                ]
                values = [values[0]] + [f(point) for point in simplex[1:]]
    best_index = min(range(n + 1), key=values.__getitem__)
    return simplex[best_index], values[best_index]


@dataclass(frozen=True)
class BetaBinomialFit:
    """Maximum-likelihood beta prior over annotator accuracies.

    ``pooled`` is True when the likelihood is no better than a single shared
    accuracy: the data show no spread between annotators beyond binomial noise,
    and every shrunk estimate is then the pooled accuracy.
    """

    alpha: float
    beta: float
    loglik: float
    annotators: int
    pooled: bool

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def strength(self) -> float:
        """alpha + beta: the number of pseudo-answers the prior is worth."""
        return self.alpha + self.beta

    def posterior(self, correct: int, n: int) -> tuple[float, float]:
        """Parameters of the annotator's posterior beta distribution."""
        return self.alpha + correct, self.beta + n - correct

    def shrunk(self, correct: int, n: int) -> float:
        """Posterior mean accuracy: (alpha + correct) / (alpha + beta + n)."""
        a, b = self.posterior(correct, n)
        return a / (a + b)

    def weight(self, n: int) -> float:
        """Share of the shrunk estimate that comes from the annotator's own answers."""
        return n / (n + self.strength)

    def interval(self, correct: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
        """Equal-tailed credible interval from the posterior."""
        if not 0.0 < confidence < 1.0:
            raise ValueError(f"confidence must lie strictly between 0 and 1, got {confidence}")
        a, b = self.posterior(correct, n)
        tail = (1.0 - confidence) / 2.0
        return beta_ppf(tail, a, b), beta_ppf(1.0 - tail, a, b)


def _clip(value: float, low: float, high: float) -> float:
    return min(max(value, low), high)


def _unpack(theta: Sequence[float]) -> tuple[float, float]:
    """(logit of the mean, log of the strength) to (alpha, beta), kept inside the search box."""
    mean = _clip(1.0 / (1.0 + math.exp(-_clip(theta[0], -40.0, 40.0))), _EDGE, 1.0 - _EDGE)
    strength = _clip(math.exp(_clip(theta[1], -40.0, 40.0)), _MIN_STRENGTH, _MAX_STRENGTH)
    return mean * strength, (1.0 - mean) * strength


def fit_beta_binomial(counts: Sequence[tuple[int, int]]) -> BetaBinomialFit:
    """Fit Beta(alpha, beta) to (correct, n) pairs, one per annotator, by maximum likelihood."""
    counts = [(int(correct), int(n)) for correct, n in counts]
    if len(counts) < 2:
        raise ValueError("shrinkage needs at least two annotators with gold answers")
    for correct, n in counts:
        if n <= 0 or not 0 <= correct <= n:
            raise ValueError(f"need 0 <= correct <= n and n > 0, got {correct} of {n}")
    total_correct = sum(correct for correct, _ in counts)
    total = sum(n for _, n in counts)
    pooled = _clip(total_correct / total, _EDGE, 1.0 - _EDGE)

    # Method-of-moments start: spread of the raw accuracies beyond binomial noise.
    spread = sum(n * (correct / n - pooled) ** 2 for correct, n in counts) / total
    noise = pooled * (1.0 - pooled) * len(counts) / total
    between = max(spread - noise, 1e-6)
    guess = _clip(pooled * (1.0 - pooled) / between - 1.0, 0.5, 1e4)

    # The search works on distinct (correct, n) pairs and leaves out the binomial
    # coefficients, which do not depend on the parameters.
    distinct = Counter(counts)
    constant = sum(_log_choose(n, correct) for correct, n in counts)

    def negative(theta: list[float]) -> float:
        alpha, beta = _unpack(theta)
        base = log_beta(alpha, beta)
        return -sum(
            times * (log_beta(correct + alpha, n - correct + beta) - base)
            for (correct, n), times in distinct.items()
        )

    logit = math.log(pooled / (1.0 - pooled))
    best_theta: list[float] | None = None
    best_value = math.inf
    for strength in (guess, guess * 20.0, guess / 20.0):
        theta, value = nelder_mead(negative, [logit, math.log(strength)])
        if value < best_value:
            best_theta, best_value = theta, value
    assert best_theta is not None
    best_theta, best_value = nelder_mead(negative, best_theta, step=0.05)
    alpha, beta = _unpack(best_theta)
    loglik = constant - best_value

    limit = _binomial_loglik(counts, total_correct / total)
    if limit >= loglik - 1e-7 or alpha + beta >= 0.5 * _MAX_STRENGTH:
        # The likelihood keeps rising as the prior tightens: no spread to model.
        return BetaBinomialFit(
            alpha=pooled * _MAX_STRENGTH,
            beta=(1.0 - pooled) * _MAX_STRENGTH,
            loglik=max(limit, loglik),
            annotators=len(counts),
            pooled=True,
        )
    return BetaBinomialFit(
        alpha=alpha, beta=beta, loglik=loglik, annotators=len(counts), pooled=False
    )
