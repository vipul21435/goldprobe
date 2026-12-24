"""Wald's sequential probability ratio test on an annotator's stream of gold answers.

The test decides between an acceptable accuracy p0 and an unacceptable one
p1 < p0. After n gold answers with w wrong, the log likelihood ratio of p1
against p0 is

    w ln((1 - p1) / (1 - p0)) + (n - w) ln(p1 / p0).

The annotator fails when it reaches ln((1 - beta) / alpha) and passes when it
falls to ln(beta / (1 - alpha)). ``alpha`` is the nominal chance of failing an
annotator whose accuracy is p0 and ``beta`` that of passing one at p1; the real
chances are computed by :meth:`Sprt.oc`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class SprtRun:
    """Where one annotator stands.

    ``items`` is the number of gold answers used: the count at the decision, or
    all that were available when the test is still undecided. ``to_pass`` and
    ``to_fail`` are the further correct or wrong answers in a row that would
    settle an undecided test; they are None once a truncated test has used up
    its items.
    """

    decision: str
    items: int
    wrong: int
    seen: int
    llr: float
    to_pass: int | None
    to_fail: int | None


@dataclass(frozen=True)
class SprtOC:
    """Exact behaviour of the test for one true accuracy."""

    accuracy: float
    p_pass: float
    p_fail: float
    p_undecided: float
    mean_items: float
    stop_mass: tuple[float, ...]

    def quantile(self, q: float) -> int | None:
        """Smallest number of gold items by which a share ``q`` of tests has stopped."""
        total = 0.0
        for n, mass in enumerate(self.stop_mass, start=1):
            total += mass
            if total >= q - 1e-12:
                return n
        return None


@dataclass(frozen=True)
class Sprt:
    """Sequential test of acceptable accuracy ``p0`` against unacceptable ``p1``."""

    p0: float
    p1: float
    alpha: float = 0.05
    beta: float = 0.05

    def __post_init__(self) -> None:
        if not 0.0 < self.p1 < self.p0 < 1.0:
            raise ValueError(
                "need 0 < p1 < p0 < 1 (p1 the unacceptable accuracy, p0 the acceptable one), "
                f"got p0={self.p0}, p1={self.p1}"
            )
        if self.alpha <= 0.0 or self.beta <= 0.0 or self.alpha + self.beta >= 1.0:
            raise ValueError(
                f"need alpha > 0, beta > 0 and alpha + beta < 1, got {self.alpha} and {self.beta}"
            )

    @property
    def step_correct(self) -> float:
        """Change of the log likelihood ratio after a correct answer (negative)."""
        return math.log(self.p1 / self.p0)

    @property
    def step_wrong(self) -> float:
        """Change of the log likelihood ratio after a wrong answer (positive)."""
        return math.log((1.0 - self.p1) / (1.0 - self.p0))

    @property
    def fail_at(self) -> float:
        return math.log((1.0 - self.beta) / self.alpha)

    @property
    def pass_at(self) -> float:
        return math.log(self.beta / (1.0 - self.alpha))

    def llr(self, n: int, wrong: int) -> float:
        return wrong * self.step_wrong + (n - wrong) * self.step_correct

    def decide(self, n: int, wrong: int) -> str | None:
        """``"pass"``, ``"fail"`` or None (keep going) after n answers with ``wrong`` wrong."""
        value = self.llr(n, wrong)
        if value >= self.fail_at:
            return "fail"
        if value <= self.pass_at:
            return "pass"
        return None

    @property
    def shortest_pass(self) -> int:
        """Number of correct answers in a row, from the start, that passes."""
        return self._until("pass", 0, 0)

    @property
    def shortest_fail(self) -> int:
        """Number of wrong answers in a row, from the start, that fails."""
        return self._until("fail", 0, 0)

    def _until(self, verdict: str, n: int, wrong: int) -> int:
        extra = 0
        while True:
            extra += 1
            now_wrong = wrong + (extra if verdict == "fail" else 0)
            if self.decide(n + extra, now_wrong) == verdict:
                return extra

    def run(self, outcomes: Iterable[bool], max_items: int | None = None) -> SprtRun:
        """Apply the test to answers in order (True = correct) and stop at the first decision.

        With ``max_items`` the test is truncated: answers after that many are
        ignored and a test with no decision by then stays undecided.
        """
        outcomes = list(outcomes)
        seen = len(outcomes)
        usable = outcomes if max_items is None else outcomes[:max_items]
        wrong = 0
        n = 0
        for n, correct in enumerate(usable, start=1):
            wrong += 0 if correct else 1
            verdict = self.decide(n, wrong)
            if verdict is not None:
                return SprtRun(verdict, n, wrong, seen, self.llr(n, wrong), None, None)
        closed = max_items is not None and n >= max_items
        return SprtRun(
            decision="undecided",
            items=n,
            wrong=wrong,
            seen=seen,
            llr=self.llr(n, wrong),
            to_pass=None if closed else self._until("pass", n, wrong),
            to_fail=None if closed else self._until("fail", n, wrong),
        )

    def oc(
        self,
        accuracy: float,
        max_items: int | None = None,
        horizon: int = 200_000,
        tolerance: float = 1e-12,
    ) -> SprtOC:
        """Exact operating characteristic at a true accuracy.

        The probability of every (answers, wrong) state still undecided is
        carried forward one answer at a time, so the result has no simulation
        error. Without ``max_items`` the recursion runs until less than
        ``tolerance`` of the probability is undecided (or ``horizon`` answers).
        """
        if not 0.0 <= accuracy <= 1.0:
            raise ValueError(f"an accuracy must lie between 0 and 1, got {accuracy}")
        limit = horizon if max_items is None else max_items
        state = {0: 1.0}
        p_pass = p_fail = mean = 0.0
        stop_mass: list[float] = []
        n = 0
        while state and n < limit:
            n += 1
            following: dict[int, float] = {}
            stopped = 0.0
            for wrong, mass in state.items():
                for now_wrong, chance in ((wrong, accuracy), (wrong + 1, 1.0 - accuracy)):
                    if chance <= 0.0:
                        continue
                    part = mass * chance
                    verdict = self.decide(n, now_wrong)
                    if verdict == "pass":
                        p_pass += part
                        stopped += part
                    elif verdict == "fail":
                        p_fail += part
                        stopped += part
                    else:
                        following[now_wrong] = following.get(now_wrong, 0.0) + part
            stop_mass.append(stopped)
            mean += n * stopped
            state = following
            if max_items is None and sum(state.values()) < tolerance:
                break
        undecided = sum(state.values())
        return SprtOC(
            accuracy=accuracy,
            p_pass=p_pass,
            p_fail=p_fail,
            p_undecided=undecided,
            mean_items=mean + n * undecided,
            stop_mass=tuple(stop_mass),
        )

    def curve(self, accuracies: Sequence[float], max_items: int | None = None) -> list[SprtOC]:
        """:meth:`oc` at each of several accuracies."""
        return [self.oc(accuracy, max_items) for accuracy in accuracies]

    def default_rates(self) -> list[float]:
        """p1, p0, the point halfway and one step of the same size beyond each."""
        gap = self.p0 - self.p1
        rates = [self.p1 - gap / 2, self.p1, (self.p0 + self.p1) / 2, self.p0, self.p0 + gap / 2]
        return [round(rate, 6) for rate in rates if 0.0 < rate < 1.0]
