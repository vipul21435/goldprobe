"""Detect gold items that have leaked or been memorised.

Three signals are computed from the order of the answers:

- repeat trend: within one annotator and one gold item, later showings are
  correct more often than earlier ones (the annotator remembers the item);
- circulation trend: across annotators, first-time answers to a gold item get
  better the more the item has already been used (its answer is going round);
- gold gap: an annotator is far more accurate on gold items than their
  agreement with the other annotators on ordinary items would suggest (the
  annotator can tell gold items apart).

The two trends are rank-sum tests. In a sequence of n answers of which k are
correct, W is the sum of the positions (1 = earliest) of the correct ones.
With no trend every placement of the k correct answers is equally likely, so
E[W] = k (n + 1) / 2 and Var[W] = k (n - k) (n + 1) / 12.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import median

from .data import Dataset
from .intervals import benjamini_hochberg, jeffreys
from .special import norm_sf, rank_sum_moments, rank_sum_sf


@dataclass(frozen=True)
class Trend:
    """A rank-sum trend pooled over strata (sequences).

    ``strata`` counts the sequences that carry information: those with both a
    correct and a wrong answer. ``z`` is positive when correct answers come
    later, and ``p_value`` is one-sided for that direction.
    """

    strata: int
    excess: float
    variance: float
    z: float | None
    p_value: float | None


def pooled_trend(sequences: Sequence[Sequence[bool]]) -> Trend:
    """Sum of (W - E[W]) over the sequences, divided by the root of the summed variances."""
    excess = variance = 0.0
    strata = 0
    for outcomes in sequences:
        n, k = len(outcomes), sum(outcomes)
        if k == 0 or k == n:
            continue
        mean, var = rank_sum_moments(n, k)
        excess += sum(rank for rank, ok in enumerate(outcomes, start=1) if ok) - mean
        variance += var
        strata += 1
    if variance <= 0.0:
        return Trend(strata, excess, variance, None, None)
    z = excess / math.sqrt(variance)
    return Trend(strata, excess, variance, z, norm_sf(z))


def sequence_p(outcomes: Sequence[bool]) -> float:
    """One-sided rank-sum p-value that correct answers come later in one sequence.

    Exact for sequences of up to 40 answers, a normal approximation beyond.
    """
    n, k = len(outcomes), sum(outcomes)
    w = sum(rank for rank, ok in enumerate(outcomes, start=1) if ok)
    return rank_sum_sf(n, k, w)


@dataclass(frozen=True)
class ShowingRow:
    """Accuracy at the s-th time an annotator is shown the same gold item."""

    showing: str
    answers: int
    correct: int
    accuracy: float
    interval: tuple[float, float]


@dataclass(frozen=True)
class ItemTrend:
    """First-time answers to one gold item, in the order they were given."""

    item: str
    answers: int
    correct: int
    early_accuracy: float
    late_accuracy: float
    p_value: float
    q_value: float
    flagged: bool


@dataclass(frozen=True)
class GapRow:
    """Gold accuracy against agreement with the other annotators on ordinary items.

    ``excess`` is the annotator's gap minus the median gap of all annotators.
    """

    annotator: str
    gold_n: int
    gold_correct: int
    gold_accuracy: float
    ordinary_n: int
    ordinary_agree: int
    agreement: float
    gap: float
    excess: float
    z: float
    p_value: float
    q_value: float
    flagged: bool


@dataclass(frozen=True)
class ExposureResult:
    showings: list[ShowingRow]
    repeat_trend: Trend
    item_trends: list[ItemTrend]
    circulation_trend: Trend
    gaps: list[GapRow]
    median_gap: float | None
    alpha: float

    @property
    def findings(self) -> list[str]:
        """Short names of the signals that fired."""
        found = []
        if self.repeat_trend.p_value is not None and self.repeat_trend.p_value <= self.alpha:
            found.append("repeat trend")
        if (
            self.circulation_trend.p_value is not None
            and self.circulation_trend.p_value <= self.alpha
        ):
            found.append("circulation trend")
        found.extend(f"item {row.item}" for row in self.item_trends if row.flagged)
        found.extend(f"annotator {row.annotator}" for row in self.gaps if row.flagged)
        return found


def _showings(dataset: Dataset, max_showing: int, confidence: float) -> tuple[list, Trend]:
    pairs: dict[tuple[str, str], list[bool]] = {}
    for judgement in dataset.gold_judgements():
        key = (judgement.annotator, judgement.item)
        pairs.setdefault(key, []).append(dataset.is_correct(judgement))
    tallies = [[0, 0] for _ in range(max_showing)]
    for outcomes in pairs.values():
        for position, ok in enumerate(outcomes):
            tally = tallies[min(position, max_showing - 1)]
            tally[0] += ok
            tally[1] += 1
    rows = []
    for index, (correct, n) in enumerate(tallies):
        if n == 0:
            continue
        name = str(index + 1) + ("+" if index == max_showing - 1 else "")
        rows.append(ShowingRow(name, n, correct, correct / n, jeffreys(correct, n, confidence)))
    return rows, pooled_trend(list(pairs.values()))


def _circulation(dataset: Dataset, min_answers: int, alpha: float) -> tuple[list, Trend]:
    firsts: dict[str, list[bool]] = {}
    for judgement in dataset.gold_judgements(first_only=True):
        firsts.setdefault(judgement.item, []).append(dataset.is_correct(judgement))
    tested = {item: seq for item, seq in sorted(firsts.items()) if len(seq) >= min_answers}
    p_values = [sequence_p(seq) for seq in tested.values()]
    q_values = benjamini_hochberg(p_values)
    rows = []
    for (item, seq), p_value, q_value in zip(tested.items(), p_values, q_values, strict=True):
        half = len(seq) // 2
        rows.append(
            ItemTrend(
                item=item,
                answers=len(seq),
                correct=sum(seq),
                early_accuracy=sum(seq[:half]) / half,
                late_accuracy=sum(seq[half:]) / (len(seq) - half),
                p_value=p_value,
                q_value=q_value,
                flagged=q_value <= alpha,
            )
        )
    return rows, pooled_trend(list(tested.values()))


def majority_agreement(dataset: Dataset, min_others: int = 2) -> dict[str, tuple[int, int]]:
    """Per annotator, (agreements, comparisons) with the other annotators on ordinary items.

    An annotator's answer is compared with the most common answer of the
    others on the same item. Items with fewer than ``min_others`` other answers,
    or with a tie for the most common one, are left out for that annotator.
    """
    by_item: dict[str, dict[str, str]] = {}
    for judgement in dataset.ordinary_judgements():
        by_item.setdefault(judgement.item, {})[judgement.annotator] = judgement.label
    out: dict[str, list[int]] = {}
    for answers in by_item.values():
        if len(answers) - 1 < min_others:
            continue
        counts = Counter(answers.values())
        for annotator, label in answers.items():
            ranked = sorted(
                ((count - (other == label), other) for other, count in counts.items()),
                key=lambda pair: -pair[0],
            )
            if len(ranked) > 1 and ranked[0][0] == ranked[1][0]:
                continue
            tally = out.setdefault(annotator, [0, 0])
            tally[0] += ranked[0][1] == label
            tally[1] += 1
    return {name: (tally[0], tally[1]) for name, tally in sorted(out.items())}


def gap_z(correct: int, n: int, agree: int, compared: int, baseline: float = 0.0) -> float:
    """Score statistic for "gold accuracy exceeds ordinary agreement by more than ``baseline``".

    The variance is evaluated where the hypothesis holds, with the two rates
    estimated jointly under it: a = (correct + agree - n * baseline) / (n + compared)
    for the agreement and a + baseline for the gold accuracy. With a baseline of
    zero this is the pooled two-proportion z-test.
    """
    floor = 0.5 / (n + compared)
    a = min(max((correct + agree - n * baseline) / (n + compared), floor), 1.0 - floor)
    p = min(max(a + baseline, floor), 1.0 - floor)
    error = math.sqrt(p * (1.0 - p) / n + a * (1.0 - a) / compared)
    return (correct / n - agree / compared - baseline) / error


def _gaps(dataset: Dataset, min_others: int, alpha: float) -> tuple[list[GapRow], float | None]:
    gold = {name: (sum(seq), len(seq)) for name, seq in dataset.outcomes().items()}
    ordinary = majority_agreement(dataset, min_others)
    names = sorted(set(gold) & set(ordinary))
    if len(names) < 3:
        return [], None
    raw = {name: gold[name][0] / gold[name][1] - ordinary[name][0] / ordinary[name][1]
           for name in names}
    baseline = median(raw.values())
    partial = []
    for name in names:
        correct, n = gold[name]
        agree, compared = ordinary[name]
        z = gap_z(correct, n, agree, compared, baseline)
        partial.append((name, z, norm_sf(z)))
    q_values = benjamini_hochberg([row[2] for row in partial])
    rows = []
    for (name, z, p_value), q_value in zip(partial, q_values, strict=True):
        correct, n = gold[name]
        agree, compared = ordinary[name]
        rows.append(
            GapRow(
                annotator=name,
                gold_n=n,
                gold_correct=correct,
                gold_accuracy=correct / n,
                ordinary_n=compared,
                ordinary_agree=agree,
                agreement=agree / compared,
                gap=raw[name],
                excess=raw[name] - baseline,
                z=z,
                p_value=p_value,
                q_value=q_value,
                flagged=q_value <= alpha,
            )
        )
    return rows, baseline


def exposure(
    dataset: Dataset,
    alpha: float = 0.05,
    min_answers: int = 6,
    min_others: int = 2,
    max_showing: int = 4,
    confidence: float = 0.95,
) -> ExposureResult:
    """Run the three exposure checks on a dataset whose judgements are in time order.

    Per-item trends are tested for gold items with at least ``min_answers``
    first-time answers, and corrected across items by Benjamini-Hochberg at
    level ``alpha``; so are the per-annotator gaps.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie strictly between 0 and 1, got {alpha}")
    if min_answers < 2 or min_others < 1 or max_showing < 2:
        raise ValueError("need min_answers >= 2, min_others >= 1 and max_showing >= 2")
    dataset.require_gold()
    showings, repeat = _showings(dataset, max_showing, confidence)
    item_trends, circulation = _circulation(dataset, min_answers, alpha)
    gaps, baseline = _gaps(dataset, min_others, alpha)
    return ExposureResult(
        showings=showings,
        repeat_trend=repeat,
        item_trends=item_trends,
        circulation_trend=circulation,
        gaps=gaps,
        median_gap=baseline,
        alpha=alpha,
    )
