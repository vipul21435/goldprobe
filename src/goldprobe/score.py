"""Score annotators on gold items and gold items on how often they are missed."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from .data import Dataset
from .intervals import benjamini_hochberg, clopper_pearson, jeffreys, lower_tail_p, upper_bound
from .shrink import BetaBinomialFit, fit_beta_binomial
from .special import poisson_binomial_cdf


@dataclass(frozen=True)
class AnnotatorScore:
    """One annotator's accuracy on gold items.

    ``upper`` is the one-sided Clopper-Pearson bound at confidence 1 - fdr and
    ``p_value`` the exact probability of this few correct answers at the
    threshold accuracy. ``flagged`` is the Benjamini-Hochberg decision.
    """

    annotator: str
    n: int
    correct: int
    accuracy: float
    clopper_pearson: tuple[float, float]
    jeffreys: tuple[float, float]
    shrunk: float | None
    shrunk_interval: tuple[float, float] | None
    weight: float | None
    upper: float
    p_value: float
    q_value: float
    flagged: bool


@dataclass(frozen=True)
class ItemScore:
    """How one gold item fared.

    ``expected`` is the number of correct answers these annotators would give
    judging by their accuracy on the other gold items, and ``p_value`` the exact
    probability of this few. ``rival`` is the most common answer other than the
    gold one. ``verdict`` is ``"check gold"`` when more than half of the answers
    agree on the rival, ``"hard"`` when the item is missed by most or by
    significantly more than expected, and empty otherwise.
    """

    item: str
    gold: str
    n: int
    correct: int
    accuracy: float
    interval: tuple[float, float]
    expected: float
    p_value: float
    q_value: float
    rival: str | None
    rival_count: int
    verdict: str


@dataclass(frozen=True)
class ScoreResult:
    annotators: list[AnnotatorScore]
    items: list[ItemScore]
    fit: BetaBinomialFit | None
    threshold: float
    confidence: float
    fdr: float
    first_only: bool
    without_gold: list[str]

    @property
    def flagged(self) -> list[AnnotatorScore]:
        return [row for row in self.annotators if row.flagged]

    @property
    def suspect_items(self) -> list[ItemScore]:
        return [row for row in self.items if row.verdict == "check gold"]


def _rate(name: str, value: float) -> None:
    if not 0.0 < value < 1.0:
        raise ValueError(f"{name} must lie strictly between 0 and 1, got {value}")


def score(
    dataset: Dataset,
    threshold: float = 0.8,
    confidence: float = 0.95,
    fdr: float = 0.05,
    first_only: bool = False,
    min_responses: int = 3,
) -> ScoreResult:
    """Score every annotator and every gold item of a dataset.

    An annotator is flagged when the exact test of "accuracy is at least
    ``threshold``" is rejected by the Benjamini-Hochberg procedure at level
    ``fdr`` across all annotators. With ``first_only`` only an annotator's
    first answer to each gold item counts.
    """
    _rate("the threshold", threshold)
    _rate("the confidence", confidence)
    _rate("the false discovery rate", fdr)
    dataset.require_gold()
    answers = dataset.gold_judgements(first_only)
    tallies: dict[str, list[int]] = {}
    for judgement in answers:
        tally = tallies.setdefault(judgement.annotator, [0, 0])
        tally[0] += dataset.is_correct(judgement)
        tally[1] += 1
    names = sorted(tallies)
    fit = None
    if len(names) >= 2:
        fit = fit_beta_binomial([(tallies[name][0], tallies[name][1]) for name in names])

    p_values = [lower_tail_p(tallies[name][0], tallies[name][1], threshold) for name in names]
    q_values = benjamini_hochberg(p_values)
    annotators = []
    for name, p_value, q_value in zip(names, p_values, q_values, strict=True):
        correct, n = tallies[name]
        annotators.append(
            AnnotatorScore(
                annotator=name,
                n=n,
                correct=correct,
                accuracy=correct / n,
                clopper_pearson=clopper_pearson(correct, n, confidence),
                jeffreys=jeffreys(correct, n, confidence),
                shrunk=fit.shrunk(correct, n) if fit else None,
                shrunk_interval=(
                    fit.interval(correct, n, confidence) if fit and not fit.pooled else None
                ),
                weight=fit.weight(n) if fit else None,
                upper=upper_bound(correct, n, 1.0 - fdr),
                p_value=p_value,
                q_value=q_value,
                flagged=q_value <= fdr,
            )
        )

    items = _score_items(dataset, answers, tallies, fit, confidence, fdr, min_responses)
    everyone = {judgement.annotator for judgement in dataset.judgements}
    return ScoreResult(
        annotators=annotators,
        items=items,
        fit=fit,
        threshold=threshold,
        confidence=confidence,
        fdr=fdr,
        first_only=first_only,
        without_gold=sorted(everyone - set(names)),
    )


def _score_items(
    dataset: Dataset,
    answers: list,
    tallies: dict[str, list[int]],
    fit: BetaBinomialFit | None,
    confidence: float,
    fdr: float,
    min_responses: int,
) -> list[ItemScore]:
    by_item: dict[str, list] = {}
    for judgement in answers:
        by_item.setdefault(judgement.item, []).append(judgement)
    # Prior pseudo-counts for an annotator's accuracy on the other items.
    prior_a, prior_b = (fit.alpha, fit.beta) if fit else (0.5, 0.5)

    partial = []
    for item in sorted(by_item):
        responses = by_item[item]
        own: dict[str, list[int]] = {}
        for judgement in responses:
            tally = own.setdefault(judgement.annotator, [0, 0])
            tally[0] += dataset.is_correct(judgement)
            tally[1] += 1
        chances = []
        for judgement in responses:
            correct, n = tallies[judgement.annotator]
            here_correct, here_n = own[judgement.annotator]
            chances.append(
                (prior_a + correct - here_correct) / (prior_a + prior_b + n - here_n)
            )
        n = len(responses)
        correct = sum(dataset.is_correct(judgement) for judgement in responses)
        wrong = Counter(j.label for j in responses if not dataset.is_correct(j))
        rival, rival_count = min(wrong.items(), key=lambda kv: (-kv[1], kv[0]), default=(None, 0))
        partial.append(
            (item, n, correct, sum(chances), poisson_binomial_cdf(correct, chances), rival,
             rival_count)
        )

    q_values = benjamini_hochberg([row[4] for row in partial])
    items = []
    for (item, n, correct, expected, p_value, rival, rival_count), q_value in zip(
        partial, q_values, strict=True
    ):
        enough = n >= min_responses
        if enough and 2 * rival_count > n:
            verdict = "check gold"
        elif q_value <= fdr or (enough and 2 * correct < n):
            verdict = "hard"
        else:
            verdict = ""
        items.append(
            ItemScore(
                item=item,
                gold=dataset.gold[item],
                n=n,
                correct=correct,
                accuracy=correct / n,
                interval=jeffreys(correct, n, confidence),
                expected=expected,
                p_value=p_value,
                q_value=q_value,
                rival=rival,
                rival_count=rival_count,
                verdict=verdict,
            )
        )
    return items
