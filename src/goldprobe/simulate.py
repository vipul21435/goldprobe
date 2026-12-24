"""A seeded simulator of annotation work with hidden gold items.

It produces the rows the other commands read, with known problems planted in
them: weak annotators, an annotator who recognises gold items, a gold item
whose recorded answer is wrong, a hard gold item, a gold item whose answer
starts to circulate, and annotators who remember gold items they have already
seen. Only ``random.Random(seed).random()`` and ``betavariate`` are used, so a
seed gives the same rows on every supported Python version.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Simulation:
    """Rows in time order, and what was planted in them."""

    rows: list[dict[str, str]]
    accuracy: dict[str, float]
    weak: list[str] = field(default_factory=list)
    spotters: list[str] = field(default_factory=list)
    wrong_gold: list[str] = field(default_factory=list)
    hard_gold: list[str] = field(default_factory=list)
    leaked: list[str] = field(default_factory=list)


def _pick(rng: random.Random, options: list) -> object:
    return options[int(rng.random() * len(options))]


def _shuffled(rng: random.Random, values: list) -> list:
    values = list(values)
    for i in range(len(values) - 1, 0, -1):
        j = int(rng.random() * (i + 1))
        values[i], values[j] = values[j], values[i]
    return values


def simulate(
    seed: int = 0,
    annotators: int = 30,
    gold_items: int = 30,
    ordinary_items: int = 900,
    items_per_annotator: int = 240,
    gold_rate: float = 0.2,
    labels: tuple[str, ...] = ("A", "B", "C", "D"),
    mean_accuracy: float = 0.92,
    strength: float = 40.0,
    weak: int = 2,
    weak_accuracy: float = 0.5,
    spotters: int = 1,
    wrong_gold: int = 1,
    hard_gold: int = 1,
    leaked: int = 1,
    leak_after: int = 10,
    memory: float = 0.5,
) -> Simulation:
    """Simulate ``annotators`` people each labelling ``items_per_annotator`` items.

    Each item shown is a gold item with probability ``gold_rate``, drawn at
    random from the gold pool (so repeats happen), and otherwise the next of
    the annotator's own random selection of ordinary items. Ordinary
    accuracies are drawn from a beta distribution with the given mean and
    strength. A wrong answer is the item's "confusable" label with probability
    0.7 and any wrong label at random otherwise. A spotter is 97 per cent
    accurate on gold items and 60 per cent on ordinary ones. A leaked item is a
    hard one that nearly everyone gets right once it has been shown
    ``leak_after`` times. With probability ``memory`` an annotator who has seen
    a gold item before repeats its recorded answer.
    """
    if len(labels) < 2:
        raise ValueError("at least two labels are needed")
    if annotators < 1 or gold_items < 1 or items_per_annotator < 1:
        raise ValueError("annotators, gold_items and items_per_annotator must be positive")
    if ordinary_items < items_per_annotator:
        raise ValueError("ordinary_items must be at least items_per_annotator")
    if not 0.0 <= gold_rate <= 1.0 or not 0.0 <= memory <= 1.0:
        raise ValueError("gold_rate and memory must lie between 0 and 1")
    if weak + spotters > annotators or wrong_gold + hard_gold + leaked > gold_items:
        raise ValueError("more planted annotators or gold items than there are in total")
    rng = random.Random(seed)
    names = [f"a{i + 1:02d}" for i in range(annotators)]
    gold_ids = [f"g{i + 1:03d}" for i in range(gold_items)]
    ordinary_ids = [f"o{i + 1:04d}" for i in range(ordinary_items)]

    truth: dict[str, str] = {}
    confusable: dict[str, str] = {}
    for item in gold_ids + ordinary_ids:
        truth[item] = str(_pick(rng, list(labels)))
        confusable[item] = str(_pick(rng, [label for label in labels if label != truth[item]]))

    planted_people = _shuffled(rng, names)
    weak_names = sorted(planted_people[:weak])
    spotter_names = sorted(planted_people[weak : weak + spotters])
    planted_items = _shuffled(rng, gold_ids)
    wrong_ids = sorted(planted_items[:wrong_gold])
    hard_ids = sorted(planted_items[wrong_gold : wrong_gold + hard_gold])
    leaked_ids = sorted(planted_items[wrong_gold + hard_gold : wrong_gold + hard_gold + leaked])

    recorded = {item: truth[item] for item in gold_ids}
    for item in wrong_ids:
        recorded[item] = confusable[item]

    accuracy = {}
    for name in names:
        drawn = rng.betavariate(mean_accuracy * strength, (1.0 - mean_accuracy) * strength)
        accuracy[name] = weak_accuracy if name in weak_names else drawn
    queues = {name: _shuffled(rng, ordinary_ids)[:items_per_annotator] for name in names}

    def answer(item: str, chance: float) -> str:
        if rng.random() < chance:
            return truth[item]
        if rng.random() < 0.7:
            return confusable[item]
        return str(_pick(rng, [label for label in labels if label != truth[item]]))

    shown: dict[str, int] = {}
    seen: set[tuple[str, str]] = set()
    rows: list[dict[str, str]] = []
    for _ in range(items_per_annotator):
        for name in names:
            if rng.random() < gold_rate:
                item = str(_pick(rng, gold_ids))
                chance = 0.97 if name in spotter_names else accuracy[name]
                if item in hard_ids:
                    chance *= 0.5
                if item in leaked_ids:
                    chance *= 0.3
                remembered = (name, item) in seen and rng.random() < memory
                circulating = item in leaked_ids and shown.get(item, 0) >= leak_after
                if remembered or (circulating and rng.random() < 0.98):
                    label = recorded[item]
                else:
                    label = answer(item, chance)
                shown[item] = shown.get(item, 0) + 1
                seen.add((name, item))
                rows.append({"annotator": name, "item": item, "label": label,
                             "gold": recorded[item]})
            else:
                item = queues[name].pop()
                chance = 0.6 if name in spotter_names else accuracy[name]
                rows.append({"annotator": name, "item": item, "label": answer(item, chance),
                             "gold": ""})
    return Simulation(
        rows=rows,
        accuracy=accuracy,
        weak=weak_names,
        spotters=spotter_names,
        wrong_gold=wrong_ids,
        hard_gold=hard_ids,
        leaked=leaked_ids,
    )
