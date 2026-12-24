import hashlib
import json

import pytest

from goldprobe import from_rows, simulate


def digest(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def test_same_seed_same_rows():
    first, second = simulate(seed=5), simulate(seed=5)
    assert first.rows == second.rows and first.accuracy == second.accuracy
    assert simulate(seed=6).rows != first.rows


def test_shape_of_the_default_simulation():
    sim = simulate(seed=1)
    assert len(sim.rows) == 30 * 240
    assert set(sim.rows[0]) == {"annotator", "item", "label", "gold"}
    assert len(sim.accuracy) == 30
    assert (len(sim.weak), len(sim.spotters)) == (2, 1)
    assert (len(sim.wrong_gold), len(sim.hard_gold), len(sim.leaked)) == (1, 1, 1)
    assert not set(sim.weak) & set(sim.spotters)
    assert len(set(sim.wrong_gold) | set(sim.hard_gold) | set(sim.leaked)) == 3
    gold_rows = [row for row in sim.rows if row["gold"]]
    assert 0.15 < len(gold_rows) / len(sim.rows) < 0.25
    assert all(row["item"].startswith("g") for row in gold_rows)
    assert all(row["label"] in "ABCD" for row in sim.rows)
    # Every annotator answers in every round, so the rows are in time order.
    assert [row["annotator"] for row in sim.rows[:30]] == sorted(sim.accuracy)


def test_planted_accuracies_show_in_the_data():
    sim = simulate(seed=2, memory=0.0, annotators=40, items_per_annotator=400,
                   ordinary_items=1200)
    outcomes = from_rows(sim.rows).outcomes()
    rate = {name: sum(seq) / len(seq) for name, seq in outcomes.items()}
    for name in sim.weak:
        assert rate[name] < 0.65
    for name in sim.spotters:
        assert rate[name] > 0.85
    strong = [rate[name] for name in rate if name not in sim.weak]
    assert sum(strong) / len(strong) > 0.8


def test_rows_do_not_depend_on_the_python_version():
    # Pinned on one interpreter; the suite runs on others and must reproduce it.
    sim = simulate(seed=7, annotators=6, gold_items=8, ordinary_items=40, items_per_annotator=30)
    assert digest(sim.rows) == "45119f383c10d01107202b2960b745ae58b07f3f74c741e937d9fa7991e45311"


def test_no_planted_faults_and_other_labels():
    sim = simulate(seed=0, weak=0, spotters=0, wrong_gold=0, hard_gold=0, leaked=0,
                   labels=("yes", "no"), annotators=3, gold_items=4, ordinary_items=20,
                   items_per_annotator=20)
    assert sim.weak == sim.spotters == sim.wrong_gold == sim.hard_gold == sim.leaked == []
    assert {row["label"] for row in sim.rows} <= {"yes", "no"}


@pytest.mark.parametrize(
    "kwargs",
    [dict(labels=("A",)), dict(annotators=0), dict(ordinary_items=10), dict(gold_rate=1.5),
     dict(memory=-0.1), dict(weak=40), dict(wrong_gold=20, hard_gold=20)],
)
def test_simulate_argument_errors(kwargs):
    with pytest.raises(ValueError):
        simulate(**kwargs)
