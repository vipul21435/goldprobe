import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import stats

from goldprobe import from_rows, score, simulate
from goldprobe.data import InputError
from goldprobe.intervals import benjamini_hochberg


def rows_for(counts, item_prefix="g"):
    """One row per answer: annotator name -> (correct, total), a fresh gold item each time."""
    rows = []
    for name, (correct, total) in counts.items():
        for index in range(total):
            label = "A" if index < correct else "B"
            rows.append({"annotator": name, "item": f"{item_prefix}{index}", "label": label,
                         "gold": "A"})
    return rows


def test_counts_intervals_and_flags_by_hand():
    counts = {"ann": (48, 50), "bob": (27, 50), "cy": (45, 50), "dee": (38, 50), "eve": (46, 50)}
    result = score(from_rows(rows_for(counts)), threshold=0.8, fdr=0.05)
    by_name = {row.annotator: row for row in result.annotators}
    assert [row.annotator for row in result.annotators] == sorted(counts)
    for name, (correct, total) in counts.items():
        row = by_name[name]
        assert (row.correct, row.n, row.accuracy) == (correct, total, correct / total)
        assert row.p_value == pytest.approx(stats.binom.cdf(correct, total, 0.8), rel=1e-9)
        assert row.upper == pytest.approx(stats.beta.ppf(0.95, correct + 1, total - correct))
        assert row.clopper_pearson[0] < row.jeffreys[0] < row.accuracy < row.jeffreys[1]
        assert row.shrunk_interval[0] < row.shrunk < row.shrunk_interval[1]
        assert 0 < row.weight < 1
    expected_q = benjamini_hochberg([by_name[name].p_value for name in sorted(counts)])
    assert [row.q_value for row in result.annotators] == pytest.approx(expected_q)
    assert [row.annotator for row in result.flagged] == ["bob"]
    assert by_name["bob"].upper < 0.8 < by_name["dee"].upper
    # Shrinkage pulls every annotator towards the prior mean.
    assert by_name["bob"].shrunk > by_name["bob"].accuracy
    assert by_name["ann"].shrunk < by_name["ann"].accuracy
    assert not result.fit.pooled and result.threshold == 0.8


def test_correction_keeps_a_borderline_annotator_unflagged():
    counts = {f"a{i:02d}": (46, 50) for i in range(19)}
    counts["low"] = (34, 50)
    result = score(from_rows(rows_for(counts)), threshold=0.8)
    low = next(row for row in result.annotators if row.annotator == "low")
    # Alone, the upper bound is below the threshold; among twenty annotators it is not enough.
    assert low.p_value < 0.05 and low.upper < 0.8
    assert low.q_value > 0.05 and not low.flagged
    assert result.flagged == []


def test_single_annotator_has_no_shrinkage():
    result = score(from_rows(rows_for({"solo": (8, 10)})))
    row = result.annotators[0]
    assert result.fit is None
    assert (row.shrunk, row.shrunk_interval, row.weight) == (None, None, None)
    assert row.q_value == row.p_value


def test_pooled_fit_gives_no_shrunk_interval():
    result = score(from_rows(rows_for({"a": (18, 20), "b": (27, 30), "c": (36, 40)})))
    assert result.fit.pooled
    assert all(row.shrunk == pytest.approx(0.9, abs=1e-4) for row in result.annotators)
    assert all(row.shrunk_interval is None for row in result.annotators)


def item_rows(answers, gold="A", item="g1"):
    return [{"annotator": f"a{i}", "item": item, "label": label, "gold": gold}
            for i, label in enumerate(answers)]


def filler(annotators=8, items=12):
    return [{"annotator": f"a{i}", "item": f"easy{j}", "label": "A", "gold": "A"}
            for i in range(annotators) for j in range(items)]


def test_item_verdicts_separate_a_wrong_gold_from_a_hard_item():
    rows = filler()
    rows += item_rows(["B", "B", "B", "B", "B", "A", "B", "C"], item="wrong")
    rows += item_rows(["B", "C", "D", "A", "A", "B", "C", "D"], item="hard")
    rows += item_rows(["A", "A", "A", "A", "A", "A", "A", "B"], item="fine")
    result = score(from_rows(rows))
    by_item = {row.item: row for row in result.items}
    wrong, hard, fine = by_item["wrong"], by_item["hard"], by_item["fine"]
    assert (wrong.correct, wrong.n, wrong.rival, wrong.rival_count) == (1, 8, "B", 6)
    assert wrong.verdict == "check gold"
    assert (hard.rival, hard.rival_count, hard.verdict) == ("B", 2, "hard")
    assert fine.verdict == "" and by_item["easy0"].rival is None
    assert [row.item for row in result.suspect_items] == ["wrong"]
    assert wrong.p_value < 1e-4 and wrong.q_value <= 0.05
    assert wrong.expected > 7 and fine.interval[0] < fine.accuracy < fine.interval[1]
    assert by_item["easy0"].p_value == 1.0


def test_min_responses_guards_small_items():
    rows = filler(annotators=2) + item_rows(["B", "B"], item="tiny")
    by_item = {row.item: row for row in score(from_rows(rows)).items}
    assert by_item["tiny"].verdict != "check gold"
    by_item = {row.item: row for row in score(from_rows(rows), min_responses=2).items}
    assert by_item["tiny"].verdict == "check gold"


def test_expected_count_leaves_the_item_itself_out():
    # Each annotator is perfect elsewhere, so the expected count on the odd item is high
    # even though everyone missed it.
    rows = filler(annotators=4, items=20) + item_rows(["B", "C", "D", "B"], item="odd")
    odd = next(row for row in score(from_rows(rows)).items if row.item == "odd")
    assert odd.correct == 0 and odd.expected > 3.5


def test_first_only_drops_repeat_answers():
    rows = [
        {"annotator": "ann", "item": "g1", "label": "B", "gold": "A"},
        {"annotator": "ann", "item": "g1", "label": "A", "gold": "A"},
        {"annotator": "ann", "item": "g1", "label": "A", "gold": "A"},
        {"annotator": "bob", "item": "g1", "label": "A", "gold": "A"},
        {"annotator": "cat", "item": "o1", "label": "A"},
    ]
    everything = score(from_rows(rows))
    first = score(from_rows(rows), first_only=True)
    assert [(r.correct, r.n) for r in everything.annotators] == [(2, 3), (1, 1)]
    assert [(r.correct, r.n) for r in first.annotators] == [(0, 1), (1, 1)]
    assert everything.without_gold == ["cat"] and first.first_only


def test_simulated_faults_are_found():
    sim = simulate(seed=3)
    result = score(from_rows(sim.rows), threshold=0.85)
    assert {row.annotator for row in result.flagged} == set(sim.weak)
    assert [row.item for row in result.suspect_items] == sim.wrong_gold
    hard = {row.item for row in result.items if row.verdict == "hard"}
    assert set(sim.hard_gold) <= hard


answer_counts = st.integers(1, 40).flatmap(lambda n: st.tuples(st.integers(0, n), st.just(n)))


@given(st.lists(answer_counts, min_size=1, max_size=8), st.floats(0.3, 0.95))
@settings(max_examples=50, deadline=None)
def test_score_invariants(pairs, threshold):
    counts = {f"a{i}": pair for i, pair in enumerate(pairs)}
    result = score(from_rows(rows_for(counts)), threshold=threshold)
    assert len(result.annotators) == len(pairs)
    for row in result.annotators:
        low, high = row.clopper_pearson
        assert 0.0 <= low <= row.accuracy <= high <= 1.0
        assert low - 1e-9 <= row.jeffreys[0] <= row.jeffreys[1] <= high + 1e-9
        assert row.p_value - 1e-12 <= row.q_value <= 1.0
        if row.flagged:
            assert row.upper < threshold + 1e-9
        if row.shrunk is not None:
            assert 0.0 <= row.shrunk <= 1.0
    assert sum(item.n for item in result.items) == sum(n for _, n in pairs)
    for item in result.items:
        assert 0.0 <= item.expected <= item.n and 0.0 <= item.p_value <= 1.0


def test_score_errors():
    data = from_rows(rows_for({"a": (3, 4)}))
    for kwargs in (dict(threshold=1.0), dict(confidence=0.0), dict(fdr=1.5)):
        with pytest.raises(ValueError):
            score(data, **kwargs)
    with pytest.raises(InputError, match="no answer to a gold item"):
        score(from_rows([{"annotator": "a", "item": "i", "label": "x"}]))
