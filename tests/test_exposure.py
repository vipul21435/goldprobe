import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest

from goldprobe import exposure, from_rows, simulate
from goldprobe.data import InputError
from goldprobe.exposure import gap_z, majority_agreement, pooled_trend, sequence_p


def test_pooled_trend_by_hand():
    # One sequence of four answers, the two correct ones last: W = 3 + 4 = 7,
    # E[W] = 2 * 5 / 2 = 5, Var[W] = 2 * 2 * 5 / 12 = 5 / 3.
    trend = pooled_trend([[False, False, True, True]])
    assert (trend.strata, trend.excess) == (1, 2.0)
    assert trend.variance == pytest.approx(5 / 3)
    assert trend.z == pytest.approx(2 / math.sqrt(5 / 3))
    assert trend.p_value == pytest.approx(stats.norm.sf(trend.z))
    # Sequences that are all right or all wrong carry no information.
    same = pooled_trend([[False, False, True, True], [True, True], [False], []])
    assert (same.strata, same.z) == (1, trend.z)
    empty = pooled_trend([[True, True], [False, False]])
    assert (empty.strata, empty.z, empty.p_value) == (0, None, None)


def test_pooled_trend_adds_strata_and_has_a_sign():
    rising = pooled_trend([[False, True]] * 30)
    falling = pooled_trend([[True, False]] * 30)
    assert rising.z == pytest.approx(-falling.z) and rising.z > 5
    assert rising.p_value < 1e-6 and falling.p_value > 1 - 1e-6
    assert pooled_trend([[False, True], [True, False]] * 10).z == pytest.approx(0.0)


@given(st.lists(st.booleans(), min_size=2, max_size=22))
@settings(max_examples=150, deadline=None)
def test_sequence_p_is_the_exact_mann_whitney_test(outcomes):
    late = [rank for rank, ok in enumerate(outcomes, start=1) if ok]
    early = [rank for rank, ok in enumerate(outcomes, start=1) if not ok]
    if not late or not early:
        assert sequence_p(outcomes) == 1.0
        return
    reference = stats.mannwhitneyu(late, early, alternative="greater", method="exact").pvalue
    assert sequence_p(outcomes) == pytest.approx(reference, abs=1e-10)


def ordinary(item, **answers):
    return [{"annotator": name, "item": item, "label": label} for name, label in answers.items()]


def test_majority_agreement_by_hand():
    rows = (
        ordinary("o1", ann="X", bob="X", cy="X", dee="Y")  # everyone but dee agrees
        + ordinary("o2", ann="X", bob="Y", cy="Z")  # the others always tie: nobody is compared
        + ordinary("o3", ann="X", bob="X")  # one other annotator is too few
        + ordinary("o4", ann="Y", bob="X", cy="X", dee="X", eve="Y")
    )
    rows.append({"annotator": "ann", "item": "g1", "label": "A", "gold": "A"})
    result = majority_agreement(from_rows(rows))
    # o4: for ann and eve the others say X three times to one; for the rest it is two each.
    assert result == {"ann": (1, 2), "bob": (1, 1), "cy": (1, 1), "dee": (0, 1), "eve": (0, 1)}
    with_one = majority_agreement(from_rows(rows), min_others=1)
    assert with_one["ann"] == (2, 3) and with_one["bob"] == (2, 2)


def test_only_the_first_answer_to_an_ordinary_item_counts():
    rows = ordinary("o1", ann="X", bob="X", cy="X") + ordinary("o1", ann="Y")
    assert majority_agreement(from_rows(rows))["ann"] == (1, 1)


@given(st.integers(5, 80), st.integers(20, 300), st.data())
@settings(max_examples=100, deadline=None)
def test_gap_z_without_baseline_is_the_pooled_two_proportion_test(n, compared, data):
    correct = data.draw(st.integers(0, n))
    agree = data.draw(st.integers(0, compared))
    if correct + agree in (0, n + compared):
        return
    reference, _ = proportions_ztest([correct, agree], [n, compared])
    assert gap_z(correct, n, agree, compared) == pytest.approx(reference, rel=1e-9, abs=1e-9)


def test_gap_z_uses_the_baseline():
    assert gap_z(45, 50, 160, 200, baseline=0.1) == pytest.approx(0.0, abs=1e-12)
    assert gap_z(45, 50, 160, 200, baseline=0.05) > 0 > gap_z(45, 50, 160, 200, baseline=0.2)
    # Perfect scores on both sides still give a finite statistic.
    assert math.isfinite(gap_z(50, 50, 200, 200)) and math.isfinite(gap_z(0, 50, 0, 200, 0.1))


def test_simulated_exposure_is_found():
    sim = simulate(seed=3)
    result = exposure(from_rows(sim.rows))
    assert [row.annotator for row in result.gaps if row.flagged][:1] == sim.spotters
    assert {row.item for row in result.item_trends if row.flagged} == set(sim.leaked)
    assert result.repeat_trend.p_value < 0.001
    showings = {row.showing: row for row in result.showings}
    assert list(showings) == ["1", "2", "3", "4+"]
    assert showings["2"].accuracy > showings["1"].accuracy
    assert sum(row.answers for row in result.showings) == sum(1 for r in sim.rows if r["gold"])
    assert f"annotator {sim.spotters[0]}" in result.findings
    assert f"item {sim.leaked[0]}" in result.findings
    assert "repeat trend" in result.findings


def test_clean_simulation_raises_no_alarm():
    quiet = dict(weak=0, spotters=0, wrong_gold=0, hard_gold=0, leaked=0, memory=0.0)
    alarms = 0
    for seed in range(8):
        result = exposure(from_rows(simulate(seed=seed, **quiet).rows))
        alarms += bool(result.findings)
        assert result.median_gap is not None and len(result.gaps) == 30
        assert all(abs(row.excess - (row.gap - result.median_gap)) < 1e-12 for row in result.gaps)
    assert alarms <= 2


def test_item_trend_rows():
    # Ten first-time answers to one gold item: wrong five times, then right five times.
    rows = [{"annotator": f"a{i}", "item": "g1", "label": "A" if i >= 5 else "B", "gold": "A"}
            for i in range(10)]
    result = exposure(from_rows(rows))
    (row,) = result.item_trends
    assert (row.answers, row.correct, row.early_accuracy, row.late_accuracy) == (10, 5, 0.0, 1.0)
    assert row.p_value == pytest.approx(1 / math.comb(10, 5))
    assert row.flagged and result.findings == ["circulation trend", "item g1"]
    assert result.gaps == [] and result.median_gap is None
    assert result.repeat_trend.z is None
    assert exposure(from_rows(rows), min_answers=11).item_trends == []


def test_exposure_errors():
    data = from_rows([{"annotator": "a", "item": "g", "label": "x", "gold": "x"}])
    for kwargs in (dict(alpha=0.0), dict(min_answers=1), dict(min_others=0), dict(max_showing=1)):
        with pytest.raises(ValueError):
            exposure(data, **kwargs)
    with pytest.raises(InputError):
        exposure(from_rows([{"annotator": "a", "item": "i", "label": "x"}]))
