"""How often the simulator's planted faults are found, over many seeds.

Run from the repository root:

    python examples/recovery.py 200

Each seed's default simulation is scored (threshold 0.85) and checked for
exposure, and the findings are compared with what was planted.
"""

from __future__ import annotations

import sys

from goldprobe import exposure, from_rows, score, simulate


def main(seeds: int) -> None:
    tally = {key: 0 for key in (
        "weak", "weak_first", "weak_total", "clean", "clean_first", "clean_total",
        "wrong", "wrong_total", "suspect_other", "leak", "leak_total", "trend_other",
        "spotter", "spotter_total", "gap_weak", "gap_other", "repeat",
    )}
    for seed in range(seeds):
        sim = simulate(seed=seed)
        data = from_rows(sim.rows)
        weak, spotters = set(sim.weak), set(sim.spotters)

        scored = score(data, threshold=0.85)
        flagged = {row.annotator for row in scored.flagged}
        first = {row.annotator for row in score(data, threshold=0.85, first_only=True).flagged}
        tally["weak"] += len(flagged & weak)
        tally["weak_first"] += len(first & weak)
        tally["weak_total"] += len(weak)
        tally["clean"] += len(flagged - weak)
        tally["clean_first"] += len(first - weak)
        tally["clean_total"] += len(scored.annotators) - len(weak)
        suspects = {row.item for row in scored.suspect_items}
        tally["wrong"] += len(suspects & set(sim.wrong_gold))
        tally["wrong_total"] += len(sim.wrong_gold)
        tally["suspect_other"] += len(suspects - set(sim.wrong_gold))

        exposed = exposure(data)
        trends = {row.item for row in exposed.item_trends if row.flagged}
        tally["leak"] += len(trends & set(sim.leaked))
        tally["leak_total"] += len(sim.leaked)
        tally["trend_other"] += len(trends - set(sim.leaked))
        gaps = {row.annotator for row in exposed.gaps if row.flagged}
        tally["spotter"] += len(gaps & spotters)
        tally["spotter_total"] += len(spotters)
        tally["gap_weak"] += len(gaps & weak)
        tally["gap_other"] += len(gaps - spotters - weak)
        repeat = exposed.repeat_trend.p_value
        tally["repeat"] += repeat is not None and repeat <= exposed.alpha

    t = tally
    others = t["clean_total"] - t["spotter_total"]
    print(f"{seeds} simulations with the default settings (seeds 0 to {seeds - 1})")
    print()
    print("| planted fault | check | found | flagged without the fault |")
    print("| --- | --- | --- | --- |")
    print(f"| weak annotator | score, all answers | {t['weak']} of {t['weak_total']} "
          f"| {t['clean']} of {t['clean_total']} annotators |")
    print(f"| weak annotator | score --first-only | {t['weak_first']} of {t['weak_total']} "
          f"| {t['clean_first']} of {t['clean_total']} annotators |")
    print(f"| wrong gold answer | score, verdict check gold | {t['wrong']} of {t['wrong_total']} "
          f"| {t['suspect_other']} items |")
    print(f"| leaked gold item | exposure, item trend | {t['leak']} of {t['leak_total']} "
          f"| {t['trend_other']} items |")
    print(f"| gold spotter | exposure, gold gap | {t['spotter']} of {t['spotter_total']} "
          f"| {t['gap_other']} of {others} annotators (and {t['gap_weak']} of "
          f"{t['weak_total']} weak ones) |")
    print(f"| remembered repeats | exposure, repeat trend | {t['repeat']} of {seeds} runs | - |")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 200)
