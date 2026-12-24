"""How often the simulator's planted faults are found, over many seeds.

Run from the repository root:

    python examples/recovery.py 200

Each seed's default simulation is scored (threshold 0.85) and checked for
exposure, and the findings are compared with what was planted. The last
column is the share of a run's flags that are false, averaged over the runs
(a run without flags counts as zero). A flagged annotator counts as false
when the accuracy drawn for them is at least the threshold, a flagged item
when it is not the leaked one, and a flagged gap when the annotator is
neither a spotter nor weak (remembered repeats give weak annotators a real gap).
"""

from __future__ import annotations

import sys
from collections import Counter

from goldprobe import exposure, from_rows, score, simulate

THRESHOLD = 0.85


def main(seeds: int) -> None:
    t: Counter[str] = Counter()
    fdp: Counter[str] = Counter()  # false discovery proportion, summed over runs
    for seed in range(seeds):
        sim = simulate(seed=seed)
        data = from_rows(sim.rows)
        weak, spotters = set(sim.weak), set(sim.spotters)
        able = {name for name, p in sim.accuracy.items() if p >= THRESHOLD}

        for key, first_only in (("all", False), ("first", True)):
            result = score(data, threshold=THRESHOLD, first_only=first_only)
            flagged = {row.annotator for row in result.flagged}
            t[f"weak_{key}"] += len(flagged & weak)
            t[f"other_{key}"] += len(flagged - weak)
            t[f"able_{key}"] += len((flagged - weak) & able)
            fdp[f"score_{key}"] += len(flagged & able) / max(len(flagged), 1)
            if not first_only:
                suspects = {row.item for row in result.suspect_items}
                t["wrong"] += len(suspects & set(sim.wrong_gold))
                t["suspect_other"] += len(suspects - set(sim.wrong_gold))
        t["weak_total"] += len(weak)
        t["other_total"] += len(sim.accuracy) - len(weak)
        t["wrong_total"] += len(sim.wrong_gold)

        exposed = exposure(data)
        trends = {row.item for row in exposed.item_trends if row.flagged}
        t["leak"] += len(trends & set(sim.leaked))
        t["leak_total"] += len(sim.leaked)
        t["trend_other"] += len(trends - set(sim.leaked))
        fdp["trend"] += len(trends - set(sim.leaked)) / max(len(trends), 1)
        gaps = {row.annotator for row in exposed.gaps if row.flagged}
        t["spotter"] += len(gaps & spotters)
        t["spotter_total"] += len(spotters)
        t["gap_weak"] += len(gaps & weak)
        t["gap_other"] += len(gaps - spotters - weak)
        fdp["gap"] += len(gaps - spotters - weak) / max(len(gaps), 1)
        repeat = exposed.repeat_trend.p_value
        t["repeat"] += repeat is not None and repeat <= exposed.alpha

    honest = t["other_total"] - t["spotter_total"]
    print(f"{seeds} simulations with the default settings (seeds 0 to {seeds - 1})")
    print()
    print("| planted fault | check | found | flagged without the fault | mean false share |")
    print("| --- | --- | --- | --- | --- |")
    for key, name in (("all", "score, all answers"), ("first", "score --first-only")):
        print(
            f"| weak annotator | {name} | {t[f'weak_{key}']} of {t['weak_total']} "
            f"| {t[f'other_{key}']} of {t['other_total']} annotators, {t[f'able_{key}']} of them "
            f"with a drawn accuracy of {THRESHOLD} or more | {fdp[f'score_{key}'] / seeds:.3f} |"
        )
    print(f"| wrong gold answer | score, verdict check gold | {t['wrong']} of {t['wrong_total']} "
          f"| {t['suspect_other']} items | - |")
    print(f"| leaked gold item | exposure, item trend | {t['leak']} of {t['leak_total']} "
          f"| {t['trend_other']} items | {fdp['trend'] / seeds:.3f} |")
    print(f"| gold spotter | exposure, gold gap | {t['spotter']} of {t['spotter_total']} "
          f"| {t['gap_other']} of {honest} other annotators, and {t['gap_weak']} of "
          f"{t['weak_total']} weak ones | {fdp['gap'] / seeds:.3f} |")
    print(f"| remembered repeats | exposure, repeat trend | {t['repeat']} of {seeds} runs "
          "| - | - |")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 200)
