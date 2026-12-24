"""The Python API on the bundled example file.

Run from the repository root:

    python examples/quickstart.py
"""

from __future__ import annotations

from pathlib import Path

from goldprobe import Sprt, exposure, find_plan, load, score

data = load(Path(__file__).with_name("judgements.csv"))

result = score(data, threshold=0.85)
print(f"prior Beta({result.fit.alpha:.2f}, {result.fit.beta:.2f}), mean {result.fit.mean:.3f}")
for row in result.flagged:
    print(
        f"{row.annotator}: {row.correct}/{row.n} correct, raw {row.accuracy:.3f}, "
        f"shrunk {row.shrunk:.3f}, upper bound {row.upper:.3f}, q = {row.q_value:.4f}"
    )
for item in result.suspect_items:
    print(
        f"{item.item}: gold {item.gold}, but {item.rival_count} of {item.n} answers say "
        f"{item.rival}"
    )

test = Sprt(p0=0.9, p1=0.75, alpha=0.05, beta=0.05)
for name, outcomes in data.outcomes().items():
    run = test.run(outcomes)
    if run.decision == "fail":
        print(f"{name}: failed the sequential test after {run.items} gold items")
point = test.oc(0.9)
print(f"at accuracy 0.9 the test fails {point.p_fail:.4f} of annotators, "
      f"after {point.mean_items:.1f} gold items on average")

plan = find_plan(p0=0.9, p1=0.75, alpha=0.05, power=0.9)
print(f"fixed test: {plan.n} gold items, flag at most {plan.flag_at_most} correct")

print("exposure findings:", ", ".join(exposure(data).findings))
