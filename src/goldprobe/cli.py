"""Command line interface: ``goldprobe <command> ...``.

Exit codes: 0 success with nothing to report, 1 a finding (a flagged annotator,
a failed sequential test, a suspect gold item, a sign of exposure, or a plan
that does not fit the workload), 2 a usage or input error.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .data import Columns, Dataset, load
from .exposure import ExposureResult, Trend, exposure
from .plan import find_plan
from .report import Report, Table, interval, pvalue, rate
from .score import ScoreResult, score
from .simulate import simulate
from .sprt import Sprt


def _open_rate(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if not 0.0 < value < 1.0:
        raise argparse.ArgumentTypeError(f"{text} is not strictly between 0 and 1")
    return value


def _closed_rate(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(f"{text} is not between 0 and 1")
    return value


def _rate_list(text: str) -> list[float]:
    return [_closed_rate(part) for part in text.split(",") if part.strip()]


def _positive(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number") from None
    if value <= 0:
        raise argparse.ArgumentTypeError(f"{text} is not positive")
    return value


def _add_input(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "judgements",
        help="JSON lines or CSV file with one row per answer, in time order ('-' reads "
        "standard input)",
    )
    group = parser.add_argument_group("input")
    group.add_argument("--gold", metavar="FILE", help="separate file of gold answers")
    group.add_argument("--annotator-col", default="annotator", metavar="NAME",
                       help="field naming the annotator (default annotator)")
    group.add_argument("--item-col", default="item", metavar="NAME",
                       help="field naming the item (default item)")
    group.add_argument("--label-col", default="label", metavar="NAME",
                       help="field holding the answer given (default label)")
    group.add_argument("--gold-col", default="gold", metavar="NAME",
                       help="field holding the known answer, empty on ordinary items "
                       "(default gold)")
    group.add_argument(
        "--order-col", metavar="NAME", help="sort rows by this field instead of file order"
    )
    group.add_argument("--ignore-case", action="store_true", help="compare labels without case")


def _add_format(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--format", choices=("text", "json", "markdown"), default="text")


def _dataset(args: argparse.Namespace) -> Dataset:
    columns = Columns(
        args.annotator_col, args.item_col, args.label_col, args.gold_col, args.order_col
    )
    return load(args.judgements, args.gold, columns, args.ignore_case)


def _skipped(dataset: Dataset) -> str | None:
    if not dataset.skipped:
        return None
    if dataset.skipped == 1:
        return "1 row with an empty label was left out."
    return f"{dataset.skipped} rows with an empty label were left out."


# score ------------------------------------------------------------------------------------


def _score_report(result: ScoreResult, dataset: Dataset, top_items: int) -> Report:
    report = Report(data={"command": "score", "skipped_rows": dataset.skipped, **vars(result)})
    answers = sum(row.n for row in result.annotators)
    counted = "first answers" if result.first_only else "answers"
    report.add(
        f"{len(result.annotators)} annotators, {len(result.items)} gold items, "
        f"{answers} {counted} to gold items."
    )
    if note := _skipped(dataset):
        report.add(note)
    if result.without_gold:
        report.add(
            "Answered no gold item and not scored: " + ", ".join(result.without_gold) + "."
        )
    bound = f"upper bound ({100 * (1 - result.fdr):g} %)"
    low = [row for row in result.annotators if row.p_value <= result.fdr or row.flagged]
    if low:
        report.add(
            Table(
                ["annotator", "raw", bound, "p", "q (BH)", "flagged"],
                [
                    [row.annotator, rate(row.accuracy), rate(row.upper), pvalue(row.p_value),
                     pvalue(row.q_value), "yes" if row.flagged else "no"]
                    for row in sorted(low, key=lambda row: row.p_value)
                ],
                title=f"Annotators whose upper bound is below {result.threshold:g}",
            )
        )
        report.add(
            f"{len(result.flagged)} of {len(result.annotators)} annotators flagged at a false "
            f"discovery rate of {result.fdr:g} (Benjamini-Hochberg)."
        )
    else:
        report.add(f"No annotator has an upper bound below {result.threshold:g}.")

    hardest = sorted(result.items, key=lambda row: (row.accuracy, row.p_value, row.item))
    shown = hardest[:top_items]
    if shown:
        report.add(
            Table(
                ["item", "gold", "answers", "correct", "accuracy", "expected", "p", "q (BH)",
                 "top wrong answer", "its count", "verdict"],
                [
                    [row.item, row.gold, row.n, row.correct, rate(row.accuracy),
                     f"{row.expected:.1f}", pvalue(row.p_value), pvalue(row.q_value),
                     row.rival if row.rival is not None else "-", row.rival_count,
                     row.verdict or "-"]
                    for row in shown
                ],
                title=f"Gold items, hardest first ({len(shown)} of {len(result.items)})",
            )
        )
    suspects = result.suspect_items
    if suspects:
        report.add(
            "Most answers agree on one other label for "
            + ", ".join(row.item for row in suspects)
            + ": check the gold answer."
        )
    fit = result.fit
    if fit is None:
        report.add("Shrinkage needs at least two annotators; only raw estimates are shown.")
    elif fit.pooled:
        report.add(
            "Shrinkage: the annotators differ no more than binomial noise explains, so every "
            f"shrunk estimate is the pooled accuracy {rate(fit.mean)}."
        )
    else:
        report.add(
            f"Shrinkage prior fitted by maximum likelihood: Beta({fit.alpha:.2f}, {fit.beta:.2f}), "
            f"mean {rate(fit.mean)}, worth {fit.strength:.1f} answers."
        )
    level = f"{100 * result.confidence:g} %"
    report.add(
        Table(
            ["annotator", "gold", "correct", "raw", "Clopper-Pearson", "Jeffreys", "shrunk",
             "shrunk interval", "own weight"],
            [
                [row.annotator, row.n, row.correct, rate(row.accuracy),
                 interval(row.clopper_pearson), interval(row.jeffreys), rate(row.shrunk),
                 interval(row.shrunk_interval), rate(row.weight, 2)]
                for row in result.annotators
            ],
            title=f"Accuracy on gold items ({level} intervals)",
        )
    )
    return report


def _cmd_score(args: argparse.Namespace) -> tuple[Report, int]:
    dataset = _dataset(args)
    result = score(
        dataset,
        threshold=args.threshold,
        confidence=args.confidence,
        fdr=args.fdr,
        first_only=args.first_only,
        min_responses=args.min_responses,
    )
    code = 1 if result.flagged or result.suspect_items else 0
    return _score_report(result, dataset, args.items), code


# monitor ----------------------------------------------------------------------------------


def _oc_table(test: Sprt, rates: Sequence[float], max_items: int | None) -> tuple[Table, list]:
    curve = test.curve(rates, max_items)
    headers = ["true accuracy", "P(pass)", "P(fail)"]
    if max_items is not None:
        headers.append("P(undecided)")
    headers += ["mean gold items", "median", "90th percentile"]
    rows = []
    for point in curve:
        row = [rate(point.accuracy), rate(point.p_pass, 4), rate(point.p_fail, 4)]
        if max_items is not None:
            row.append(rate(point.p_undecided, 4))
        row += [f"{point.mean_items:.1f}", point.quantile(0.5) or "-", point.quantile(0.9) or "-"]
        rows.append(row)
    return Table(headers, rows, title="Exact operating characteristic"), curve


def _describe_test(test: Sprt, max_items: int | None) -> str:
    text = (
        f"Sequential test of accuracy {test.p0:g} (acceptable) against {test.p1:g} "
        f"(unacceptable), nominal alpha {test.alpha:g} and beta {test.beta:g}.\n"
        f"A correct answer adds {test.step_correct:.4f} to the log likelihood ratio and a wrong "
        f"one {test.step_wrong:+.4f}; fail at {test.fail_at:.4f} or more, pass at "
        f"{test.pass_at:.4f} or less.\n"
        f"From the start, {test.shortest_pass} correct in a row pass and {test.shortest_fail} "
        "wrong in a row fail."
    )
    if max_items is not None:
        text += f"\nTruncated: no decision after {max_items} gold items leaves the test undecided."
    return text


def _cmd_monitor(args: argparse.Namespace) -> tuple[Report, int]:
    test = Sprt(args.p0, args.p1, args.alpha, args.beta)
    dataset = _dataset(args)
    dataset.require_gold()
    runs = {
        name: test.run(outcomes, args.max_items)
        for name, outcomes in dataset.outcomes(args.first_only).items()
    }
    rates = args.rates or test.default_rates()
    table, curve = _oc_table(test, rates, args.max_items)
    report = Report(
        data={
            "command": "monitor",
            "test": test,
            "max_items": args.max_items,
            "skipped_rows": dataset.skipped,
            "annotators": [{"annotator": name, **vars(run)} for name, run in runs.items()],
            "operating_characteristic": [
                {
                    "accuracy": point.accuracy,
                    "p_pass": point.p_pass,
                    "p_fail": point.p_fail,
                    "p_undecided": point.p_undecided,
                    "mean_items": point.mean_items,
                    "median_items": point.quantile(0.5),
                    "p90_items": point.quantile(0.9),
                }
                for point in curve
            ],
        }
    )
    report.add(_describe_test(test, args.max_items))
    if note := _skipped(dataset):
        report.add(note)
    report.add(table)
    tally = {key: sum(run.decision == key for run in runs.values())
             for key in ("fail", "undecided", "pass")}
    report.add(
        f"{len(runs)} annotators: {tally['fail']} fail, {tally['undecided']} undecided, "
        f"{tally['pass']} pass."
    )
    rank = {"fail": 0, "undecided": 1, "pass": 2}
    report.add(
        Table(
            ["annotator", "decision", "after gold items", "wrong by then", "gold seen",
             "log ratio", "correct in a row to pass", "wrong in a row to fail"],
            [
                [name, run.decision, run.items, run.wrong, run.seen, f"{run.llr:.3f}",
                 run.to_pass if run.to_pass is not None else "-",
                 run.to_fail if run.to_fail is not None else "-"]
                for name, run in sorted(runs.items(), key=lambda kv: (rank[kv[1].decision], kv[0]))
            ],
            title="Decision per annotator",
        )
    )
    return report, 1 if tally["fail"] else 0


# plan -------------------------------------------------------------------------------------


def _cmd_plan(args: argparse.Namespace) -> tuple[Report, int]:
    plan = find_plan(args.p0, args.p1, args.alpha, args.power, args.max_n)
    powers = sorted({0.8, 0.9, 0.95, 0.99, args.power})
    others = []
    for power in powers:
        try:
            others.append(find_plan(args.p0, args.p1, args.alpha, power, args.max_n))
        except ValueError:
            continue
    test = Sprt(args.p0, args.p1, args.alpha, 1.0 - args.power)
    sequential = test.curve([args.p0, args.p1])
    report = Report(
        data={
            "command": "plan",
            "plan": plan,
            "workload": args.workload,
            "share": plan.share(args.workload) if args.workload else None,
            "by_power": others,
            "sequential": [
                {"accuracy": point.accuracy, "p_pass": point.p_pass, "p_fail": point.p_fail,
                 "mean_items": point.mean_items, "p90_items": point.quantile(0.9)}
                for point in sequential
            ],
        }
    )
    report.add(
        f"Fixed test: show each annotator {plan.n} gold items and flag those with at most "
        f"{plan.flag_at_most} correct.\n"
        f"Chance of flagging an annotator at accuracy {plan.p0:g}: {rate(plan.size, 4)} "
        f"(limit {plan.alpha:g}). Chance of flagging one at {plan.p1:g}: {rate(plan.power, 4)} "
        f"(target {plan.target_power:g})."
    )
    if plan.stable_n > plan.n:
        report.add(
            f"Power dips below the target again for some larger n; it holds for every n from "
            f"{plan.stable_n} to {plan.checked_to}, the range checked."
        )
    else:
        report.add(
            f"Power holds for every n from {plan.n} to {plan.checked_to}, the range checked."
        )
    code = 0
    if args.workload:
        share = plan.share(args.workload)
        text = (
            f"Share of a workload of {args.workload} items: {plan.n} gold items, "
            f"{100 * share:.1f} %."
        )
        if share > 1.0:
            text += " The workload is too small for this test."
            code = 1
        report.add(text)
    headers = ["power", "gold items", "flag at most", "size", "real power", "stable from"]
    if args.workload:
        headers.append("share of workload")
    rows = []
    for other in others:
        row = [f"{other.target_power:g}", other.n, other.flag_at_most, rate(other.size, 4),
               rate(other.power, 4), other.stable_n]
        if args.workload:
            row.append(f"{100 * other.share(args.workload):.1f} %")
        rows.append(row)
    report.add(Table(headers, rows, title="Gold items needed, by target power"))
    at_p0, at_p1 = sequential
    report.add(
        f"Sequential alternative (see `goldprobe monitor`, alpha {test.alpha:g}, beta "
        f"{test.beta:g}): on average {at_p0.mean_items:.1f} gold items at accuracy {plan.p0:g} "
        f"and {at_p1.mean_items:.1f} at {plan.p1:g}; 90 % of tests stop within "
        f"{at_p0.quantile(0.9)} and {at_p1.quantile(0.9)} items. Its real error rates are "
        f"{rate(at_p0.p_fail, 4)} and {rate(at_p1.p_pass, 4)}."
    )
    return report, code


# exposure ---------------------------------------------------------------------------------


def _trend_text(lead: str, trend: Trend, units: str) -> str:
    if trend.z is None:
        return f"{lead}: no {units} with both a correct and a wrong answer, so no test."
    return (
        f"{lead}: z = {trend.z:.2f}, one-sided p = {pvalue(trend.p_value)} "
        f"({trend.strata} {units} with both a correct and a wrong answer)."
    )


def _exposure_report(result: ExposureResult, dataset: Dataset, top_items: int) -> Report:
    report = Report(
        data={
            "command": "exposure",
            "skipped_rows": dataset.skipped,
            **vars(result),
            "findings": result.findings,
        }
    )
    if result.findings:
        report.add("Findings: " + ", ".join(result.findings) + ".")
    else:
        report.add(f"No sign of exposure at level {result.alpha:g}.")
    if note := _skipped(dataset):
        report.add(note)
    report.add(
        Table(
            ["showing", "answers", "correct", "accuracy", "Jeffreys interval"],
            [[row.showing, row.answers, row.correct, rate(row.accuracy), interval(row.interval)]
             for row in result.showings],
            title="Accuracy by the number of times the annotator has been shown the gold item",
        )
    )
    report.add(
        _trend_text(
            "Repeat trend within annotator and item", result.repeat_trend, "annotator-item pairs"
        )
    )
    ranked = sorted(result.item_trends, key=lambda row: (row.p_value, row.item))
    flagged = [row for row in ranked if row.flagged]
    shown = flagged + [row for row in ranked if not row.flagged][: max(0, top_items - len(flagged))]
    if shown:
        report.add(
            Table(
                ["item", "first answers", "correct", "earlier half", "later half", "p", "q (BH)",
                 "flagged"],
                [
                    [row.item, row.answers, row.correct, rate(row.early_accuracy),
                     rate(row.late_accuracy), pvalue(row.p_value), pvalue(row.q_value),
                     "yes" if row.flagged else "no"]
                    for row in shown
                ],
                title="First-time accuracy on a gold item as it is used more "
                f"({len(shown)} of {len(result.item_trends)} items tested)",
            )
        )
    else:
        report.add("No gold item has enough first-time answers for a trend test.")
    report.add(_trend_text("Circulation trend over all gold items", result.circulation_trend,
                           "items"))
    if result.gaps:
        report.add(
            Table(
                ["annotator", "gold accuracy", "agreement on ordinary items", "gap",
                 "excess over median", "z", "p", "q (BH)", "flagged"],
                [
                    [row.annotator, f"{rate(row.gold_accuracy)} ({row.gold_correct}/{row.gold_n})",
                     f"{rate(row.agreement)} ({row.ordinary_agree}/{row.ordinary_n})",
                     f"{row.gap:+.3f}", f"{row.excess:+.3f}", f"{row.z:.2f}",
                     pvalue(row.p_value), pvalue(row.q_value), "yes" if row.flagged else "no"]
                    for row in sorted(result.gaps, key=lambda row: row.p_value)
                ],
                title="Gold accuracy against agreement with the other annotators "
                f"(median gap {result.median_gap:+.3f})",
            )
        )
    else:
        report.add(
            "Gold gap: fewer than three annotators have both gold answers and ordinary items "
            "shared with others, so no comparison."
        )
    return report


def _cmd_exposure(args: argparse.Namespace) -> tuple[Report, int]:
    dataset = _dataset(args)
    result = exposure(
        dataset,
        alpha=args.alpha,
        min_answers=args.min_answers,
        min_others=args.min_others,
        confidence=args.confidence,
    )
    return _exposure_report(result, dataset, args.items), 1 if result.findings else 0


# simulate ---------------------------------------------------------------------------------


def _cmd_simulate(args: argparse.Namespace) -> tuple[str, int]:
    sim = simulate(
        seed=args.seed,
        annotators=args.annotators,
        gold_items=args.gold_items,
        ordinary_items=args.ordinary_items,
        items_per_annotator=args.items_per_annotator,
        gold_rate=args.gold_rate,
        weak=args.weak,
        spotters=args.spotters,
        wrong_gold=args.wrong_gold,
        hard_gold=args.hard_gold,
        leaked=args.leaked,
        memory=args.memory,
    )
    as_csv = args.csv or (args.out is not None and args.out.lower().endswith(".csv"))
    if as_csv:
        buffer = io.StringIO()
        writer = csv.DictWriter(
            buffer, fieldnames=["annotator", "item", "label", "gold"], lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(sim.rows)
        text = buffer.getvalue()
    else:
        text = "".join(json.dumps(row) + "\n" for row in sim.rows)
    if args.out is None:
        return text.rstrip("\n"), 0
    try:
        Path(args.out).write_text(text, encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"{args.out}: cannot write the file: {exc.strerror or exc}") from exc
    planted = (
        f"weak annotators {', '.join(sim.weak) or 'none'}; "
        f"gold spotters {', '.join(sim.spotters) or 'none'}; "
        f"wrong gold answer {', '.join(sim.wrong_gold) or 'none'}; "
        f"hard gold item {', '.join(sim.hard_gold) or 'none'}; "
        f"leaked gold item {', '.join(sim.leaked) or 'none'}"
    )
    return f"Wrote {len(sim.rows)} rows to {args.out} (seed {args.seed}). Planted: {planted}.", 0


# parser -----------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="goldprobe",
        description="Measure annotator quality from hidden gold (known-answer) items.",
        epilog="Exit codes: 0 nothing to report, 1 a finding, 2 a usage or input error.",
    )
    parser.add_argument("--version", action="version", version=f"goldprobe {__version__}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")

    p = commands.add_parser(
        "score", help="accuracy per annotator with intervals, shrinkage and flags; hard gold items"
    )
    _add_input(p)
    p.add_argument("--threshold", type=_open_rate, default=0.8,
                   help="flag annotators shown to be below this accuracy (default 0.8)")
    p.add_argument("--confidence", type=_open_rate, default=0.95,
                   help="level of the two-sided intervals (default 0.95)")
    p.add_argument("--fdr", type=_open_rate, default=0.05,
                   help="false discovery rate across annotators (default 0.05)")
    p.add_argument("--first-only", action="store_true",
                   help="count only an annotator's first answer to each gold item")
    p.add_argument("--min-responses", type=_positive, default=3,
                   help="answers a gold item needs before its answer is questioned (default 3)")
    p.add_argument("--items", type=_positive, default=8,
                   help="how many of the hardest gold items to list (default 8)")
    _add_format(p)
    p.set_defaults(run=_cmd_score)

    p = commands.add_parser("monitor", help="sequential probability ratio test per annotator")
    _add_input(p)
    p.add_argument("--p0", type=_open_rate, required=True, help="acceptable accuracy")
    p.add_argument("--p1", type=_open_rate, required=True, help="unacceptable accuracy")
    p.add_argument("--alpha", type=_open_rate, default=0.05,
                   help="nominal chance of failing an annotator at p0 (default 0.05)")
    p.add_argument("--beta", type=_open_rate, default=0.05,
                   help="nominal chance of passing an annotator at p1 (default 0.05)")
    p.add_argument("--max-items", type=_positive,
                   help="truncate the test after this many gold items")
    p.add_argument("--rates", type=_rate_list,
                   help="true accuracies for the operating characteristic, comma-separated")
    p.add_argument("--first-only", action="store_true",
                   help="use only an annotator's first answer to each gold item")
    _add_format(p)
    p.set_defaults(run=_cmd_monitor)

    p = commands.add_parser("plan", help="gold items needed per annotator for a fixed-size test")
    p.add_argument("--p0", type=_open_rate, required=True, help="acceptable accuracy")
    p.add_argument("--p1", type=_open_rate, required=True, help="unacceptable accuracy")
    p.add_argument("--alpha", type=_open_rate, default=0.05,
                   help="largest chance of flagging an annotator at p0 (default 0.05)")
    p.add_argument("--power", type=_open_rate, default=0.9,
                   help="smallest chance of flagging an annotator at p1 (default 0.9)")
    p.add_argument("--workload", type=_positive,
                   help="items one annotator labels in the period, gold included")
    p.add_argument("--max-n", type=_positive, default=20_000,
                   help="give up beyond this many gold items (default 20000)")
    _add_format(p)
    p.set_defaults(run=_cmd_plan)

    p = commands.add_parser("exposure", help="signs that gold items have leaked or been memorised")
    _add_input(p)
    p.add_argument("--alpha", type=_open_rate, default=0.05,
                   help="level of the tests and of the false discovery rate (default 0.05)")
    p.add_argument("--confidence", type=_open_rate, default=0.95,
                   help="level of the intervals in the showing table (default 0.95)")
    p.add_argument("--min-answers", type=_positive, default=6,
                   help="first-time answers a gold item needs for its own trend test (default 6)")
    p.add_argument("--min-others", type=_positive, default=2,
                   help="other annotators an ordinary item needs for a majority (default 2)")
    p.add_argument("--items", type=_positive, default=5,
                   help="how many gold items to list in the trend table (default 5)")
    _add_format(p)
    p.set_defaults(run=_cmd_exposure)

    p = commands.add_parser("simulate", help="write seeded example judgements with planted faults")
    p.add_argument("--seed", type=int, default=0, help="seed of the random generator (default 0)")
    p.add_argument("--annotators", type=_positive, default=30, help="default 30")
    p.add_argument("--gold-items", type=_positive, default=30,
                   help="size of the gold pool (default 30)")
    p.add_argument("--ordinary-items", type=_positive, default=900,
                   help="size of the pool of ordinary items (default 900)")
    p.add_argument("--items-per-annotator", type=_positive, default=240,
                   help="items each annotator labels (default 240)")
    p.add_argument("--gold-rate", type=_closed_rate, default=0.2,
                   help="chance that an item shown is a gold item (default 0.2)")
    p.add_argument("--weak", type=int, default=2, help="annotators with low accuracy")
    p.add_argument("--spotters", type=int, default=1,
                   help="annotators who are careful only on gold items")
    p.add_argument("--wrong-gold", type=int, default=1, help="gold items with a wrong answer")
    p.add_argument("--hard-gold", type=int, default=1, help="gold items that are hard")
    p.add_argument("--leaked", type=int, default=1, help="gold items whose answer circulates")
    p.add_argument("--memory", type=_closed_rate, default=0.5,
                   help="chance that a repeated gold item is remembered")
    p.add_argument("--out", metavar="FILE", help="write here instead of standard output")
    p.add_argument("--csv", action="store_true", help="write CSV instead of JSON lines")
    p.set_defaults(run=_cmd_simulate)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        output, code = args.run(args)
    except ValueError as exc:
        print(f"goldprobe: error: {exc}", file=sys.stderr)
        return 2
    text = output.render(args.format) if isinstance(output, Report) else output
    try:
        print(text)
    except BrokenPipeError:  # pragma: no cover
        sys.stderr.close()
    return code


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
