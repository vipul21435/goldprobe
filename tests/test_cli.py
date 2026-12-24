import json
import subprocess
import sys
from pathlib import Path

import pytest

from goldprobe import __version__
from goldprobe.cli import main


@pytest.fixture(scope="module")
def simulated(tmp_path_factory):
    path = tmp_path_factory.mktemp("sim") / "judgements.csv"
    assert main(["simulate", "--seed", "3", "--out", str(path)]) == 0
    return path


@pytest.fixture(scope="module")
def clean(tmp_path_factory):
    path = tmp_path_factory.mktemp("clean") / "clean.jsonl"
    code = main(["simulate", "--seed", "4", "--weak", "0", "--spotters", "0", "--wrong-gold", "0",
                 "--hard-gold", "0", "--leaked", "0", "--memory", "0", "--out", str(path)])
    assert code == 0
    return path


def run(capsys, *argv):
    code = main([str(arg) for arg in argv])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_simulate_reports_what_it_planted(tmp_path, capsys):
    out = tmp_path / "s.csv"
    code, text, _ = run(capsys, "simulate", "--seed", 3, "--out", out)
    assert code == 0
    assert "Wrote 7200 rows" in text and "weak annotators a26, a27" in text
    lines = out.read_text().splitlines()
    assert lines[0] == "annotator,item,label,gold" and len(lines) == 7201


def test_simulate_to_standard_output(capsys):
    args = ["simulate", "--annotators", 3, "--gold-items", 5, "--ordinary-items", 12,
            "--items-per-annotator", 4, "--weak", 0, "--spotters", 0]
    code, text, _ = run(capsys, *args)
    rows = [json.loads(line) for line in text.splitlines()]
    assert code == 0 and len(rows) == 12 and set(rows[0]) == {"annotator", "item", "label", "gold"}
    code, text, _ = run(capsys, *args, "--csv")
    assert text.splitlines()[0] == "annotator,item,label,gold" and len(text.splitlines()) == 13


def test_score_text_flags_and_exit_code(simulated, capsys):
    code, text, err = run(capsys, "score", simulated, "--threshold", 0.85)
    assert code == 1 and err == ""
    assert "30 annotators, 30 gold items" in text
    assert "Accuracy on gold items (95 % intervals)" in text
    assert "Shrinkage prior fitted by maximum likelihood: Beta(" in text
    assert "Annotators whose upper bound is below 0.85" in text
    assert "2 of 30 annotators flagged" in text
    assert "check the gold answer" in text


def test_score_json_and_markdown(simulated, capsys):
    code, text, _ = run(capsys, "score", simulated, "--threshold", 0.85, "--format", "json")
    payload = json.loads(text)
    assert code == 1 and payload["command"] == "score"
    assert len(payload["annotators"]) == 30 and len(payload["items"]) == 30
    flagged = [row["annotator"] for row in payload["annotators"] if row["flagged"]]
    assert flagged == ["a26", "a27"]
    assert set(payload["fit"]) == {"alpha", "beta", "loglik", "annotators", "pooled"}
    assert len(payload["annotators"][0]["clopper_pearson"]) == 2
    code, text, _ = run(capsys, "score", simulated, "--format", "markdown", "--items", 3)
    assert "| annotator | gold | correct | raw |" in text
    assert "**Gold items, hardest first (3 of 30)**" in text


def test_score_on_clean_data_exits_zero(clean, capsys):
    code, text, _ = run(capsys, "score", clean, "--threshold", 0.7, "--first-only")
    assert code == 0
    assert "No annotator has an upper bound below 0.7." in text
    assert "first answers to gold items" in text


def test_score_notes_pooled_fit_single_annotator_and_skipped_rows(tmp_path, capsys):
    path = tmp_path / "small.csv"
    rows = ["annotator,item,label,gold"]
    rows += [f"ann,g{i},A,A" for i in range(9)] + ["ann,g9,B,A", "ann,g10,,A", "zed,o1,A,"]
    path.write_text("\n".join(rows) + "\n")
    code, text, _ = run(capsys, "score", path)
    assert code == 0
    assert "1 rows with an empty label were left out." in text
    assert text.rstrip().splitlines()[-1].startswith("ann ")
    assert "1 annotators answered no gold item and are not scored: zed." in text
    assert "Shrinkage needs at least two annotators" in text
    rows += [f"bob,g{i},A,A" for i in range(9)] + ["bob,g9,B,A"]
    path.write_text("\n".join(rows) + "\n")
    code, text, _ = run(capsys, "score", path)
    assert "every shrunk estimate is the pooled accuracy 0.900" in text


def test_monitor_decisions_and_operating_characteristic(simulated, capsys):
    code, text, _ = run(capsys, "monitor", simulated, "--p0", 0.9, "--p1", 0.75)
    assert code == 1
    assert "17 correct in a row pass and 4 wrong in a row fail" in text
    assert text.index("Exact operating characteristic") < text.index("Decision per annotator")
    table = text.split("Decision per annotator")[1].splitlines()[3:]
    decisions = [line.split()[1] for line in table]
    order = ["fail", "undecided", "pass"]
    assert len(decisions) == 30 and decisions[0] == "fail"
    assert decisions == sorted(decisions, key=order.index)
    assert "P(undecided)" not in text
    code, text, _ = run(capsys, "monitor", simulated, "--p0", 0.9, "--p1", 0.75, "--format",
                        "json", "--rates", "0.75,0.9", "--max-items", 20)
    payload = json.loads(text)
    assert payload["test"] == {"p0": 0.9, "p1": 0.75, "alpha": 0.05, "beta": 0.05}
    assert [row["accuracy"] for row in payload["operating_characteristic"]] == [0.75, 0.9]
    decisions = {row["annotator"]: row["decision"] for row in payload["annotators"]}
    assert decisions["a26"] == "fail" and "undecided" in decisions.values()
    assert all(row["items"] <= 20 for row in payload["annotators"])
    assert payload["operating_characteristic"][0]["p_undecided"] > 0


def test_monitor_truncated_text_and_pass_only(clean, capsys):
    code, text, _ = run(capsys, "monitor", clean, "--p0", 0.8, "--p1", 0.4, "--max-items", 30,
                        "--first-only", "--format", "markdown")
    assert code == 0
    assert "Truncated: no decision after 30 gold items" in text
    assert "P(undecided)" in text and "30 annotators: 0 fail, 0 undecided, 30 pass." in text


def test_plan_text_json_and_workload(capsys):
    code, text, _ = run(capsys, "plan", "--p0", 0.9, "--p1", 0.75, "--workload", 300)
    assert code == 0
    assert "show each annotator 55 gold items and flag those with at most 45 correct" in text
    assert "Share of a workload of 300 items: 55 gold items, 18.3 %." in text
    assert "Sequential alternative" in text and "share of workload" in text
    code, text, _ = run(capsys, "plan", "--p0", 0.9, "--p1", 0.75, "--format", "json")
    payload = json.loads(text)
    assert code == 0 and payload["plan"]["n"] == 55 and payload["share"] is None
    assert [row["target_power"] for row in payload["by_power"]] == [0.8, 0.9, 0.95, 0.99]
    assert len(payload["sequential"]) == 2
    code, text, _ = run(capsys, "plan", "--p0", 0.9, "--p1", 0.75, "--workload", 40)
    assert code == 1 and "The workload is too small for this test." in text


def test_plan_reports_stable_power_and_impossible_requests(capsys):
    code, text, _ = run(capsys, "plan", "--p0", 0.9, "--p1", 0.5, "--power", 0.8)
    assert code == 0 and ("Power holds for every n from" in text or "Power dips" in text)
    code, _, err = run(capsys, "plan", "--p0", 0.9, "--p1", 0.89, "--max-n", 100)
    assert code == 2 and err.startswith("goldprobe: error: no test on up to 100 gold items")
    code, _, err = run(capsys, "plan", "--p0", 0.7, "--p1", 0.9)
    assert code == 2 and "need 0 < p1 < p0 < 1" in err


def test_exposure_findings(simulated, capsys):
    code, text, _ = run(capsys, "exposure", simulated)
    assert code == 1
    assert "Accuracy by the number of times the annotator has been shown the gold item" in text
    assert "Repeat trend within annotator and item: z = " in text
    assert text.startswith("Findings: repeat trend, item g011, annotator a24.")
    code, text, _ = run(capsys, "exposure", simulated, "--format", "json")
    payload = json.loads(text)
    assert code == 1 and "annotator a24" in payload["findings"]
    assert payload["repeat_trend"]["strata"] > 0 and len(payload["gaps"]) == 30
    code, text, _ = run(capsys, "exposure", simulated, "--format", "markdown", "--items", 2)
    assert "| showing | answers | correct | accuracy | Jeffreys interval |" in text


def test_exposure_without_enough_data(tmp_path, capsys):
    path = tmp_path / "few.jsonl"
    path.write_text('{"annotator": "a", "item": "g", "label": "x", "gold": "x"}\n'
                    '{"annotator": "b", "item": "g", "label": "x", "gold": "x"}\n')
    code, text, _ = run(capsys, "exposure", path)
    assert code == 0
    assert "No gold item has enough first-time answers for a trend test." in text
    assert "no annotator-item pairs with both a correct and a wrong answer" in text
    assert "fewer than three annotators" in text
    assert text.startswith("No sign of exposure at level 0.05.")


def test_input_options(tmp_path, capsys):
    judgements = tmp_path / "j.tsv"
    judgements.write_text("who\twhat\tanswer\twhen\n"
                          "ann\tg1\tcat\t2\nann\tg1\tDOG\t1\nbob\tg1\tCat\t3\n")
    gold = tmp_path / "gold.csv"
    gold.write_text("what,truth\ng1,CAT\n")
    args = ["score", judgements, "--gold", gold, "--annotator-col", "who", "--item-col", "what",
            "--label-col", "answer", "--gold-col", "truth", "--order-col", "when",
            "--ignore-case", "--first-only", "--format", "json"]
    code, text, _ = run(capsys, *args)
    payload = json.loads(text)
    assert code == 0
    assert [(row["annotator"], row["correct"], row["n"]) for row in payload["annotators"]] == [
        ("ann", 0, 1), ("bob", 1, 1)]


@pytest.mark.parametrize("command", [["score"], ["exposure"],
                                     ["monitor", "--p0", "0.9", "--p1", "0.7"]])
def test_malformed_input_gives_a_message_with_file_and_line(tmp_path, capsys, command):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"annotator": "a", "item": "g", "label": "x", "gold": "x"}\nnot json\n')
    code, out, err = run(capsys, *command, path)
    assert code == 2 and out == ""
    assert err.strip() == f"goldprobe: error: {path}: line 2: not valid JSON (Expecting value)"
    assert "Traceback" not in err
    code, _, err = run(capsys, *command, tmp_path / "absent.csv")
    assert code == 2 and "cannot read the file" in err
    nogold = tmp_path / "nogold.csv"
    nogold.write_text("annotator,item,label\na,i,x\n")
    code, _, err = run(capsys, *command, nogold)
    assert code == 2 and "no answer to a gold item was found" in err


@pytest.mark.parametrize(
    "argv",
    [[], ["nonsense"], ["score"], ["plan", "--p0", "0.9"], ["plan", "--p0", "2", "--p1", "0.5"],
     ["plan", "--p0", "x", "--p1", "0.5"],
     ["plan", "--p0", "0.9", "--p1", "0.5", "--workload", "0"],
     ["plan", "--p0", "0.9", "--p1", "0.5", "--workload", "many"],
     ["monitor", "f.csv", "--p0", "0.9", "--p1", "0.5", "--rates", "0.5,1.5"],
     ["monitor", "f.csv", "--p0", "0.9", "--p1", "0.5", "--rates", "abc"],
     ["score", "f.csv", "--format", "xml"]],
)
def test_usage_errors_exit_with_two(argv, capsys):
    with pytest.raises(SystemExit) as caught:
        main(argv)
    assert caught.value.code == 2
    assert "Traceback" not in capsys.readouterr().err


def test_monitor_rejects_inconsistent_rates_and_simulate_bad_settings(tmp_path, capsys):
    code, _, err = run(capsys, "monitor", "f.csv", "--p0", 0.7, "--p1", 0.9)
    assert code == 2 and "need 0 < p1 < p0 < 1" in err
    code, _, err = run(capsys, "simulate", "--weak", 99)
    assert code == 2 and err.startswith("goldprobe: error: more planted annotators")
    code, _, err = run(capsys, "simulate", "--out", tmp_path / "no" / "dir" / "x.csv")
    assert code == 2 and "cannot write the file" in err


def test_version_and_module_entry_point():
    result = subprocess.run([sys.executable, "-m", "goldprobe", "--version"],
                            capture_output=True, text=True, check=False)
    assert result.returncode == 0 and result.stdout.strip() == f"goldprobe {__version__}"
    result = subprocess.run([sys.executable, "-m", "goldprobe", "plan", "--p0", "0.9", "--p1",
                             "0.6", "--power", "0.8"], capture_output=True, text=True, check=False)
    assert result.returncode == 0 and "Fixed test: show each annotator" in result.stdout


def test_bundled_examples_match_the_simulator_and_load(tmp_path, capsys):
    examples = Path(__file__).resolve().parent.parent / "examples"
    fresh = tmp_path / "judgements.csv"
    assert main(["simulate", "--seed", "3", "--out", str(fresh)]) == 0
    capsys.readouterr()
    assert fresh.read_text() == (examples / "judgements.csv").read_text()
    code, text, _ = run(capsys, "score", examples / "tiny.jsonl", "--format", "json")
    payload = json.loads(text)
    assert code == 0
    assert [(row["annotator"], row["correct"], row["n"]) for row in payload["annotators"]] == [
        ("ann", 2, 2), ("bob", 2, 3), ("cy", 2, 2)]


def test_skipped_rows_are_mentioned_by_monitor_and_exposure(tmp_path, capsys):
    path = tmp_path / "gaps.csv"
    rows = ["annotator,item,label,gold", "ann,g1,A,A", "ann,g2,,A", "bob,g1,B,A"]
    path.write_text("\n".join(rows) + "\n")
    for command in (["monitor", path, "--p0", 0.9, "--p1", 0.6], ["exposure", path]):
        code, text, _ = run(capsys, *command)
        assert code == 0 and "1 rows with an empty label were left out." in text


def test_plan_table_leaves_out_powers_beyond_the_limit(capsys):
    code, text, _ = run(capsys, "plan", "--p0", 0.9, "--p1", 0.75, "--power", 0.8, "--max-n", 60,
                        "--format", "json")
    payload = json.loads(text)
    assert code == 0 and payload["plan"]["n"] == 40
    assert [row["target_power"] for row in payload["by_power"]] == [0.8, 0.9]
    code, text, _ = run(capsys, "plan", "--p0", 0.9, "--p1", 0.2)
    assert code == 0 and "Power holds for every n from" in text
