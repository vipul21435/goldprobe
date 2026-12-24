import json
from dataclasses import dataclass

from goldprobe.report import Report, Table, interval, plain, pvalue, rate


def test_number_formats():
    assert rate(0.12345) == "0.123" and rate(None) == "-" and rate(0.5, 1) == "0.5"
    assert pvalue(0.01234) == "0.0123" and pvalue(3.2e-7) == "3.2e-07"
    assert pvalue(0.0) == "0.0000" and pvalue(None) == "-"
    assert interval((0.1, 0.25)) == "0.100 to 0.250" and interval(None) == "-"


def test_text_table_aligns_numbers_right_and_words_left():
    table = Table(["name", "n", "note"], [["ann", 5, "ok"], ["robert", 120, "-"]], title="T")
    assert table.text().splitlines() == [
        "T",
        "name      n  note",
        "------  ---  ----",
        "ann       5  ok",
        "robert  120  -",
    ]


def test_markdown_table_escapes_pipes():
    table = Table(["label", "n"], [["a|b", 1]], title="Counts")
    assert table.markdown().splitlines() == [
        "**Counts**",
        "",
        "| label | n |",
        "| --- | --- |",
        "| a\\|b | 1 |",
    ]
    assert Table(["x"], [[1]]).markdown().startswith("| x |")


@dataclass
class Point:
    name: str
    pair: tuple[float, float]


def test_report_renders_three_formats():
    report = Report(data={"point": Point("p", (0.5, float("nan"))), "list": [float("inf"), 1]})
    report.add("First line.")
    report.add(Table(["a"], [[1]]))
    assert report.render("text") == "First line.\n\na\n-\n1"
    assert report.render("markdown") == "First line.\n\n| a |\n| --- |\n| 1 |"
    assert json.loads(report.render("json")) == {
        "point": {"name": "p", "pair": [0.5, None]},
        "list": [None, 1],
    }
    assert plain({1: (2, 3)}) == {"1": [2, 3]}
