import io
import json

import pytest

from goldprobe.data import Columns, InputError, from_rows, load, load_gold, read_rows

ROWS = [
    {"annotator": "ann", "item": "g1", "label": "A", "gold": "A"},
    {"annotator": "bob", "item": "g1", "label": "B", "gold": "A"},
    {"annotator": "ann", "item": "x1", "label": "C", "gold": ""},
    {"annotator": "bob", "item": "x1", "label": "C"},
    {"annotator": "ann", "item": "g1", "label": "B", "gold": "A"},
]


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def test_load_jsonl(tmp_path):
    data = load(write_jsonl(tmp_path / "j.jsonl", ROWS))
    assert len(data.judgements) == 5
    assert data.gold == {"g1": "A"}
    assert data.outcomes() == {"ann": [True, False], "bob": [False]}
    assert data.outcomes(first_only=True) == {"ann": [True], "bob": [False]}
    assert [j.item for j in data.ordinary_judgements()] == ["x1", "x1"]
    assert data.judgements[1].line == 2
    assert data.source.endswith("j.jsonl")


def test_load_csv_and_tsv_agree_with_jsonl(tmp_path):
    csv_path = tmp_path / "j.csv"
    csv_path.write_text(
        "annotator,item,label,gold\nann,g1,A,A\nbob,g1,B,A\nann,x1,C,\nbob,x1,C,\nann,g1,B,A\n",
        encoding="utf-8",
    )
    tsv_path = tmp_path / "j.tsv"
    tsv_path.write_text(csv_path.read_text().replace(",", "\t"), encoding="utf-8")
    reference = load(write_jsonl(tmp_path / "j.jsonl", ROWS))
    for path in (csv_path, tsv_path):
        data = load(path)
        assert data.gold == reference.gold
        assert data.outcomes() == reference.outcomes()
        assert data.judgements[0].line == 2


def test_format_is_sniffed_for_other_names_and_standard_input(tmp_path, monkeypatch):
    text = "".join(json.dumps(row) + "\n" for row in ROWS)
    other = tmp_path / "judgements.txt"
    other.write_text(text, encoding="utf-8")
    assert len(load(other).judgements) == 5
    monkeypatch.setattr("sys.stdin", io.StringIO(text))
    data = load("-")
    assert data.source == "<stdin>" and len(data.judgements) == 5
    monkeypatch.setattr("sys.stdin", io.StringIO("annotator,item,label,gold\nann,g1,A,A\n"))
    assert load("-").gold == {"g1": "A"}


def test_separate_gold_file_and_column_names(tmp_path):
    judgements = tmp_path / "j.csv"
    judgements.write_text("who,what,answer\nann,g1,A\nbob,g1,B\nann,x1,C\n", encoding="utf-8")
    gold = tmp_path / "gold.jsonl"
    gold.write_text('{"what": "g1", "truth": "A"}\n{"what": "g9", "truth": "D"}\n')
    columns = Columns(annotator="who", item="what", label="answer", gold="truth")
    data = load(judgements, gold, columns)
    assert data.gold == {"g1": "A", "g9": "D"}
    assert data.outcomes() == {"ann": [True], "bob": [False]}
    assert load_gold(gold, columns) == {"g1": "A", "g9": "D"}


def test_values_are_normalised():
    rows = [
        {"annotator": 7, "item": 1.0, "label": True, "gold": "true"},
        {"annotator": 7, "item": 2, "label": 3.0, "gold": 3},
        {"annotator": 7, "item": 3, "label": [1, 2], "gold": [1, 2]},
        {"annotator": 7, "item": 4, "label": " yes ", "gold": "yes"},
        {"annotator": 7, "item": 5, "label": 0.5, "gold": float("nan")},
    ]
    data = from_rows(rows)
    assert data.outcomes() == {"7": [True, True, True, True]}
    assert "5" not in data.gold


def test_ignore_case_and_skipped_labels():
    rows = [
        {"annotator": "ann", "item": "g1", "label": "Cat", "gold": "cat"},
        {"annotator": "bob", "item": "g1", "label": None, "gold": "cat"},
        {"annotator": "cy", "item": "g1", "label": "", "gold": "cat"},
    ]
    strict = from_rows(rows)
    assert strict.outcomes() == {"ann": [False]} and strict.skipped == 2
    assert from_rows(rows, ignore_case=True).outcomes() == {"ann": [True]}
    assert from_rows(rows[:1], gold={"g1": "CAT"}, ignore_case=True).outcomes() == {"ann": [True]}


def test_order_column_sorts_numerically_then_as_text():
    rows = [
        {"annotator": "ann", "item": "g1", "label": "B", "gold": "A", "t": "10"},
        {"annotator": "ann", "item": "g1", "label": "A", "gold": "A", "t": "9"},
    ]
    assert from_rows(rows, Columns(order="t")).outcomes() == {"ann": [True, False]}
    rows[0]["t"], rows[1]["t"] = "2026-01-02", "2026-01-01"
    assert from_rows(rows, Columns(order="t")).outcomes() == {"ann": [True, False]}
    rows[0]["t"], rows[1]["t"] = "b", "10"
    assert from_rows(rows, Columns(order="t")).outcomes() == {"ann": [True, False]}


@pytest.mark.parametrize(
    "text,message",
    [
        ('{"annotator": "a", "item": "i", "label": "x"}\n{oops\n', "line 2: not valid JSON"),
        ('{"annotator": "a", "item": "i", "label": "x"}\n\n[1, 2]\n', "line 3: expected a JSON"),
        ('{"annotator": "a", "item": "i"}\n', "line 1: no 'label' field (found: annotator, item)"),
        ('{"annotator": "", "item": "i", "label": "x"}\n',
         "line 1: the 'annotator' field is empty"),
        ('{"annotator": "a", "item": null, "label": "x"}\n', "line 1: the 'item' field is empty"),
        ('{"annotator": "a", "item": "i", "label": "x", "gold": "x"}\n'
         '{"annotator": "b", "item": "i", "label": "x", "gold": "y"}\n',
         "line 2: item 'i' has the gold answer 'y' here and 'x' elsewhere"),
        ("\n\n", "no judgements found"),
        ('{"annotator": "a", "item": "i", "label": ""}\n', "no judgements found"),
    ],
)
def test_jsonl_errors_name_the_file_and_line(tmp_path, text, message):
    path = tmp_path / "bad.jsonl"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(InputError) as caught:
        load(path)
    assert str(path) in str(caught.value)
    assert message in str(caught.value)


@pytest.mark.parametrize(
    "text,message",
    [
        ("annotator,item,label\na,i,x,extra\n", "line 2: more fields than the header"),
        ("annotator,item,label\na,i,x\nb,i\n", "line 3: fewer fields than the header"),
        ("annotator,thing,label\na,i,x\n",
         "line 2: no 'item' field (found: annotator, label, thing)"),
        ('annotator,item,label\na,i,"x\n', "malformed CSV"),
        ("", "no judgements found"),
        ("annotator,item,label\n", "no judgements found"),
    ],
)
def test_csv_errors_name_the_file_and_line(tmp_path, text, message):
    path = tmp_path / "bad.csv"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(InputError) as caught:
        load(path)
    assert str(path) in str(caught.value)
    assert message in str(caught.value)


def test_unreadable_files(tmp_path):
    with pytest.raises(InputError, match="cannot read the file"):
        load(tmp_path / "missing.jsonl")
    with pytest.raises(InputError, match="cannot read the file"):
        load(tmp_path)
    binary = tmp_path / "latin.csv"
    binary.write_bytes(b"annotator,item,label\n\xff\xfe,i,x\n")
    with pytest.raises(InputError, match="not valid UTF-8"):
        load(binary)


def test_byte_order_mark_is_ignored(tmp_path):
    path = tmp_path / "bom.csv"
    path.write_bytes(b"\xef\xbb\xbfannotator,item,label,gold\na,i,x,x\n")
    assert load(path).outcomes() == {"a": [True]}


def test_gold_file_errors(tmp_path):
    judgements = write_jsonl(tmp_path / "j.jsonl", ROWS)
    gold = tmp_path / "gold.csv"
    gold.write_text("item,gold\ng1,A\ng1,B\n", encoding="utf-8")
    with pytest.raises(InputError, match="line 3: item 'g1' already has another gold answer"):
        load(judgements, gold)
    gold.write_text("item,gold\ng1,\n", encoding="utf-8")
    with pytest.raises(InputError, match="line 2: an item and its gold answer are both needed"):
        load(judgements, gold)
    gold.write_text("item,gold\n", encoding="utf-8")
    with pytest.raises(InputError, match="no gold answers found"):
        load(judgements, gold)
    gold.write_text("item,gold\ng1,B\n", encoding="utf-8")
    with pytest.raises(InputError, match="line 1: item 'g1' has the gold answer 'A' here"):
        load(judgements, gold)
    gold.write_text("item,answer\ng1,B\n", encoding="utf-8")
    with pytest.raises(InputError, match="line 2: no 'gold' field"):
        load(judgements, gold)


def test_require_gold_and_missing_order_field():
    data = from_rows([{"annotator": "a", "item": "i", "label": "x"}])
    with pytest.raises(InputError, match="no answer to a gold item"):
        data.require_gold()
    with pytest.raises(InputError, match="no 't' field"):
        from_rows([{"annotator": "a", "item": "i", "label": "x"}], Columns(order="t"))


def test_read_rows_returns_line_numbers(tmp_path):
    path = tmp_path / "gap.ndjson"
    path.write_text('{"a": 1}\n\n{"a": 2}\n', encoding="utf-8")
    rows, name = read_rows(path)
    assert [line for line, _ in rows] == [1, 3] and name == str(path)
