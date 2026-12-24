"""Read judgements, one row per answer, from JSON lines or CSV.

A row names the annotator, the item and the label given. A gold item is one
with a known answer, supplied either in a ``gold`` field on its rows or in a
separate file of (item, gold) pairs. Rows are taken to be in time order unless
an order column is named.
"""

from __future__ import annotations

import csv
import io
import json
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class InputError(ValueError):
    """A problem with an input file, worded for the person who supplied it."""


@dataclass(frozen=True)
class Columns:
    """Field names of the input rows."""

    annotator: str = "annotator"
    item: str = "item"
    label: str = "label"
    gold: str = "gold"
    order: str | None = None


@dataclass(frozen=True)
class Judgement:
    annotator: str
    item: str
    label: str
    line: int


@dataclass
class Dataset:
    """Judgements in time order and the known answers of the gold items."""

    judgements: list[Judgement]
    gold: dict[str, str]
    skipped: int = 0
    source: str = "<rows>"
    _first: set[int] = field(default_factory=set, init=False, repr=False)

    def __post_init__(self) -> None:
        seen: set[tuple[str, str]] = set()
        for index, judgement in enumerate(self.judgements):
            key = (judgement.annotator, judgement.item)
            if key not in seen:
                seen.add(key)
                self._first.add(index)

    def is_correct(self, judgement: Judgement) -> bool:
        return judgement.label == self.gold[judgement.item]

    def gold_judgements(self, first_only: bool = False) -> list[Judgement]:
        """Answers to gold items; with ``first_only``, each annotator's first answer per item."""
        return [
            judgement
            for index, judgement in enumerate(self.judgements)
            if judgement.item in self.gold and (not first_only or index in self._first)
        ]

    def ordinary_judgements(self) -> list[Judgement]:
        """Each annotator's first answer to every item that has no known answer."""
        return [
            judgement
            for index, judgement in enumerate(self.judgements)
            if judgement.item not in self.gold and index in self._first
        ]

    def outcomes(self, first_only: bool = False) -> dict[str, list[bool]]:
        """Per annotator (sorted by name), right or wrong on each gold answer in time order."""
        out: dict[str, list[bool]] = {}
        for judgement in self.gold_judgements(first_only):
            out.setdefault(judgement.annotator, []).append(self.is_correct(judgement))
        return dict(sorted(out.items()))

    def require_gold(self) -> None:
        if not any(judgement.item in self.gold for judgement in self.judgements):
            raise InputError(
                f"{self.source}: no answer to a gold item was found; "
                "fill the gold field on gold rows or pass a file of gold answers"
            )


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if value != value:
            return ""
        return str(int(value)) if value.is_integer() else repr(value)
    if isinstance(value, (list, dict)):
        return json.dumps(value, sort_keys=True)
    return str(value).strip()


def _read_text(path: str | Path) -> tuple[str, str]:
    if str(path) == "-":
        return sys.stdin.read(), "<stdin>"
    name = str(path)
    try:
        return Path(path).read_text(encoding="utf-8-sig"), name
    except UnicodeDecodeError as exc:
        raise InputError(f"{name}: not valid UTF-8 text (byte {exc.start})") from exc
    except OSError as exc:
        raise InputError(f"{name}: cannot read the file: {exc.strerror or exc}") from exc


def _json_rows(text: str, name: str) -> list[tuple[int, dict[str, Any]]]:
    rows = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise InputError(f"{name}: line {number}: not valid JSON ({exc.msg})") from exc
        if not isinstance(row, dict):
            raise InputError(f"{name}: line {number}: expected a JSON object, one per line")
        rows.append((number, row))
    return rows


def _csv_rows(text: str, name: str, delimiter: str) -> list[tuple[int, dict[str, Any]]]:
    reader = csv.DictReader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
    rows = []
    try:
        for row in reader:
            number = reader.line_num
            if None in row:
                raise InputError(f"{name}: line {number}: more fields than the header has")
            if any(value is None for value in row.values()):
                raise InputError(f"{name}: line {number}: fewer fields than the header has")
            rows.append((number, row))
    except csv.Error as exc:
        raise InputError(f"{name}: line {reader.line_num}: malformed CSV ({exc})") from exc
    return rows


def read_rows(path: str | Path) -> tuple[list[tuple[int, dict[str, Any]]], str]:
    """Rows of a file with their line numbers, and the name to use in messages.

    ``.jsonl``, ``.ndjson`` and ``.json`` are read as JSON lines, ``.csv`` as
    CSV and ``.tsv`` as tab-separated. Any other name, and ``-`` for standard
    input, is read as JSON lines when its first character is ``{``.
    """
    text, name = _read_text(path)
    suffix = Path(name).suffix.lower()
    if suffix in (".jsonl", ".ndjson", ".json"):
        return _json_rows(text, name), name
    if suffix == ".tsv":
        return _csv_rows(text, name, "\t"), name
    if suffix != ".csv" and text.lstrip().startswith("{"):
        return _json_rows(text, name), name
    return _csv_rows(text, name, ","), name


def _field(row: Mapping[str, Any], key: str, name: str, line: int) -> str:
    if key not in row:
        found = ", ".join(sorted(str(k) for k in row)) or "none"
        raise InputError(f"{name}: line {line}: no {key!r} field (found: {found})")
    return _text(row[key])


def _order_key(values: list[str]) -> list[Any]:
    try:
        return [float(value) for value in values]
    except ValueError:
        return list(values)


def build(
    rows: Iterable[tuple[int, Mapping[str, Any]]],
    source: str = "<rows>",
    columns: Columns | None = None,
    gold: Mapping[str, str] | None = None,
    ignore_case: bool = False,
) -> Dataset:
    """Turn (line number, row) pairs into a dataset, checking every row."""
    columns = columns or Columns()

    def norm(value: str) -> str:
        return value.casefold() if ignore_case else value

    answers = {item: norm(answer) for item, answer in (gold or {}).items()}
    judgements: list[Judgement] = []
    order: list[str] = []
    skipped = 0
    for line, row in rows:
        annotator = _field(row, columns.annotator, source, line)
        item = _field(row, columns.item, source, line)
        label = norm(_field(row, columns.label, source, line))
        if not annotator:
            raise InputError(f"{source}: line {line}: the {columns.annotator!r} field is empty")
        if not item:
            raise InputError(f"{source}: line {line}: the {columns.item!r} field is empty")
        answer = norm(_text(row.get(columns.gold)))
        if answer:
            known = answers.setdefault(item, answer)
            if known != answer:
                raise InputError(
                    f"{source}: line {line}: item {item!r} has the gold answer {answer!r} here "
                    f"and {known!r} elsewhere"
                )
        if not label:
            skipped += 1
            continue
        if columns.order is not None:
            order.append(_field(row, columns.order, source, line))
        judgements.append(Judgement(annotator, item, label, line))
    if not judgements:
        raise InputError(f"{source}: no judgements found")
    if columns.order is not None:
        keys = _order_key(order)
        ranked = sorted(range(len(judgements)), key=lambda i: keys[i])
        judgements = [judgements[i] for i in ranked]
    return Dataset(judgements=judgements, gold=answers, skipped=skipped, source=source)


def from_rows(
    rows: Iterable[Mapping[str, Any]],
    columns: Columns | None = None,
    gold: Mapping[str, str] | None = None,
    ignore_case: bool = False,
) -> Dataset:
    """Dataset from dictionaries already in memory (for example the simulator's rows)."""
    return build(enumerate(rows, start=1), "<rows>", columns, gold, ignore_case)


def load_gold(path: str | Path, columns: Columns | None = None) -> dict[str, str]:
    """Known answers from a file with an item field and a gold field."""
    columns = columns or Columns()
    rows, name = read_rows(path)
    answers: dict[str, str] = {}
    for line, row in rows:
        item = _field(row, columns.item, name, line)
        answer = _field(row, columns.gold, name, line)
        if not item or not answer:
            raise InputError(f"{name}: line {line}: an item and its gold answer are both needed")
        if answers.setdefault(item, answer) != answer:
            raise InputError(f"{name}: line {line}: item {item!r} already has another gold answer")
    if not answers:
        raise InputError(f"{name}: no gold answers found")
    return answers


def load(
    path: str | Path,
    gold_path: str | Path | None = None,
    columns: Columns | None = None,
    ignore_case: bool = False,
) -> Dataset:
    """Read a judgements file, and a separate gold file when one is given."""
    gold = load_gold(gold_path, columns) if gold_path is not None else None
    rows, name = read_rows(path)
    return build(rows, name, columns, gold, ignore_case)
