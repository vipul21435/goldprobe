"""Plain-text, Markdown and JSON rendering of results."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any


def rate(value: float | None, digits: int = 3) -> str:
    """A proportion to a fixed number of decimals, or ``-`` when missing."""
    return "-" if value is None else f"{value:.{digits}f}"


def pvalue(value: float | None) -> str:
    """A p-value: four decimals, or two significant figures when below 0.0001."""
    if value is None:
        return "-"
    return f"{value:.1e}" if 0.0 < value < 1e-4 else f"{value:.4f}"


def interval(pair: tuple[float, float] | None, digits: int = 3) -> str:
    return "-" if pair is None else f"{pair[0]:.{digits}f} to {pair[1]:.{digits}f}"


def _numeric(cell: str) -> bool:
    if cell == "-":
        return True
    try:
        float(cell)
    except ValueError:
        return False
    return True


@dataclass
class Table:
    headers: Sequence[str]
    rows: Sequence[Sequence[Any]]
    title: str = ""

    def _cells(self) -> list[list[str]]:
        return [[str(cell) for cell in row] for row in self.rows]

    def text(self) -> str:
        """Columns padded with spaces; a column of numbers is right-aligned."""
        body = self._cells()
        widths = [len(header) for header in self.headers]
        for row in body:
            for index, cell in enumerate(row):
                widths[index] = max(widths[index], len(cell))
        right = [all(_numeric(row[i]) for row in body) for i in range(len(self.headers))]

        def line(cells: Sequence[str]) -> str:
            parts = [
                cell.rjust(width) if flag else cell.ljust(width)
                for cell, width, flag in zip(cells, widths, right, strict=True)
            ]
            return "  ".join(parts).rstrip()

        lines = [self.title] if self.title else []
        lines.append(line(list(self.headers)))
        lines.append("  ".join("-" * width for width in widths))
        lines.extend(line(row) for row in body)
        return "\n".join(lines)

    def markdown(self) -> str:
        lines = [f"**{self.title}**", ""] if self.title else []
        lines.append("| " + " | ".join(self.headers) + " |")
        lines.append("|" + "|".join(" --- " for _ in self.headers) + "|")
        for row in self._cells():
            lines.append("| " + " | ".join(cell.replace("|", "\\|") for cell in row) + " |")
        return "\n".join(lines)


def plain(value: Any) -> Any:
    """Dataclasses, tuples and non-finite floats turned into JSON-friendly values."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: plain(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, float) and (value != value or value in (float("inf"), float("-inf"))):
        return None
    return value


@dataclass
class Report:
    """Paragraphs and tables for people, and a dictionary for programs."""

    blocks: list[str | Table] = field(default_factory=list)
    data: dict[str, Any] = field(default_factory=dict)

    def add(self, block: str | Table) -> None:
        self.blocks.append(block)

    def render(self, fmt: str = "text") -> str:
        if fmt == "json":
            return json.dumps(plain(self.data), indent=2)
        parts = []
        for block in self.blocks:
            if isinstance(block, Table):
                parts.append(block.markdown() if fmt == "markdown" else block.text())
            else:
                parts.append(block)
        return "\n\n".join(parts)
