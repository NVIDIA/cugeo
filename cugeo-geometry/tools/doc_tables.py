# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reader of one hand-written Markdown table that a check holds to the tree (library of checks).

The tables are those markdown-it-py renders with the CommonMark preset and its table rule (`MD`),
the parser the docs site's MyST builds on: a table inside an HTML comment, an HTML block or a code
block is not a table, and a table without outer pipes is one. A heading is any ATX or setext
heading; its title is its inline text with whitespace collapsed, so `## Title ##` and
`  ## Title` are titled `Title`. A section runs from its heading to the next heading of any level.

`table(text, header, section)` returns the body rows of the table with `header` and raises
`TableError` unless:

- exactly one rendered table in `text` has those header cells;
- when `section` is given, exactly one heading is titled `section`, and the table is the one
  rendered table with that header inside it;
- the table has at least one body row, and the source line of each row has one non-empty cell per
  header cell (`\\|` is a literal pipe), so a cell markdown-it drops or pads is not missed.

Cells are returned as the rendered tokens' source text (`inline.content`), backticks included;
callers validate each cell's grammar and reject what it leaves unparsed. `plain(cell)` is the text a
reader sees in a cell: escapes resolved, code spans without backticks, emphasis and link markup
dropped, inline HTML kept as written.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re

from markdown_it import MarkdownIt

MD = MarkdownIt("commonmark").enable("table")
PIPE = re.compile(r"(?<!\\)\|")


class TableError(ValueError):
    """The text does not hold exactly one well-formed table with the header where it must."""


@dataclass
class Table:
    line: int
    header: tuple[str, ...]
    rows: list[tuple[int, tuple[str, ...]]] = field(default_factory=list)


def title(text: str) -> str:
    return " ".join(text.split())


def source_cells(line: str) -> tuple[str, ...]:
    inner = line.strip()
    if inner.startswith("|"):
        inner = inner[1:]
    if inner.endswith("|") and not inner.endswith("\\|"):
        inner = inner[:-1]
    return tuple(cell.strip() for cell in PIPE.split(inner))


def tables(tokens, begin: int = 0, end: int | None = None) -> list[Table]:
    """The rendered tables among `tokens[begin:end]`: header line (1-based), header and body rows."""
    found: list[Table] = []
    current: Table | None = None
    part, cells, row_line = "", [], 0
    for token in tokens[begin:end]:
        if token.type == "table_open":
            current = Table(token.map[0] + 1, ())
        elif current is None:
            continue
        elif token.type in ("thead_open", "tbody_open"):
            part = token.type
        elif token.type == "tr_open":
            cells, row_line = [], token.map[0] + 1
        elif token.type == "inline":
            cells.append(token.content.strip())
        elif token.type == "tr_close":
            if part == "thead_open":
                current.header = tuple(cells)
            else:
                current.rows.append((row_line, tuple(cells)))
        elif token.type == "table_close":
            found.append(current)
            current = None
    return found


def section_span(tokens, name: str) -> tuple[int, int]:
    """The token range of the one section titled `name`."""
    starts = [index for index, token in enumerate(tokens) if token.type == "heading_open"]
    titled = [index for index in starts if title(tokens[index + 1].content) == name]
    if len(titled) != 1:
        raise TableError(f"{len(titled)} headings are titled {name!r}; exactly one must")
    after = [index for index in starts if index > titled[0]]
    return titled[0], after[0] if after else len(tokens)


def table(text: str, header: tuple[str, ...], section: str | None = None) -> list[tuple[int, tuple[str, ...]]]:
    """(1-based line, cells) of each body row of the one rendered table headed `header`."""
    tokens = MD.parse(text)
    name = " | ".join(header)
    matching = [found for found in tables(tokens) if found.header == header]
    if len(matching) != 1:
        raise TableError(f"{len(matching)} rendered tables have the header {name}; exactly one must")
    [found] = matching
    if section is not None:
        begin, end = section_span(tokens, section)
        inside = [table for table in tables(tokens, begin, end) if table.header == header]
        if len(inside) != 1:
            raise TableError(f"the section {section!r} renders {len(inside)} tables with the header {name}; "
                             "exactly one must")
    if not found.rows:
        raise TableError(f"line {found.line}: the {name} table has no rows")
    lines = text.splitlines()
    for line, _ in found.rows:
        cells = source_cells(lines[line - 1])
        if len(cells) != len(header) or not all(cells):
            raise TableError(f"line {line}: a {name} row needs {len(header)} non-empty cells, has {list(cells)}")
    return found.rows


def plain(cell: str) -> str:
    """The rendered text of the inline Markdown `cell`: every inline token's content, line breaks as
    spaces."""
    text = []
    for block in MD.parseInline(cell):
        for token in block.children or ():
            text.append(" " if token.type in ("softbreak", "hardbreak") else token.content)
    return "".join(text)
