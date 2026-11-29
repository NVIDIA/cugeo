# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generator: render SQL support and geometry contracts for the documentation site.

Reads ``crates/sql/tests/fixtures/spatial-sql-support.json``, which
``cargo run -p cugeo-geometry-sql --features reference --example sql_frontend -- matrix``
regenerates, and writes Markdown for the site's Supported SQL reference page.
The Sphinx build (``docs/site/conf.py``) calls ``write`` on every build and the
output, ``docs/site/_generated/supported-sql.md``, is never committed. Run it by
hand to inspect the output::

    uv run --no-project python tools/sql_support_page.py [--output PATH]

``--geometry`` renders the public function table using the operation catalog's
``crates/plan/tests/fixtures/spatial-plan-support.json`` contracts.
Sphinx writes that table to ``_generated/geometry-support.md``, also untracked.

Every top-level matrix key is either rendered or listed in ``_NOT_RENDERED``;
an unknown or missing key fails, so a matrix change cannot drop content from the
page silently.
"""

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MATRIX = ROOT / "crates/sql/tests/fixtures/spatial-sql-support.json"
OPERATIONS = ROOT / "crates/plan/tests/fixtures/spatial-plan-support.json"

_RENDERED = (
    "statements", "relations", "scopes", "expressions", "group_key_types",
    "excluded", "parser", "reference_profile", "version",
)
_NOT_RENDERED = {
    "acceptance_groups": "internal test-group identifiers",
    "declarations": "obligations of an embedding adapter, not of a query author",
    "diagnostics": "diagnostic shapes of the Rust API",
    "execution": "describes the frontend crate alone; execution is covered by the page text",
}
_LISTS = ("statements", "relations", "scopes", "expressions", "group_key_types", "excluded")
_FUNCTION = re.compile(r"\b(?:ST_[A-Za-z0-9_]*[A-Za-z0-9]|GeometryType)\b")
_FUNCTION_PREFIX = re.compile(r"\bst_", re.IGNORECASE)
_SPATIAL_WORD = re.compile(r"\b(?:geometry|geometries|spatial|PostGIS|WKB|WKT|SRIDs?)\b", re.IGNORECASE)
_ESCAPE = re.compile(r"([\\`*_{}\[\]<>()#+!|~^$])")

_EXTENSIONS = {"ST_KNN": "Apache Sedona"}

# Plain wording for frontend terms. Whole entries are replaced by equality,
# fragments by substring; each must match some entry, so a matrix rewording
# fails instead of silently keeping the internal term.
_PLAIN_ENTRIES = {
    "declared base relation": "a table named in the query",
    "input-free singleton": "SELECT without FROM",
    "project": "a SELECT list over any admitted input",
    "filter TRUE": "WHERE, keeping the rows whose condition is TRUE",
    "keyed/global aggregate": "aggregation with or without GROUP BY",
}
_PLAIN_FRAGMENTS = {
    " (fused TopK)": "",
    "which Normalize rewrites to": "which cuGeo rewrites to",
    "over Binary/bytea, unary or with a non-NULL int4 literal requested SRID":
        "over binary values, with an optional literal integer SRID",
    "as canonical Window relations over": "over",
    "refused as unsupported meaning, not invalid: no canonical aggregate has an ordered form":
        "valid SQL that cuGeo does not support: its aggregates have no ordered form",
}


def _text(entry: str) -> str:
    """Escape Markdown in one matrix entry and set function names in code font."""
    out, last = [], 0
    for match in _FUNCTION.finditer(entry):
        out.append(_ESCAPE.sub(r"\\\1", entry[last:match.start()]))
        out.append(f"`{match.group(0)}`")
        last = match.end()
    out.append(_ESCAPE.sub(r"\\\1", entry[last:]))
    return "".join(out)


def _bullets(entries: list[str]) -> list[str]:
    return [f"- {_text(entry)}" for entry in entries] + [""]


def _check_names(entry: str) -> None:
    """Fail on an ``ST_`` spelling the function pattern does not recognize."""
    recognized = [name for name in _FUNCTION.findall(entry) if name.startswith("ST_")]
    if len(_FUNCTION_PREFIX.findall(entry)) != len(recognized):
        raise ValueError(f"unclassifiable function name in support matrix entry: {entry!r}")


def _is_spatial(entry: str) -> bool:
    return bool(_FUNCTION.search(entry) or _SPATIAL_WORD.search(entry))


def _plain(lists: dict[str, list[str]]) -> dict[str, list[str]]:
    used = set()
    result = {}
    for key, entries in lists.items():
        plain = []
        for entry in entries:
            if entry in _PLAIN_ENTRIES:
                used.add(entry)
                entry = _PLAIN_ENTRIES[entry]
            for fragment, replacement in _PLAIN_FRAGMENTS.items():
                if fragment in entry:
                    used.add(fragment)
                    entry = entry.replace(fragment, replacement)
            plain.append(entry)
        result[key] = plain
    unused = sorted((set(_PLAIN_ENTRIES) | set(_PLAIN_FRAGMENTS)) - used)
    if unused:
        raise ValueError(f"plain-wording replacements match no matrix entry: {unused}")
    return result


def _functions(lists: dict[str, list[str]]) -> list[str]:
    names = set()
    for key in ("expressions", "relations"):
        for entry in lists[key]:
            names.update(_FUNCTION.findall(entry))
    missing = sorted(set(_EXTENSIONS) - names)
    if missing:
        raise ValueError(f"extensions no longer in the support matrix: {missing}")
    return sorted(names, key=str.lower)


def _index_entry(name: str) -> str:
    return f"`{name}` ({_EXTENSIONS[name]})" if name in _EXTENSIONS else f"`{name}`"


def render(matrix: dict) -> str:
    """Return the page body for ``matrix``; raise ``ValueError`` on an unknown shape,
    an unrecognized function spelling or a stale wording or extension entry."""
    keys = set(matrix)
    expected = set(_RENDERED) | set(_NOT_RENDERED)
    if keys != expected:
        missing, unknown = sorted(expected - keys), sorted(keys - expected)
        raise ValueError(f"support matrix keys changed: missing {missing}, unknown {unknown}")
    for key in _LISTS:
        for entry in matrix[key]:
            _check_names(entry)

    lists = _plain({key: matrix[key] for key in _LISTS})
    parser = matrix["parser"]
    spatial = [entry for entry in lists["expressions"] if _is_spatial(entry)]
    other = [entry for entry in lists["expressions"] if not _is_spatial(entry)]
    lines = [
        f"Generated from support matrix version {matrix['version']}. SQL is parsed with the "
        f"PostgreSQL {parser['postgresql_major']} grammar; the reference profile is "
        f"`{matrix['reference_profile']}`. The entries use the SQL frontend's own terms: "
        "`int4`, `int8` and `float8` are `integer`, `bigint` and `double precision`, and "
        "*lowered to* or *rewritten as* names the equivalent form cuGeo evaluates.",
        "",
        "## Spatial functions at a glance",
        "",
        "Every spatial function the frontend admits in some form.",
        "",
        ", ".join(_index_entry(name) for name in _functions(lists)),
        "",
        "## Statements",
        "",
        *_bullets(lists["statements"]),
        "## Query shapes",
        "",
        "Relations, joins, grouping, ordering and limits the frontend admits.",
        "",
        *_bullets(lists["relations"]),
        "## Spatial expressions",
        "",
        *_bullets(spatial),
        "## Other expressions, aggregates and literals",
        "",
        *_bullets(other),
        "## Grouping key types",
        "",
        "`GROUP BY` and `SELECT DISTINCT` keys can have these types.",
        "",
        *_bullets(lists["group_key_types"]),
        "## Names and scopes",
        "",
        *_bullets(lists["scopes"]),
        "## Refused as unsupported",
        "",
        "The frontend refuses these forms with an `Unsupported` diagnostic.",
        "",
        *_bullets(lists["excluded"]),
    ]
    return "\n".join(lines)


def write(output: Path, matrix_path: Path = MATRIX) -> None:
    """Render ``matrix_path`` into ``output``, rewriting it only when the text changes."""
    text = render(json.loads(matrix_path.read_text(encoding="utf-8")))
    output.parent.mkdir(parents=True, exist_ok=True)
    if not output.exists() or output.read_text(encoding="utf-8") != text:
        output.write_text(text, encoding="utf-8")


def render_geometry(matrix: dict, catalog: dict) -> str:
    """Render public SQL names and catalog input contracts, without inferring execution support."""
    render(matrix)
    operations = {}
    for entry in catalog["operations"]:
        if entry["id"].startswith("spatial:"):
            key = entry["id"].split(":")[1].replace("_", "").lower()
            if key in operations:
                raise ValueError(f"duplicate normalized operation key: {key}")
            operations[key] = entry
    lines = [catalog["qualification"], "",
             "| Function | Geometry input / signature | Dimensions | EMPTY | NULL |",
             "| --- | --- | --- | --- | --- |"]
    for name in _functions(matrix):
        key = name.removeprefix("ST_").replace("_", "").lower()
        key = {"ST_Point": "makepoint", "ST_GeometryType": "stgeometrytype"}.get(name, key)
        entry = operations.get(key)
        if entry is None:
            if name not in {"ST_Collect", "ST_KNN"}:
                raise ValueError(f"public function has no catalog mapping: {name}")
            cells = ["Unrepresented"] * 4
        else:
            cells = ["<br>".join(_text(signature) for signature in entry["signatures"])]
            cells += [_text(entry[field]) for field in ("dimensions", "empties", "nulls")]
        lines.append("| " + " | ".join([f"`{name}`", *cells]) + " |")
    return "\n".join(lines) + "\n"


def write_geometry(output: Path, matrix_path: Path = MATRIX) -> None:
    """Render ``matrix_path`` with the operation matrix, writing only changed text."""
    text = render_geometry(json.loads(matrix_path.read_text(encoding="utf-8")),
                           json.loads(OPERATIONS.read_text(encoding="utf-8")))
    output.parent.mkdir(parents=True, exist_ok=True)
    if not output.exists() or output.read_text(encoding="utf-8") != text:
        output.write_text(text, encoding="utf-8")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--matrix", type=Path, default=MATRIX)
    parser.add_argument("--output", type=Path, help="write here instead of standard output")
    parser.add_argument("--geometry", action="store_true", help="render the geometry contract table")
    args = parser.parse_args(argv)
    if args.geometry:
        if args.output is None:
            sys.stdout.write(render_geometry(json.loads(args.matrix.read_text(encoding="utf-8")),
                                             json.loads(OPERATIONS.read_text(encoding="utf-8"))))
        else:
            write_geometry(args.output, args.matrix)
        return 0
    if args.output is None:
        sys.stdout.write(render(json.loads(args.matrix.read_text(encoding="utf-8"))))
    else:
        write(args.output, args.matrix)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
