# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared steps of the stored SQL capture generators and their offline manifest checks.

Owns the SQL that captured outcomes of expressions that may raise (`outcomes_sql`) and geometry
member lists (`members_sql`), SQL and WKT literals (`literal`, `geometry`), float8 decoding of
big-endian binary64 responses without decimal rounding (`float8`), and the check over a generator's
fixtures and manifest (`check`).
"""

from __future__ import annotations

import hashlib
import json
import struct
import sys
from pathlib import Path
from typing import Callable

import oracle_manifest


def literal(text: str) -> str:
    """`text` as an SQL string literal."""
    return "'" + text.replace("'", "''") + "'"


def geometry(wkt: str) -> str:
    """`wkt` as an SQL geometry expression."""
    return f"{literal(wkt)}::geometry"


def outcomes_sql(expressions: list[str]) -> str:
    """The SQL that captured the outcome of each expression; empty for no expression."""
    if not expressions:
        return ""
    return OUTCOMES_SQL.format(cases=",".join(f"({i}, {literal(e)})" for i, e in enumerate(expressions)))


OUTCOMES_SQL = """
\\set QUIET on
CREATE TEMP TABLE outcome(i int, value text, state text, message text);
DO $outcome$
DECLARE c record; v text;
BEGIN
  FOR c IN SELECT * FROM (VALUES {cases}) AS e(i, expression) LOOP
    BEGIN
      EXECUTE 'SELECT (' || c.expression || ')::text' INTO v;
      INSERT INTO outcome VALUES (c.i, v, '00000', NULL);
    EXCEPTION WHEN OTHERS THEN
      INSERT INTO outcome VALUES (c.i, NULL, SQLSTATE, SQLERRM);
    END;
  END LOOP;
END $outcome$;
SELECT i, value IS NULL, encode(convert_to(coalesce(value, ''), 'UTF8'), 'hex'),
       state, message IS NULL, encode(convert_to(coalesce(message, ''), 'UTF8'), 'hex')
FROM outcome ORDER BY i;
"""


def _members_statements(geometries: list[str]) -> tuple[str, str]:
    values = ",\n".join(f"({i}, {g})" for i, g in enumerate(geometries))
    return MEMBERS_SQL.format(values=values), POINTS_SQL.format(values=values)


def members_sql(geometries: list[str]) -> str:
    """The SQL that captured the member lists of `geometries`, in order."""
    return "".join(_members_statements(geometries))


MEMBERS_SQL = """
WITH c(i, g) AS (VALUES {values})
SELECT i, ST_GeometryType(g), ST_IsEmpty(g), ST_NumGeometries(g), encode(ST_AsEWKB(g, 'NDR'), 'hex')
FROM c ORDER BY i;
"""
# One line per point of a member, or one with no point for an EMPTY member; a
# Polygon member's point path is (ring, point), any other's (point) or empty. A
# missing Z or M is an empty field.
POINTS_SQL = """
WITH c(i, g) AS (VALUES {values}),
m AS (SELECT i, n, ST_GeometryN(g, n) AS m
      FROM c, generate_series(1, ST_NumGeometries(g)) AS n)
SELECT i, n, coalesce(array_length((d).path, 1), 0),
       coalesce((d).path[1], 0),
       encode(float8send(ST_X((d).geom)), 'hex'), encode(float8send(ST_Y((d).geom)), 'hex'),
       coalesce(encode(float8send(ST_Z((d).geom)), 'hex'), ''),
       coalesce(encode(float8send(ST_M((d).geom)), 'hex'), '')
FROM m LEFT JOIN LATERAL ST_DumpPoints(m.m) AS d ON true
ORDER BY i, n, (d).path;
"""


def float8(hex_be: str) -> str:
    """Python's round-trip repr of the double whose big-endian bytes `hex_be` spells."""
    return repr(struct.unpack(">d", bytes.fromhex(hex_be))[0])


def rendered_fields(generator: str, fixtures: dict[Path, object], authorship: str | None = None) -> dict:
    """The manifest fields of `fixtures`, each a stored path mapped to its cases (JSON values), that need
    no reference: the generator, `authorship` when given, and per fixture name the sha256 of its cases
    (canonical JSON)."""
    fields = {"generator": generator, "fixtures": {path.name: {
        "cases_sha256": hashlib.sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest()}
        for path, cases in fixtures.items()}}
    return fields if authorship is None else {**fields, "authorship": authorship}


# Files of backends/cuda/tests/geometry/fixtures that no manifest there records: test headers and
# fixtures another generator writes.
GEOMETRY_FIXTURE_FILES = frozenset({
    "constructor-rows.hpp", "geometry-overlay-order.tsv", "spatialbench-q9-sf1.tsv", "unary-union-cases.hpp"})


def sibling_records(manifest: Path) -> set[str]:
    """The manifests in `manifest`'s directory (`*manifest.json`) and the files the others record.
    Raises StoredOracleError naming a sibling that is unreadable, not a JSON object, or records a
    `sha256` that `oracle_manifest.check_records` refuses; a sibling without `sha256` records none."""
    names: set[str] = set()
    for other in manifest.parent.glob("*manifest.json"):
        names.add(other.name)
        if other == manifest:
            continue
        try:
            sibling = json.loads(other.read_text())
            if not isinstance(sibling, dict):
                raise ValueError("not a JSON object")
            if "sha256" in sibling:
                oracle_manifest.check_records(sibling["sha256"], "sha256")
        except (OSError, ValueError) as error:
            raise oracle_manifest.StoredOracleError(f"stored files: sibling manifest {other.name}: {error}") from None
        names.update(sibling.get("sha256", ()))
    return names


def check(manifest: Path, generator: str, fixtures: dict[Path, object],
          capture: Callable[[], str], unrecorded: frozenset[str] | None = frozenset(), *,
          authorship: str | None = None) -> int:
    """Check `manifest` (tools/oracle_manifest.py) against `fixtures`, each stored path mapped to its
    cases as JSON values, reading files only. Returns 1 after naming the refused part when the
    identity, a fixture's sha256, the capture SQL (`capture()`) or the cases differ from the generator
    or a file of the directory is recorded by no manifest, and 0 otherwise. Every fixture lives in
    `manifest`'s directory. A manifest named `oracle_manifest.MANIFEST` owns its directory: every other
    file in it is refused. Any other name marks a directory other manifests share: the files they
    record, the files of a nested fixture and the names in `unrecorded` are not refused. `unrecorded`
    None, for a directory that also holds sources and other files no manifest could record, refuses
    nothing."""
    directory = manifest.parent
    names = {path.relative_to(directory).as_posix() for path in fixtures}
    fields = rendered_fields(generator, fixtures, authorship)
    try:
        if unrecorded is not None and manifest.name != oracle_manifest.MANIFEST:
            unrecorded = unrecorded | sibling_records(manifest)
        oracle_manifest.check(directory, json.loads(manifest.read_text()), names=names, fields=fields,
                              unrecorded=unrecorded, capture=capture)
    except (OSError, ValueError) as error:
        print(f"{manifest.relative_to(oracle_manifest.ROOT)}: {error}", file=sys.stderr)
        return 1
    return 0
