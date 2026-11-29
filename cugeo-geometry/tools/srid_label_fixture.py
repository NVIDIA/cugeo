#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check retained pinned SQL SRID-label captures without a reference service.

check validates tests/fixtures/srid-label/manifest.json (SQL, EWKB/SRID/EWKT/
SQLSTATE, provenance and seals). rows-check validates srid-label-rows inputs
and typed occurrence answers. Types/typmods compare; notices and database-local
OIDs are not identity. Valid Z/M or GeometryCollection answers imply no engine capability.
sdk-generate/sdk-check render backends/cuda/tests/io/wkb_srid_records.hpp
from the same sealed answers, offline and without changing captured values.
"""
from __future__ import annotations

import hashlib
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/srid-label"
ROW_FIXTURE = ROOT / "tests/fixtures/srid-label-rows"
sys.path.insert(0, str(ROOT / "tools"))
import manifest_cases  # noqa: E402
import oracle_manifest  # noqa: E402

SRIDS = (
    ("zero", 0), ("epsg_4326", 4326), ("missing_positive", 123456),
    ("reserved_start", 999000), ("reserved_end", 999999),
    ("negative", -1), ("minimum_int4", -2147483648),
    ("maximum_int4", 2147483647),
    *((f"boundary_{value}", value) for value in (
        -2147483647, 1, 999998, 1000000, 1000001, 1000997, 1000998,
        1000999, 1001996, 1001997, 1001998, 2147483646,
    )),
)
GEOMETRIES = (
    ("point", "ST_GeomFromText('POINT(1 2)')"),
    ("empty", "ST_GeomFromText('POINT EMPTY')"),
    ("z", "ST_GeomFromText('POINT Z (1 2 3)')"),
    ("m", "ST_GeomFromText('POINT M (1 2 4)')"),
)
SPDX_HEADER = (
    "// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.",
    "// SPDX-License-Identifier: Apache-2.0")
SDK_HEADER = ROOT / "backends/cuda/tests/io/wkb_srid_records.hpp"
EWKB_4326 = "0101000020e6100000000000000000f03f0000000000000040"
WKB_POINT = "0101000000000000000000f03f0000000000000040"


def corpus() -> dict[str, list[dict[str, str]]]:
    """Named SQL expressions, independent of the captured answers."""
    labels = [
        {"name": f"set_{shape}_{name}", "sql": f"ST_SetSRID({geometry}, {srid})"}
        for shape, geometry in GEOMETRIES for name, srid in SRIDS
    ]
    labels.extend((
        {"name": "set_null_geometry", "sql": "ST_SetSRID(NULL::geometry, 4326)"},
        {"name": "set_null_srid", "sql": "ST_SetSRID(ST_GeomFromText('POINT(1 2)'), NULL::int4)"},
    ))
    source = f"decode('{EWKB_4326}', 'hex')"
    plain = f"decode('{WKB_POINT}', 'hex')"
    wkb = [
        {"name": "encoded_override_zero", "sql": f"ST_GeomFromWKB({source}, 0)"},
        {"name": "encoded_override_3857", "sql": f"ST_GeomFromWKB({source}, 3857)"},
        {"name": "encoded_one_argument", "sql": f"ST_GeomFromWKB({source})"},
        {"name": "plain_one_argument", "sql": f"ST_GeomFromWKB({plain})"},
        {"name": "null_wkb", "sql": "ST_GeomFromWKB(NULL::bytea, 4326)"},
        {"name": "null_srid", "sql": f"ST_GeomFromWKB({source}, NULL::int4)"},
    ]
    labelled = "ST_SetSRID(ST_GeomFromText('{}'), 3857)"
    relabel = [
        {"name": f"geometry_relabel_{shape}_{name}",
         "sql": f"ST_GeomFromWKB({labelled.format(text)}, {srid})"}
        for shape, text in (("point", "POINT(1 2)"), ("empty", "POINT EMPTY"),
                            ("z", "POINT Z (1 2 3)"))
        for name, srid in (("zero", 0), ("3857", 3857), ("epsg_4326", 4326), ("negative", -1))
    ]
    relabel.extend((
        {"name": "geometry_relabel_null_geometry", "sql": "ST_GeomFromWKB(NULL::geometry, 4326)"},
        {"name": "geometry_relabel_null_srid",
         "sql": f"ST_GeomFromWKB({labelled.format('POINT(1 2)')}, NULL::int4)"},
    ))
    invalid = [
        {"name": "invalid_wkb_bytes", "sql": "ST_GeomFromWKB(decode('01', 'hex'), 4326)"},
        {"name": "invalid_wkb_signature", "sql": "ST_GeomFromWKB(42::int4, 4326)"},
        {"name": "invalid_set_srid_signature", "sql": "ST_SetSRID(42::int4, 4326)"},
        *({"name": f"ambiguous_set_srid_null_{label.lower()}", "sql": f"ST_SetSRID(NULL, {label})"}
          for label in ("4326", "0", "NULL")),
    ]
    return {"cases": labels + wkb + relabel, "invalid": invalid}


def manifest_sets() -> dict[Path, dict[str, list[str]]]:
    """Owned fixture directories and their case and invalid-input list names."""
    import srid_label_rows as rows
    return {FIXTURE: {key: [case["name"] for case in cases] for key, cases in corpus().items()},
            ROW_FIXTURE: {**{key: [case["name"] for case in cases] for key, cases in rows.corpus().items()},
                          "tables": list(rows.tables())}}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(value: object) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()


def inspect(path: Path = FIXTURE / "manifest.json") -> dict:
    """Read a complete manifest before contacting the reference."""
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"{path}: absent or empty manifest")
    manifest = json.loads(path.read_text())
    manifest_cases.check(path, manifest_sets()[FIXTURE])
    if manifest.get("inputs_sha256") != digest(canonical(corpus())):
        raise ValueError(f"{path}: input hash differs from the corpus")
    if set(oracle_manifest.fields_of(manifest)) != {"generator", "inputs_sha256", *corpus()} or \
            manifest["generator"] != "tools/srid_label_fixture.py":
        raise ValueError(f"{path}: manifest fields differ")
    oracle_manifest.check(path.parent, manifest, names=(), capture=capture_sql())
    for key, cases in corpus().items():
        for expected, saved in zip(cases, manifest[key]):
            if saved.get("sql") != expected["sql"] or not isinstance(saved.get("answer"), dict):
                raise ValueError(f"{path}: {expected['name']} has missing or changed input/answer")
    return manifest


def sdk_header(path: Path = FIXTURE / "manifest.json") -> str:
    """Render standalone SDK controls from retained WKB inputs and answers."""
    saved = inspect(path)
    rows = [*SPDX_HEADER, "",
            "// Generated by tools/srid_label_fixture.py sdk-generate from retained SQL oracle answers.",
            f"// Manifest SHA-256: {digest(path.read_bytes())}",
            "static const SridRecord srid_records[] = {"]
    selected = [case for case in saved["cases"]
                if case["name"].startswith(("encoded_", "plain_"))]
    if not selected:
        raise ValueError("no retained WKB SDK controls")
    for case in selected:
        encoded = re.search(r"decode\('([0-9a-f]+)', 'hex'\)", case["sql"])
        answer = case["answer"]
        if not encoded or not isinstance(answer.get("srid"), int) or not answer.get("ewkb"):
            raise ValueError(f"{case['name']}: missing SDK WKB input or answer")
        bytes.fromhex(answer["ewkb"])
        values = [case["name"], encoded[1], answer["ewkb"]]
        rows.append("    {" + ", ".join(json.dumps(value) for value in values) +
                    f", {answer['srid']}" + "},")
    return "\n".join([*rows, "};", ""])


CAPTURE_SQL = """
CREATE FUNCTION pg_temp.capture(expression text) RETURNS jsonb AS $$
DECLARE g geometry;
BEGIN
  EXECUTE 'SELECT ' || expression INTO g;
  RETURN jsonb_build_object('ewkb', encode(ST_AsEWKB(g, 'NDR'), 'hex'),
                            'srid', ST_SRID(g), 'ewkt', ST_AsEWKT(g));
EXCEPTION WHEN others THEN
  RETURN jsonb_build_object('sqlstate', SQLSTATE);
END $$ LANGUAGE plpgsql;
"""


def capture_sql() -> str:
    """The capture batch: the capture function, then one query capturing every input."""
    entries = [(key, case) for key, cases in corpus().items() for case in cases]
    values = ",\n".join(
        f"({i}, '{key}', '{case['name']}', '{case['sql'].replace(chr(39), chr(39) * 2)}')"
        for i, (key, case) in enumerate(entries)
    )
    return (CAPTURE_SQL + "\nSELECT jsonb_agg(jsonb_build_object('group', grp, 'name', name, "
            "'answer', pg_temp.capture(expression)) ORDER BY i) "
            f"FROM (VALUES {values}) AS v(i, grp, name, expression);")


def inspect_rows(directory: Path = ROW_FIXTURE):
    """Load complete, source-current typed rows and Parquet inputs without a service.

    Hashes establish retained capture integrity, not independent live recapture.
    The manifest records reference semantics only, never engine capabilities.
    """
    import pyarrow.parquet as pq
    import srid_label_rows as rows
    expected_files = {'manifest.json', *(f'{name}.parquet' for name in rows.tables())}
    if not directory.is_dir() or {p.name for p in directory.iterdir()} != expected_files:
        raise ValueError('SRID row fixture inventory differs')
    path = directory / 'manifest.json'
    data = path.read_bytes()
    saved = json.loads(data)
    manifest_cases.check(path, manifest_sets()[ROW_FIXTURE])
    if (set(oracle_manifest.fields_of(saved)) != {'generator', 'inputs_sha256', 'queries_sha256', 'producer',
                                                   'capability', 'tables', *rows.corpus()}
            or saved['generator'] != 'tools/srid_label_fixture.py'
            or saved['tables'] != list(rows.tables())
            or saved['inputs_sha256'] != digest(canonical(rows.inputs()))
            or saved['queries_sha256'] != digest(canonical(rows.corpus()))
            or saved['capability'] != 'not_assessed'):
        raise ValueError('SRID row input or query identity differs')
    if (set(saved['producer']) != {'python', 'pyarrow'}
            or any(not isinstance(v, str) or not v for v in saved['producer'].values())):
        raise ValueError('SRID row producer identity is absent')
    oracle_manifest.check(directory, saved, capture=rows_capture_sql())
    for name, table in rows.tables().items():
        oracle_manifest.check_table(f'{name}.parquet', pq.read_table(directory / f'{name}.parquet'), table)
    validate_row_answers(saved)
    return saved


def validate_row_answers(saved):
    import srid_label_rows as rows
    names = {key: [case['name'] for case in cases] for key, cases in rows.corpus().items()}
    problems = manifest_cases.problems({key: saved.get(key) for key in names}, names)
    if problems:
        raise ValueError('; '.join(problems))
    rows.limit_boundaries()
    for group, cases in rows.corpus().items():
        for specification, case in zip(cases, saved[group]):
            if {k: v for k, v in case.items() if k != 'answer'} != specification:
                raise ValueError('SRID row query/order/tier/scope differs')
            answer = case['answer']
            if answer != rows.canonical_answer(answer, case['ordering']):
                raise ValueError('SRID row result is not canonical')
            if (group == 'invalid') != (answer['error'] is not None):
                raise ValueError('SRID row error/valid outcome differs')
            rows.validate_limited_answer(case)


TYPES_SQL = 'SELECT oid::int8, typname FROM pg_type'


def _table_sql(name, fields):
    pg_types = {'int64': 'int8', 'int32': 'int4', 'string': 'text', 'binary': 'bytea'}
    ddl = f"CREATE TABLE {name} (" + ', '.join(f'{n} {pg_types[t]}' for n, t, _ in fields) + ')'
    placeholders = ', '.join(f"decode(${i}, 'hex')" if t == 'binary' else f'${i}'
                             for i, (_, t, _) in enumerate(fields, 1))
    return ddl, f'INSERT INTO {name} VALUES ({placeholders})'


def rows_capture_sql():
    """The SQL whose results the stored rows are, in order: each input table's DDL and
    one parameterized INSERT per row (the parameters are the stored Parquet values), the type-name
    query, then every case's query."""
    import srid_label_rows as rows
    texts = []
    for name, table in rows.inputs().items():
        ddl, insert = _table_sql(name, table['schema'])
        texts += [ddl, *[insert] * len(table['rows'])]
    texts.append(TYPES_SQL)
    texts += [case['sql'] for cases in rows.corpus().values() for case in cases]
    return '\n'.join(texts) + '\n'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["check", "sdk-generate", "sdk-check", "rows-check"])
    parser.add_argument("--fixture", type=Path)
    args = parser.parse_args()
    if args.fixture is None:
        args.fixture = ROW_FIXTURE if args.command == "rows-check" else FIXTURE
    if args.command == "rows-check":
        inspect_rows(args.fixture)
        print(f"{args.command}: complete SRID row corpus")
    elif args.command.startswith("sdk-"):
        rendered = sdk_header(args.fixture / "manifest.json")
        if args.command == "sdk-generate":
            SDK_HEADER.write_text(rendered)
        elif SDK_HEADER.read_text() != rendered:
            raise SystemExit(f"{SDK_HEADER}: differs from retained SRID controls")
        print(f"{args.command}: retained SDK controls match")
    else:
        inspect(args.fixture / "manifest.json")
        print(f"check: {len(manifest_sets()[FIXTURE]['cases'])} cases retained")


if __name__ == "__main__":
    main()
