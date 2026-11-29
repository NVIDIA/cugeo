#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build branch-preparation inputs, check retained SQL answers, and time resident cases.

Integer-formula inputs match PostgreSQL exactly; the 1/8 grid includes
ST_Within boundary exclusions. Stored answers are pinned independent SQL captures
in crates/execution/tests/fixtures/branch-preparation. check_fixture is offline.

    tools/gpu_run -- uv run --group test python tools/branch_preparation_file_fixture.py \\
        --repeat 7 [--reserve-policy retain] --out <file.json>

Timings include the sql call and host row export. --reserve-policy selects
release (default) or retain before the first query.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import manifest_cases  # noqa: E402
import oracle_manifest  # noqa: E402

FIXTURE = ROOT / "crates/execution/tests/fixtures/branch-preparation"
GENERATOR = "tools/branch_preparation_file_fixture.py"
DATABASE = ""
SIDE = 200
TRIPS = 8_000_000
# (z_zonekey, z_district, boundary) after the grid: a NULL, an EMPTY and square 0 again.
EXTRA_ZONES = [(SIDE * SIDE, 0, None), (SIDE * SIDE + 1, 1, "EMPTY"), (SIDE * SIDE + 2, 5, 0)]
# Trip i's pickup is NULL when i % 997 == 0 and EMPTY when i % 991 == 1; its dropoff
# NULL when i % 983 == 2 and EMPTY when i % 977 == 3. Hashes stay below 2^63 in bigint.
POINTS = {"t_pickuploc": (2654435761, 97, 997, 0, 991, 1),
          "t_dropoffloc": (2246822519, 13, 983, 2, 977, 3)}

Z = "ST_GeomFromWKB(z.z_boundary)"


def _branch(column: str, aggregate: str = "COUNT(*)", table: str = "trip t") -> str:
    return (f"SELECT z.z_district AS district, {aggregate} AS n\nFROM {table} JOIN zone z"
            f" ON ST_Within(ST_GeomFromWKB(t.{column}), {Z})\nGROUP BY z.z_district")


def _independent(aggregate: str, dropped: str | None = None) -> str:
    return (f"WITH picked AS (\n{_branch('t_pickuploc', aggregate)}\n), dropped AS (\n"
            f"{_branch('t_dropoffloc', dropped or aggregate)}\n)\n"
            "SELECT p.district, p.n AS picked, d.n AS dropped\n"
            "FROM picked p JOIN dropped d ON p.district = d.district\nORDER BY p.district")


CASES = {
    "independent": _independent("COUNT(*)"),
    "pickups": _branch("t_pickuploc") + "\nORDER BY district",
    "dropoffs": _branch("t_dropoffloc") + "\nORDER BY district",
    "independent-max": _independent("MAX(t.t_tripkey)"),
    "pickups-max": _branch("t_pickuploc", "MAX(t.t_tripkey)") + "\nORDER BY district",
    "dropoffs-max": _branch("t_dropoffloc", "MAX(t.t_tripkey)") + "\nORDER BY district",
    "dependent": ("WITH picked AS (\nSELECT t.t_dropoffloc\nFROM trip t JOIN zone z"
                  f" ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), {Z})\nWHERE z.z_district < 49\n)\n"
                  + _branch("t_dropoffloc", table="picked t") + "\nORDER BY district"),
    "independent-limit-0": _independent("COUNT(*)") + "\nLIMIT 0",
    "divided-limit-0": _independent("COUNT(*)", "SUM(1 / (z.z_district - z.z_district))") + "\nLIMIT 0",
}
# Each raises in the SQL oracle: the query of `divided-limit-0` without its LIMIT 0.
RAISING = {"divided": CASES["divided-limit-0"].removesuffix("\nLIMIT 0")}


def _wkb(layout: list[tuple[str, str]], values: dict[str, np.ndarray], valid: np.ndarray) -> pa.Array:
    """A large_binary array of fixed-size little-endian WKB records."""
    records = np.zeros(len(valid), np.dtype(layout))
    for name, value in values.items():
        records[name] = value
    size = records.dtype.itemsize
    offsets = np.arange(len(valid) + 1, dtype=np.int64) * size
    mask = np.packbits(valid, bitorder="little")
    return pa.Array.from_buffers(pa.large_binary(), len(valid),
                                 [pa.py_buffer(mask), pa.py_buffer(offsets), pa.py_buffer(records)])


def inputs(trips: int = TRIPS) -> dict[str, pa.Table]:
    keys = np.arange(SIDE * SIDE, dtype=np.int64)
    x, y = (keys % SIDE).astype(np.float64), (keys // SIDE).astype(np.float64)
    ring = np.stack([x, y, x, y + 1, x + 1, y + 1, x + 1, y, x, y], axis=1)
    squares = _wkb([("o", "u1"), ("t", "<u4"), ("r", "<u4"), ("n", "<u4"), ("c", "<f8", (10,))],
                   {"o": 1, "t": 3, "r": 1, "n": 5, "c": ring}, np.ones(len(keys), bool))
    extra = [None if g is None else bytes([1, 3, 0, 0, 0, 0, 0, 0, 0]) if g == "EMPTY"
             else squares[g].as_py() for _, _, g in EXTRA_ZONES]
    zone = pa.table({
        "z_zonekey": np.concatenate([keys, [k for k, _, _ in EXTRA_ZONES]]),
        "z_district": np.concatenate([(keys % SIDE * 31 + keys // SIDE * 17) % 97,
                                      [d for _, d, _ in EXTRA_ZONES]]),
        "z_boundary": pa.concat_arrays([squares, pa.array(extra, pa.large_binary())]),
    })
    ids = np.arange(trips, dtype=np.int64)
    columns = {"t_tripkey": ids}
    for column, (factor, offset, null_mod, null_at, empty_mod, empty_at) in POINTS.items():
        hashed = (ids * factor + offset) % 2**32 // 256
        cells = SIDE * 8
        empty = ids % empty_mod == empty_at
        px = np.where(empty, np.nan, (hashed % cells) / 8)
        py = np.where(empty, np.nan, (hashed // cells % cells) / 8)
        columns[column] = _wkb([("o", "u1"), ("t", "<u4"), ("x", "<f8"), ("y", "<f8")],
                               {"o": 1, "t": 1, "x": px, "y": py}, ids % null_mod != null_at)
    return {"zone": zone, "trip": pa.table(columns)}


def _point_sql(column: str) -> str:
    factor, offset, null_mod, null_at, empty_mod, empty_at = POINTS[column]
    hashed = f"(i * {factor} + {offset}) % 4294967296 / 256"
    cells = SIDE * 8
    return (f"CASE WHEN i % {null_mod} = {null_at} THEN NULL WHEN i % {empty_mod} = {empty_at}"
            " THEN ST_AsBinary('POINT EMPTY'::geometry) ELSE ST_AsBinary(ST_MakePoint("
            f"({hashed} % {cells})::float8 / 8, ({hashed} / {cells} % {cells})::float8 / 8)) END")


def _load_sql(trips: int) -> str:
    extra = ", ".join(
        f"({k}, {d}, " + ("NULL" if g is None else "ST_AsBinary('POLYGON EMPTY'::geometry)"
                          if g == "EMPTY" else "ST_AsBinary(ST_MakeEnvelope(0, 0, 1, 1))") + ")"
        for k, d, g in EXTRA_ZONES)
    return (
        "CREATE TABLE zone AS SELECT k AS z_zonekey,"
        f" (k % {SIDE} * 31 + k / {SIDE} * 17) % 97 AS z_district,"
        f" ST_AsBinary(ST_MakeEnvelope(k % {SIDE}, k / {SIDE}, k % {SIDE} + 1, k / {SIDE} + 1))"
        f" AS z_boundary FROM generate_series(0::bigint, {SIDE * SIDE - 1}) k;"
        f" INSERT INTO zone VALUES {extra};"
        f" CREATE INDEX ON zone USING gist ({Z.replace('z.', '')});"
        # A view avoids storing generated rows in the reference's small tmpfs.

        f" CREATE VIEW trip AS SELECT i AS t_tripkey, {_point_sql('t_pickuploc')} AS t_pickuploc,"
        f" {_point_sql('t_dropoffloc')} AS t_dropoffloc FROM generate_series(0::bigint, {trips - 1}) i;"
        " ANALYZE;")


DIGESTED = (("zone", "z_zonekey", "z_boundary"), ("trip", "t_tripkey", "t_pickuploc"),
            ("trip", "t_tripkey", "t_dropoffloc"))


def _digest_sql(table: str, key: str, column: str) -> str:
    g = f"ST_GeomFromWKB({column})"
    return (f"SELECT count({column}), count(*) FILTER (WHERE ST_IsEmpty({g})),"
            f" sum(CASE WHEN NOT ST_IsEmpty({g}) THEN ({key} % 1009 + 1) * ((ST_XMin({g}) * 8)::bigint"
            f" * 4096 + (ST_YMin({g}) * 8)::bigint + 1) END) FROM {table}")


def _digests(tables: dict[str, pa.Table]) -> list[str]:
    """Per geometry column: rows present, EMPTY rows and the key-weighted sum of
    the least corner in 1/8 units, as `_digest_sql` computes them in the SQL oracle."""
    found = []
    for table, key, column in DIGESTED:
        values = tables[table][column].combine_chunks()
        valid = values.is_valid().to_numpy(zero_copy_only=False)
        offsets = np.frombuffer(values.buffers()[1], np.int64)[values.offset:values.offset + len(values) + 1]
        data = np.frombuffer(values.buffers()[2], np.uint8)
        starts, lengths = offsets[:-1][valid], np.diff(offsets)[valid]
        # A square's least corner is its first vertex, after the ring count.
        first = np.where(lengths > 9, np.where(data[starts + 1] == 3, starts + 13, starts + 5), 0)
        x, y = (data[(first + at)[:, None] + np.arange(8)].view("<f8").ravel() for at in (0, 8))
        empty = (lengths == 9) | np.isnan(x)
        cell = np.where(empty, 0, np.nan_to_num(x) * 8 * 4096 + np.nan_to_num(y) * 8 + 1)
        weight = tables[table][key].to_numpy()[valid] % 1009 + 1
        total = int((weight * cell.astype(np.int64)).sum())
        found.append(f"{int(valid.sum())}\t{int(empty.sum())}\t{total}")
    return found


def _statement(sql: str) -> str:
    """The recorded capture statement for `sql`: the session setting, then `sql`."""
    return f"SET max_parallel_workers_per_gather = 8;\n{sql};\n"


def capture_sql() -> str:
    """The SQL that loaded the inputs and capture every answer and error, in order."""
    return "".join(_statement(sql) for sql in (_load_sql(TRIPS), *RAISING.values(), *CASES.values()))


def _manifest_body(errors: dict[str, str]) -> dict:
    return {
        "generator": GENERATOR,
        "trips": TRIPS,
        "cases": [{"name": name, "sql": f"{name}.sql", "expected": f"{name}.tsv"} for name in CASES],
        "errors": [{"name": name, "sql": f"{name}.sql", "sqlstate": errors[name]} for name in RAISING],
    }


def _rendered() -> dict[str, bytes]:
    """The stored files the generator writes without the reference: every statement and the inputs."""
    return {**{f"{name}.sql": (sql + "\n").encode() for name, sql in (CASES | RAISING).items()},
            "inputs.sql": (_load_sql(TRIPS) + "\n").encode()}


def _fixture_files() -> set[str]:
    return {*_rendered(), *(f"{name}.tsv" for name in CASES)}


def manifest_sets() -> dict[Path, dict[str, list[str]]]:
    """Owned fixture directories and their manifest list names, in corpus order."""
    return {FIXTURE: {"cases": list(CASES), "errors": list(RAISING)}}


def check_fixture() -> None:
    manifest_cases.check(FIXTURE / "manifest.json", manifest_sets()[FIXTURE])
    manifest = json.loads((FIXTURE / "manifest.json").read_text())
    recorded = {error["name"]: error["sqlstate"] for error in manifest.get("errors", [])}
    oracle_manifest.check(FIXTURE, manifest, names=_fixture_files(), rendered=_rendered(),
                          fields=_manifest_body(recorded), capture=capture_sql())
    print(f"{FIXTURE.name}: {len(CASES)} cases ok")


def expected(name: str) -> list[tuple[int, ...]]:
    return [tuple(int(cell) for cell in line.split("\t"))
            for line in (FIXTURE / f"{name}.tsv").read_text().splitlines()]


def register(session, tables: dict[str, pa.Table]) -> dict:
    """`tables` registered in `session`, every WKB column declared."""
    return {name: session.table_from_arrow(
        table, geometry={f.name: "wkb" for f in table.schema if pa.types.is_large_binary(f.type)})
        for name, table in tables.items()}


def bench(repeat: int, reserve_policy: str, out: Path) -> None:
    import cugeo.geometry

    cugeo.geometry.set_device_reserve_policy(reserve_policy)
    started = time.perf_counter()
    tables = inputs()
    record = {"trips": TRIPS, "zones": tables["zone"].num_rows, "repeat": repeat,
              "reserve_policy": reserve_policy,
              "arrow_bytes": {name: table.nbytes for name, table in tables.items()},
              "generate_s": time.perf_counter() - started, "runs": []}
    with cugeo.geometry.Session() as session:
        started = time.perf_counter()
        registered = register(session, tables)
        record["register_s"] = time.perf_counter() - started
        record["device_bytes"] = {name: table.owned_device_bytes for name, table in registered.items()}
        record["first_ms"] = {}
        for name, sql in CASES.items():
            started = time.perf_counter()
            rows = session.sql(sql, tables=registered).rows
            record["first_ms"][name] = (time.perf_counter() - started) * 1e3
            if rows != tuple(expected(name)):
                raise SystemExit(f"{name}: rows differ from the pinned PostGIS rows")
        for round_ in range(repeat):
            for name, sql in CASES.items():
                started = time.perf_counter()
                result = session.sql(sql, tables=registered)
                executed = time.perf_counter()
                rows = result.rows
                record["runs"].append({"round": round_, "case": name, "rows": len(rows),
                                       "sql_ms": (executed - started) * 1e3,
                                       "export_ms": (time.perf_counter() - executed) * 1e3})
    out.write_text(json.dumps(record, indent=1) + "\n")




def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument("--reserve-policy", choices=["release", "retain"], default="release")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    bench(args.repeat, args.reserve_policy, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
