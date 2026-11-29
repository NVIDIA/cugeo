# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the SpatialBench generalization runner's grading and skip handling."""

from __future__ import annotations

import argparse
import contextlib
import csv
import functools
import hashlib
import importlib.util
import io
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


GATE = load(ROOT.parent / "tools/ci_gate.py", "ci_gate")
SPEC = importlib.util.spec_from_file_location("sbg_run", ROOT / "tools/spatialbench_generalization/run.py")
run = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(run)

COLUMNS = ["key", "avg_duration"]
WORKER_ARGS = ("engine", "data", "sql", "out", "tables", "spill", "spill_max", "resource_exit")


def worker_args(cmd: list[str]) -> dict[str, str]:
    """The arguments `reference` passed to REF_WORKER in `cmd`, by name."""
    return dict(zip(WORKER_ARGS, cmd[cmd.index(run.REF_WORKER) + 1:], strict=True))


def patch_reference_roots(test: unittest.TestCase, runner=None) -> Path:
    """Points SEDONA and DATA of `runner` (default: this module's run.py instance) at empty directories for
    `test` and passes its environment check, so no test reads the host's sedona-spatialbench checkout or data;
    returns the directory holding both."""
    runner = runner or run
    directory = tempfile.TemporaryDirectory()
    test.addCleanup(directory.cleanup)
    root = Path(directory.name)
    for name, path in (("SEDONA", root / "sedona"), ("DATA", root / "data")):
        path.mkdir()
        patcher = mock.patch.object(runner, name, path)
        patcher.start()
        test.addCleanup(patcher.stop)
    patcher = mock.patch.object(runner, "check_environment")
    patcher.start()
    test.addCleanup(patcher.stop)
    return root


def started_scope(timeout: int, cmd: list[str], marker: Path) -> list[str]:
    """run.scoped for a test whose subprocess is a stand-in: no scope, and `marker` written as if the command started."""
    os.close(os.open(marker, os.O_CREAT | os.O_WRONLY))
    return cmd


def killed_as(cause: str):
    """run.oom_cause for a test whose scope recorded `cause` for every run a signal ended."""
    return lambda returncode, marker: cause if run.memory_cap.exit_signal(returncode) is not None else None


def case(**overrides) -> dict:
    base = {"ordered": True, "exact": False, "rtol": run.RTOL, "atol": run.ATOL, "columns": None,
            "ties": "none", "tie_columns": None, "tie_atol": 0.0}
    return base | overrides


def failure(**fields) -> dict:
    """An cugeo-geometry-query failure record (crates/execution/README.md#run-sql-from-local-files)."""
    base = {"query_error": 2, "deciding_origin": None, "deciding_code": None,
              "deciding_subject": None, "deciding_source": None, "deciding_payload": None, "kind": "query", "stage": "program_compilation", "layer": "native",
            "refusal_class": "missing_capability", "native_status": 25,
            "native_status_name": "CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE", "sql_code": None, "sqlstate": "0A000",
            "device_memory_exhausted": False, "host_memory_exhausted": False, "message": "refused"}
    return base | fields


def bootstrap_failure() -> dict:
    """The failure record of a bootstrap failure, which no query stage raised."""
    return failure(kind="bootstrap", stage=None, layer=None, refusal_class=None, native_status=None,
                   native_status_name=None, sqlstate=None, message="CUGEO_GEOMETRY_CUDF_LIBRARY is not set")


def conflict_failure() -> dict:
    """The failure record of an image a library loaded first keeps from loading."""
    return bootstrap_failure() | {"refusal_class": "missing_capability", "sqlstate": "0A000",
                                  "message": "native bootstrap refused: librmm.so at /x/librmm.so was loaded"}


def sx_run(directory: Path, name: str, stderr: list[str], exit: int | str) -> dict:
    """run.run_engine's result for a stand-in cugeo-geometry-query that writes the lines `stderr` to standard
    error, then exits with status `exit` or, for a signal name such as "SEGV", kills itself."""
    stub = directory / f"{name}.sh"
    lines = "".join(f"printf '%s\\n' '{line}' >&2\n" for line in stderr)
    end = f"kill -{exit} $$" if isinstance(exit, str) else f"exit {exit}"
    stub.write_text(f"#!/bin/sh\n{lines}{end}\n")
    stub.chmod(0o755)
    test_case = case(id=name, sql="SELECT 1", tables={})
    locks = directory / "gpu-locks"
    locks.mkdir(exist_ok=True)
    env = dict(os.environ, CUGEO_GPU_LOCK_DIR=str(locks))
    env.pop("CUGEO_GPU_HELD", None)
    with mock.patch.object(run, "cap_owner", return_value="container"):
        return run.run_engine(test_case, "sf1", directory / name, 60, str(stub), env, "")


def documented_record() -> dict:
    """The example failure record of crates/execution/README.md, which the Rust record
    test compares cugeo-geometry-query's own record with."""
    readme = (ROOT / "crates/execution/README.md").read_text()
    [record] = run.failure_records("\n".join(l for l in readme.splitlines() if l.startswith("{")))
    return record


def reference(rows: list[tuple[int, float | None]]) -> dict:
    return {"status": "ok", "columns": COLUMNS,
            "rows": [[["int", k], None if d is None else ["duration", d]] for k, d in rows]}


class CompareTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def tsv(self, rows: list[tuple[int, int | None]]) -> str:
        path = Path(self.dir.name) / "ours.tsv"
        null = "\\N"
        body = "".join(f"{k}\t{null if us is None else us}\n" for k, us in rows)
        path.write_text("key\tavg_duration\n" + body)
        return str(path)

    # Reference durations are seconds truncated to ms; ours are exact microseconds.
    REF = [(1, 10.5), (3, 6.261), (2, 6.261), (4, 5.0), (5, None), (6, None)]
    OURS = [(1, 10_500_000), (2, 6_261_905), (3, 6_261_799), (4, 5_000_000), (5, None), (6, None)]

    def test_exact_order_grades_ok(self) -> None:
        ok, detail = run.compare(reference(self.REF[:1] + self.REF[3:]), self.tsv(self.OURS[:1] + self.OURS[3:]),
                                 case(), None)
        self.assertTrue(ok, detail)

    def test_tie_group_permutes_only_within_the_group(self) -> None:
        tied = case(tie_columns=["avg_duration"], tie_atol=0.0005)
        self.assertFalse(run.compare(reference(self.REF), self.tsv(self.OURS), case(), None)[0])
        ok, detail = run.compare(reference(self.REF), self.tsv(self.OURS), tied, None)
        self.assertTrue(ok, detail)
        swapped = [self.OURS[1], self.OURS[0]] + self.OURS[2:]
        self.assertFalse(run.compare(reference(self.REF), self.tsv(swapped), tied, None)[0])

    def test_null_keys_never_tie(self) -> None:
        tied = case(tie_columns=["avg_duration"], tie_atol=0.0005)
        shuffled = self.OURS[:4] + [self.OURS[5], self.OURS[4]]
        self.assertFalse(run.compare(reference(self.REF), self.tsv(shuffled), tied, None)[0])

    def test_cached_nat_is_null(self) -> None:
        ref = reference(self.REF[:1])
        ref["rows"].append([["int", 5], ["datetime", math.nan]])
        ok, detail = run.compare(ref, self.tsv([self.OURS[0], (5, None)]), case(), None)
        self.assertTrue(ok, detail)

    def test_a_repeated_column_name_fails_the_grade(self) -> None:
        """A name lookup (`columns`, `tie_columns`, `buffer`) could pick either of two equal names."""
        ours = self.tsv(self.OURS[:1])
        ok, detail = run.compare(reference(self.REF[:1]) | {"columns": ["key", "key"]}, ours, case(), None)
        self.assertFalse(ok)
        self.assertIn("repeated column names ['key']", detail)
        Path(ours).write_text(Path(ours).read_text().replace("avg_duration", "key", 1))
        ok, detail = run.compare(reference(self.REF[:1]), ours, case(), None)
        self.assertFalse(ok)
        self.assertIn("repeated column names ['key']", detail)

    def compare_mapped(self, ref_columns: list[str], ours_header: str, mapping: list[str]) -> tuple[bool, str]:
        """Grade a one-row result of ones against a reference of ones under `columns = mapping`."""
        ref = {"status": "ok", "columns": ref_columns, "rows": [[["int", 1] for _ in ref_columns]]}
        ours = Path(self.enterContext(tempfile.TemporaryDirectory())) / "ours.tsv"
        ours.write_text(ours_header + "\n" + "\t".join("1" for _ in ours_header.split("\t")) + "\n")
        return run.compare(ref, str(ours), case(columns=mapping), None)

    def test_a_column_mapping_that_repeats_a_name_fails_the_grade(self) -> None:
        ok, detail = self.compare_mapped(["a", "b"], "x\ty", ["a", "a"])
        self.assertFalse(ok)
        self.assertIn("repeats a name", detail)

    def test_a_column_mapping_that_leaves_a_reference_column_unmapped_fails_the_grade(self) -> None:
        ok, detail = self.compare_mapped(["a", "b", "c"], "x\ty", ["a", "b"])
        self.assertFalse(ok)
        self.assertIn("leaves ref columns ['c'] unmapped", detail)
        ok, detail = self.compare_mapped(["a", "b"], "x\ty", ["b", "a"])
        self.assertTrue(ok, detail)


def polygon_wkb(ring: list[tuple[float, float]]) -> str:
    """Little-endian WKB hex, uppercase as cugeo-geometry-query prints it, of the polygon with one open `ring`."""
    closed = ring + ring[:1]
    data = struct.pack("<BIII", 1, 3, 1, len(closed)) + b"".join(struct.pack("<dd", x, y) for x, y in closed)
    return data.hex().upper()


class BufferCompareTests(unittest.TestCase):
    """[compare] buffer (cases/README.md): the Buffer column matches by the BUFFER tolerance of
    backends/cuda/contracts/geometry-functions.md, tau = 2^-46 max(S, |d|) with S the largest ordinate of
    the row's input geometry, never of the output; every other column, the input included, stays exact."""

    INPUT = polygon_wkb([(1, 1), (3, 1), (3, 3), (1, 3)])
    TAU = math.ldexp(3, -46)
    RING = [(0, 0), (4, 0), (4, 4), (0, 4)]
    SPEC = {"column": "buffered", "distance": 0.001, "input": "boundary"}

    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def grade(self, ours: list[tuple], spec: dict | None = None, columns: tuple = ("key", "buffered", "boundary"),
              expected: list[tuple] | None = None) -> tuple[bool, str]:
        expected = expected or [(1, polygon_wkb(self.RING), self.INPUT), (2, None, None)]
        ref = {"status": "ok", "columns": list(columns),
               "rows": [[["int", row[0]]] + [None if v is None else ["string", v] for v in row[1:]]
                        for row in expected]}
        path = Path(self.dir.name) / "ours.tsv"
        path.write_text("\t".join(columns) + "\n" + "".join(
            "\t".join("\\N" if v is None else str(v) for v in row) + "\n" for row in ours))
        return run.compare(ref, str(path), case(ordered=False, exact=True, buffer=spec or self.SPEC), None)

    def moved(self, delta: float) -> str:
        """The expected ring with its corner (4, 4) moved to (4 + delta, 4), at distance delta from the ring."""
        self.assertEqual((4 + delta) - 4, delta)
        return polygon_wkb([(0, 0), (4, 0), (4 + delta, 4), (0, 4)])

    def test_a_vertex_within_tau_of_the_input_scale_matches_and_one_beyond_it_fails(self) -> None:
        # beyond exceeds TAU, 3 2^-46, but not the 4 2^-46 the output's scale would give
        within, beyond = math.ldexp(1.5, -46), math.ldexp(3.5, -46)
        ok, detail = self.grade([(2, None, None), (1, self.moved(within), self.INPUT)])
        self.assertTrue(ok, detail)
        ok, detail = self.grade([(2, None, None), (1, self.moved(beyond), self.INPUT)])
        self.assertFalse(ok)
        self.assertIn("buffered(buffer)", detail)
        ok, detail = self.grade([(2, None, None), (1, self.moved(beyond), self.INPUT)], self.SPEC | {"distance": -8})
        self.assertTrue(ok, detail)  # |d| = 8 > S: tau = 8 2^-46

    def test_bag_rows_pair_by_the_input_not_by_the_buffer_bits(self) -> None:
        # WKB doubles are little-endian: a last-bit difference changes the first hex digits of an ordinate
        other_input = polygon_wkb([(2, 1), (4, 1), (4, 3), (2, 3)])
        other_ring = [(1, 0), (5, 0), (5, 4), (1, 4)]
        ref = {"status": "ok", "columns": ["key", "buffered", "boundary"],
               "rows": [[["int", 1], ["string", polygon_wkb(r)], ["string", s]]
                        for r, s in ((self.RING, self.INPUT), (other_ring, other_input))]}
        nudged = math.nextafter(0.0, 1.0)
        path = Path(self.dir.name) / "ours.tsv"
        path.write_text("key\tbuffered\tboundary\n" + "".join(
            f"1\t{polygon_wkb(r)}\t{s}\n"
            for r, s in (([(nudged, 0)] + self.RING[1:], self.INPUT), (other_ring, other_input))))
        self.assertLess(polygon_wkb(other_ring), polygon_wkb([(nudged, 0)] + self.RING[1:]))
        self.assertLess(polygon_wkb(self.RING), polygon_wkb(other_ring))
        ok, detail = run.compare(ref, str(path), case(ordered=False, exact=True, buffer=self.SPEC), None)
        self.assertTrue(ok, detail)

    def test_the_input_key_and_null_stay_exact(self) -> None:
        self.assertTrue(self.grade([(1, polygon_wkb(self.RING), self.INPUT), (2, None, None)])[0])
        moved_input = polygon_wkb([(1, 1), (3, 1), (3 + 0.5 * self.TAU, 3), (1, 3)])
        for ours in ([(1, polygon_wkb(self.RING), moved_input), (2, None, None)],
                     [(3, polygon_wkb(self.RING), self.INPUT), (2, None, None)],
                     [(1, None, self.INPUT), (2, None, None)],
                     [(1, polygon_wkb(self.RING), self.INPUT), (2, polygon_wkb(self.RING), None)],
                     [(1, polygon_wkb(self.RING)[:-2], self.INPUT), (2, None, None)],
                     [(1, polygon_wkb(self.RING), self.INPUT)]):
            with self.subTest(ours=ours):
                self.assertFalse(self.grade(ours)[0])

    def test_buffer_columns_must_be_reference_columns(self) -> None:
        ok, detail = self.grade([(1, polygon_wkb(self.RING), self.INPUT), (2, None, None)],
                                self.SPEC | {"input": "geom"})
        self.assertFalse(ok)
        self.assertIn("[compare] buffer", detail)

    def test_no_exact_column_turns_tolerant(self) -> None:
        moved_input = polygon_wkb([(1, 1), (3, 1), (3 + 0.5 * self.TAU, 3), (1, 3)])
        # The input named as the Buffer column too.
        ok, detail = self.grade([(1, polygon_wkb(self.RING), moved_input), (2, None, None)],
                                self.SPEC | {"column": "boundary"})
        self.assertFalse(ok)
        self.assertIn("[compare] buffer", detail)
        # A name the reference repeats: its first column, an exact copy of the input, precedes the Buffer.
        columns = ("key", "buffered", "boundary", "buffered")
        expected = [(1, self.INPUT, self.INPUT, polygon_wkb(self.RING))]
        self.assertFalse(self.grade([(1, moved_input, self.INPUT, polygon_wkb(self.RING))], self.SPEC, columns,
                                    expected)[0])

    def test_a_column_mapping_neither_hides_a_repeated_name_nor_names_the_buffer_twice(self) -> None:
        moved_input = polygon_wkb([(1, 1), (3, 1), (3 + 0.5 * self.TAU, 3), (1, 3)])
        # The reference repeats "buffered", an exact copy of the input first; the mapping picks one of them.
        ref = {"status": "ok", "columns": ["key", "buffered", "boundary", "buffered"],
               "rows": [[["int", 1], ["string", self.INPUT], ["string", self.INPUT],
                         ["string", polygon_wkb(self.RING)]]]}
        path = Path(self.dir.name) / "ours.tsv"
        path.write_text(f"key\tbuffered\tboundary\n1\t{moved_input}\t{self.INPUT}\n")
        mapped = case(ordered=False, exact=True, buffer=self.SPEC, columns=["key", "buffered", "boundary"])
        ok, detail = run.compare(ref, str(path), mapped, None)
        self.assertFalse(ok)
        self.assertIn("repeated column names ['buffered']", detail)
        # A column mapping that names the one Buffer column twice.
        ref = {"status": "ok", "columns": ["key", "buffered", "boundary"],
               "rows": [[["int", 1], ["string", polygon_wkb(self.RING)], ["string", self.INPUT]]]}
        path.write_text("key\tbuffered\tboundary\tcopy\n"
                        f"1\t{self.moved(math.ldexp(1.5, -46))}\t{self.INPUT}\t{polygon_wkb(self.RING)}\n")
        ok, detail = run.compare(ref, str(path), mapped | {"columns": ["key", "buffered", "boundary", "buffered"]},
                                 None)
        self.assertFalse(ok)
        self.assertIn("repeats a name", detail)


class PgTypesTests(unittest.TestCase):
    """[compare] pg_types: the published result schema must carry PostgreSQL's result types."""

    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        base = Path(self.dir.name)
        (base / "ours.tsv").write_text("key\ttotal\n1\t7\n")
        self.engine = {"tsv": str(base / "ours.tsv"), "err": str(base / "ours.err")}
        self.ref = {"status": "ok", "columns": ["key", "total"], "rows": [[["int", 1], ["int", 7]]]}
        self.sql = "SELECT key, SUM(v) AS total FROM t GROUP BY key ORDER BY key"

    def published(self, *types: str) -> None:
        columns = [{"name": f"c{i}", "type": t} for i, t in enumerate(types)]
        Path(self.engine["err"]).write_text(
            '{"cugeo_geometry_cudf_query_profile":1,"stage":"select"}\n'
            + run.json.dumps({"cugeo_geometry_cudf_query_profile": 1, "stage": "result_schema", "columns": columns},
                             separators=(",", ":")) + "\n")

    def test_matching_types_grade_ok(self) -> None:
        self.published("bigint", "numeric")
        status, detail = run.grade(self.ref, self.engine, case(sql=self.sql, pg_types=["bigint", "numeric"]))
        self.assertEqual(status, "ok", detail)
        self.assertIn("types ['bigint', 'numeric']", detail)

    def test_equal_values_with_a_wrong_type_are_wrong(self) -> None:
        self.published("bigint", "bigint")  # SUM(int8) must publish numeric
        status, detail = run.grade(self.ref, self.engine, case(sql=self.sql, pg_types=["bigint", "numeric"]))
        self.assertEqual(status, "wrong")
        self.assertIn("result types", detail)

    def test_missing_schema_line_is_unchecked(self) -> None:
        Path(self.engine["err"]).write_text("")
        status, detail = run.grade(self.ref, self.engine, case(sql=self.sql, pg_types=["bigint", "numeric"]))
        self.assertEqual(status, "unchecked")
        self.assertIn(run.TYPES_UNCHECKED, detail)

    def test_missing_schema_line_with_wrong_values_is_wrong(self) -> None:
        Path(self.engine["err"]).write_text("")
        Path(self.engine["tsv"]).write_text("key\ttotal\n1\t8\n")
        status, _ = run.grade(self.ref, self.engine, case(sql=self.sql, pg_types=["bigint", "numeric"]))
        self.assertEqual(status, "wrong")

    def test_an_unpublished_schema_takes_the_types_err_schema(self) -> None:
        Path(self.engine["err"]).write_text("")
        profiled = Path(self.dir.name) / "profiled.err"
        for types, expected in ((["bigint", "numeric"], "ok"), (["bigint", "bigint"], "wrong")):
            with self.subTest(types=types):
                profiled.write_text(run.json.dumps({"cugeo_geometry_cudf_query_profile": 1, "stage": "result_schema",
                                                    "columns": [{"name": "c", "type": t} for t in types]},
                                                   separators=(",", ":")) + "\n")
                status, detail = run.grade(self.ref, self.engine, case(sql=self.sql, pg_types=["bigint", "numeric"]),
                                           schema_err=str(profiled))
                self.assertEqual(status, expected, detail)

    def test_cases_without_pg_types_skip_the_check(self) -> None:
        Path(self.engine["err"]).write_text("")
        status, detail = run.grade(self.ref, self.engine, case(sql=self.sql, pg_types=None))
        self.assertEqual(status, "ok", detail)

    def test_an_unchecked_row_fails_the_gate(self) -> None:
        self.assertEqual(run.gate_failure({"outcome": "unchecked", "scale": "sf1"}, None), "unchecked")

    def test_schema_column_types_map_to_postgresql(self) -> None:
        def column(kind: str, **detail) -> dict:
            return {"data": {"kind": kind, **({"detail": detail} if detail else {})}, "nullable": False}
        def identity(name):
            return {"schema": "pg_catalog", "name": name}
        for value, name, expected in [
            (column("Int64"), "int8", '"pg_catalog"."int8"'),
            (column("Decimal", precision=15, scale=5), "numeric", '"pg_catalog"."numeric"(15,5)'),
            (column("Timestamp", unit="millisecond"), "timestamp", '"pg_catalog"."timestamp"(3)'),
            (column("Timestamp", unit="microsecond"), "timestamp", '"pg_catalog"."timestamp"(6)'),
            (column("Binary"), "bytea", '"pg_catalog"."bytea"'),
            (column("Text"), "text", '"pg_catalog"."text"'),
            (column("Text"), "varchar", '"pg_catalog"."varchar"'),
        ]:
            self.assertEqual(run.pg_column_type(value, identity(name)), expected)
        with self.assertRaises(KeyError):
            run.pg_column_type(column("Text"), {})


# Tier: every merge (CPU only; a stand-in replaces run_engine and the reference engines).
class DifferentialFixture(unittest.TestCase):
    """A case table, a stand-in cugeo-geometry-query per route and a stand-in reference, for run --route and
    report --differential over real meta files."""

    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        root = Path(self.dir.name)
        self.cases_dir, self.out = root / "cases", root / "out"
        self.pins = root / "pins.tsv"
        for name, value in (("CASES", self.cases_dir), ("DIFFERENTIAL_PINS", self.pins)):
            patcher = mock.patch.object(run, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        # case id -> reference rows; (case id, route) -> what the stand-in cugeo-geometry-query returns.
        self.refs: dict[str, list[list]] = {}
        self.engines: dict[tuple[str, str], dict] = {}
        self.calls: list[tuple[str, tuple[str, ...]]] = []
        self.timeouts: dict[tuple[str, str], int] = {}
        self.strategy_switch: dict[tuple[str, str], str | None] = {}
        self.allow_run: list[bool] = []

    def add_case(self, cid: str, parent: str = "none", run_table: str = "", rows: list[list] | None = None,
                 fused: list[str] | None = None, generic: dict | None = None,
                 admission: str = 'outcome = "admit"', demand: list[str] | None = None) -> None:
        """A case whose reference and default route return `rows` ([[1, 10]] by default), the default route
        selecting `fused` and choosing DEFAULT for its first stage, then the strategies `demand` that read demand
        terms; its generic route returns `generic` overrides of the same."""
        d = self.cases_dir / "fam" / cid
        d.mkdir(parents=True)
        (d / "query.sql").write_text("SELECT k, n FROM t ORDER BY k\n")
        (d / "case.toml").write_text(f'parent = "{parent}"\nclass = "novel"\n\n[admission]\n{admission}\n\n'
                                     f'[compare]\noracle = "duckdb"\norder = "ordered"\n{run_table}')
        rows = [[1, 10]] if rows is None else rows
        self.refs[cid] = rows
        default = {"rows": rows, "fused": fused or [], "strategies": ["DEFAULT", *(demand or [])],
                   "types": ["bigint", "bigint"], "rc": 0, "failure": None}
        self.engines[(cid, "default")] = default
        self.engines[(cid, "generic")] = default | {"fused": [], "strategies": ["DEFAULT"]} | (generic or {})

    def engine(self, case, scale, out, timeout, sx, env, attempt, sx_args=(), guard=None) -> dict:
        route = "generic" if "--force-generic" in sx_args else "default"
        self.calls.append((case["id"], tuple(sx_args)))
        self.timeouts[(case["id"], route)] = timeout
        self.strategy_switch[(case["id"], route)] = env.get("CUGEO_GEOMETRY_CUDF_STRATEGIES")
        spec = self.engines[(case["id"], route)]
        base = out / "runs" / scale / f"{case['id']}{attempt}"
        base.parent.mkdir(parents=True, exist_ok=True)
        Path(f"{base}.tsv").write_text("k\tn\n" + "".join(f"{k}\t{n}\n" for k, n in spec["rows"]))
        implementations = [route] + ["SPATIAL_JOIN"] * (len(spec["strategies"] or [None]) - 1)
        select = {"cugeo_geometry_cudf_query_profile": 1, "stage": "select",
                  "selection": "stage:" + ",".join(implementations)}
        if spec["fused"] is not None:
            select["fused"] = spec["fused"]
        lines = [json.dumps(select, separators=(",", ":"))]
        if spec["strategies"] is not None:
            stages = [{"stage": i, "implementation": implementations[i], "strategy": name,
                       "reads_demand": name != "DEFAULT"} for i, name in enumerate(spec["strategies"])]
            lines.append(json.dumps({"cugeo_geometry_cudf_query_profile": 1, "stage": "strategies", "stages": stages},
                                    separators=(",", ":")))
        if spec["types"] is not None:
            lines.append(json.dumps({"cugeo_geometry_cudf_query_profile": 1, "stage": "result_schema",
                                     "columns": [{"type": t} for t in spec["types"]]}, separators=(",", ":")))
        if spec["failure"] is not None:
            lines.append(json.dumps(spec["failure"]))
        Path(f"{base}.err").write_text("\n".join(lines) + "\n")
        return {"cmd": [], "rc": spec["rc"], "oom": None, "wall_ms": 1.0, "e2e_ms": 1.0, "failure": spec["failure"],
                "error": spec["failure"]["message"] if spec["failure"] else "", "tsv": f"{base}.tsv",
                "err": f"{base}.err"}

    def reference(self, case, scale, refs, timeout, allow_run, sql=None, stem=None) -> dict:
        self.allow_run.append(allow_run)
        if stem is not None:
            return {"status": "ref-unavailable", "detail": "no larger reference"}
        return {"status": "ok", "engine": "duckdb", "elapsed_s": 0.1, "columns": ["k", "n"],
                "rows": [[["int", k], ["int", n]] for k, n in self.refs[case["id"]]]}

    def route_run(self, route: str, tier: str = "merge", cases: list[str] | None = None, scale: str = "sf1",
                  sx_arg: tuple[str, ...] = ()) -> str:
        args = argparse.Namespace(out=str(self.out), refs=None, bin_dir=None, cases=cases, scale=[scale],
                                  rerun=False, include_skipped=False, no_ref=False, ref_timeout=1, timeout=60,
                                  sx_arg=list(sx_arg), route=route, tier=tier)
        stdout = io.StringIO()
        with mock.patch.dict(os.environ, {"CUGEO_GEOMETRY_CUDF_LIBRARY": "/nonexistent"}), \
                mock.patch.object(run, "run_engine", side_effect=self.engine), \
                mock.patch.object(run, "reference", side_effect=self.reference), \
                contextlib.redirect_stdout(stdout):
            run.cmd_run(args)
        return stdout.getvalue()

    def report(self, tier: str = "merge", update_pins: bool = False) -> tuple[int, dict[str, dict], str]:
        """report --gate --differential: (failures, differential rows by case id, stdout)."""
        args = argparse.Namespace(out=str(self.out), scale=["sf1"], cases=None, output=None, gate=True, differential=True,
                                  update_pins=update_pins, tier=tier)
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            try:
                failures = run.cmd_report(args)
            except SystemExit as exit_:
                failures = exit_.code
        lines = (self.out / "differential.tsv").read_text().splitlines()
        rows = [dict(zip(run.DIFFERENTIAL_COLUMNS, line.split("\t"))) for line in lines[1:]]
        return failures, {r["case_id"]: r for r in rows}, stdout.getvalue()

    def gate(self, tier: str = "merge") -> tuple[int, dict[str, dict], str]:
        """Both routes, then the graded report; the first gate that passes pins its buckets."""
        self.route_run("default", tier)
        self.route_run("generic", tier)
        if not self.pins.exists():
            self.report(tier, update_pins=True)
        return self.report(tier)


class BufferSpecTests(DifferentialFixture):
    """A [compare] buffer spec that does not name a WKB column, a finite distance and another column, the input, or
    that comes with final-row ties, refuses the case table."""

    def test_a_malformed_buffer_spec_is_refused(self) -> None:
        good = 'buffer = { column = "b", distance = 0.5, input = "g" }\n'
        self.add_case("c", run_table=good)
        self.assertEqual(run.load_cases(None)[0]["buffer"], {"column": "b", "distance": 0.5, "input": "g"})
        for table in ('buffer = { column = "b", distance = 0.5 }\n',
                      'buffer = { column = "g", distance = 0.5, input = "g" }\n',
                      'buffer = { column = "b", distance = 0.5, input = "g", extra = 1 }\n',
                      'buffer = { column = "b", distance = "0.5", input = "g" }\n',
                      'buffer = { column = "b", distance = nan, input = "g" }\n',
                      'buffer = { column = 1, distance = 0.5, input = "g" }\n',
                      'buffer = "b"\n',
                      'ties = "final-row"\n' + good):
            with self.subTest(table=table):
                shutil.rmtree(self.cases_dir, ignore_errors=True)
                self.add_case("c", run_table=table)
                with self.assertRaisesRegex(SystemExit, r"\[compare\] buffer"):
                    run.load_cases(None)


class GenericRouteTests(DifferentialFixture):
    """run --route generic and report --differential: the generic route graded against the reference."""

    def test_the_generic_route_runs_only_where_the_default_route_fused(self) -> None:
        self.add_case("fused", fused=["GROUPED_HULL_AREA_TOP_K"])
        self.add_case("plain")
        failures, rows, out = self.gate()
        self.assertEqual(failures, 0, out)
        generic = [cid for cid, args in self.calls if "--force-generic" in args]
        self.assertEqual(generic, ["fused"])
        self.assertEqual(rows["fused"]["status"], "fused-compared")
        self.assertEqual(rows["plain"]["status"], "same-plan")
        self.assertEqual(run.read_pins(), {("sf1", "fused"): "fused-compared", ("sf1", "plain"): "same-plan"})
        self.assertEqual({k: rows["fused"][k] for k in ("default_selection", "generic_selection", "rows",
                                                        "default_e2e_ms", "generic_e2e_ms")},
                         {"default_selection": "stage:default", "generic_selection": "stage:generic",
                          "rows": "1", "default_e2e_ms": "1.0", "generic_e2e_ms": "1.0"})
        self.assertEqual((rows["plain"]["default_selection"], rows["plain"]["generic_selection"]),
                         ("stage:default", ""))

    def test_the_generic_route_is_graded_against_the_reference_not_the_default_route(self) -> None:
        # Both routes agree with each other and are wrong: the reference fails both.
        self.add_case("both-wrong", fused=["REGION_PAIR_AREAS"], rows=[[1, 11]])
        self.refs["both-wrong"] = [[1, 10]]
        # The default route is right and the generic route is wrong.
        self.add_case("generic-wrong", fused=["REGION_PAIR_AREAS"], generic={"rows": [[1, 12]]})
        self.route_run("default")
        self.route_run("generic")
        failures, rows, out = self.report()
        self.assertEqual(rows["both-wrong"]["status"], "FAIL", out)
        self.assertIn("generic route outcome wrong", rows["both-wrong"]["detail"])
        self.assertIn("FAIL sf1 both-wrong (wrong)", out)
        self.assertEqual(rows["generic-wrong"]["status"], "FAIL")
        self.assertIn("generic route outcome wrong", rows["generic-wrong"]["detail"])
        self.assertNotIn("FAIL sf1 generic-wrong (wrong)", out)
        self.assertEqual(failures, 3, out)

    def test_a_generic_run_that_selects_a_fused_implementation_fails(self) -> None:
        self.add_case("c", fused=["GROUPED_HULL_AREA_TOP_K"], generic={"fused": ["GROUPED_HULL_AREA_TOP_K"]})
        failures, rows, _ = self.gate()
        self.assertEqual(rows["c"]["status"], "FAIL")
        self.assertIn("--force-generic selected a fused implementation", rows["c"]["detail"])

    def test_a_strategy_other_than_default_is_graded_against_default(self) -> None:
        """consumer-demand-adr.md: the differential grades every strategy against DEFAULT on the same case."""
        self.add_case("strategy", generic={"strategies": ["DEFAULT"]})
        self.engines[("strategy", "default")]["strategies"] = ["HULL_MEMBERS", "DEFAULT"]
        self.add_case("plain")
        failures, rows, out = self.gate()
        self.assertEqual(failures, 0, out)
        self.assertEqual([cid for cid, args in self.calls if "--force-generic" in args], ["strategy"])
        self.assertEqual(self.strategy_switch[("strategy", "generic")], "default")
        self.assertIsNone(self.strategy_switch[("strategy", "default")])
        self.assertEqual((rows["strategy"]["status"], rows["plain"]["status"]), ("fused-compared", "same-plan"))

    def test_a_strategy_case_fails_on_a_wrong_missing_or_non_default_generic_run(self) -> None:
        self.add_case("wrong", generic={"rows": [[1, 12]]})
        self.add_case("missing")
        self.add_case("not-default", generic={"strategies": ["HULL_MEMBERS"]})
        self.add_case("unpublished", generic={"strategies": None})
        for cid in ("wrong", "missing", "not-default", "unpublished"):
            self.engines[(cid, "default")]["strategies"] = ["HULL_MEMBERS"]
        self.route_run("default")
        self.route_run("generic", cases=["wrong", "not-default", "unpublished"])
        failures, rows, out = self.report()
        self.assertEqual({cid: rows[cid]["status"] for cid in rows}, dict.fromkeys(rows, "FAIL"), out)
        self.assertIn("generic route outcome wrong", rows["wrong"]["detail"])
        self.assertEqual(rows["missing"]["detail"], "the generic route did not run")
        self.assertEqual(rows["not-default"]["detail"], "the generic run chose HULL_MEMBERS, not DEFAULT")
        self.assertEqual(rows["unpublished"]["detail"], "the generic run published no strategies event")
        self.assertEqual(failures, 4, out)

    def test_strategies_are_read_among_other_stderr_lines_and_a_malformed_record_publishes_none(self) -> None:
        err = Path(self.dir.name) / "run.err"
        records = [
            "warning: not JSON",
            "{not json",
            '{"cugeo_geometry_cudf_query_profile":1,"stage":"strategies","stages":[{"stage":0,"strategy":"DEFAULT"},'
            '{"stage":1,"strategy":"HULL_MEMBERS"}]}',
            '{"cugeo_geometry_cudf_query_profile":2,"stage":"strategies","stages":[{"stage":0,"strategy":"OTHER"}]}',
        ]
        err.write_text("\n".join(records) + "\n")
        self.assertEqual(run.strategies(str(err)), ["HULL_MEMBERS"])
        for broken in ('{"cugeo_geometry_cudf_query_profile":1,"stage":"strategies","stages":[{"stage":0,"str',
                       '{"cugeo_geometry_cudf_query_profile":1,"stage":"strategies","stages":[{"stage":0}]}'):
            with self.subTest(broken=broken):
                err.write_text("\n".join([*records, broken]) + "\n")
                self.assertIsNone(run.strategies(str(err)))
        err.write_text("{not json\n")
        self.assertIsNone(run.strategies(str(err)))

    def test_a_default_run_without_its_strategies_fails_and_runs_no_generic_route(self) -> None:
        self.add_case("c")
        self.engines[("c", "default")]["strategies"] = None
        self.route_run("default")
        self.route_run("generic")
        failures, rows, _ = self.report()
        self.assertFalse(any("--force-generic" in args for _, args in self.calls))
        self.assertEqual((failures, rows["c"]["status"], rows["c"]["detail"]),
                         (1, "FAIL", "the default run published no strategies event"))

    def test_a_missing_refused_or_crashed_generic_run_fails(self) -> None:
        self.add_case("missing", fused=["GROUPED_HULL_AREA_TOP_K"])
        self.add_case("refused", fused=["GROUPED_HULL_AREA_TOP_K"], generic={"rc": 5, "failure": failure()})
        self.add_case("crashed", fused=["GROUPED_HULL_AREA_TOP_K"], generic={"rc": 101})
        self.route_run("default")
        self.route_run("generic", cases=["refused", "crashed"])
        failures, rows, out = self.report()
        self.assertEqual(failures, 3, out)
        self.assertIn("the generic route did not run", rows["missing"]["detail"])
        self.assertIn("generic route outcome rejected", rows["refused"]["detail"])
        self.assertIn("generic route outcome crash", rows["crashed"]["detail"])

    def test_published_types_must_match_and_be_published(self) -> None:
        self.add_case("other", fused=["GROUPED_HULL_AREA_TOP_K"], generic={"types": ["bigint", "numeric"]})
        self.add_case("none", fused=["GROUPED_HULL_AREA_TOP_K"], generic={"types": None})
        _, rows, _ = self.gate()
        self.assertIn("published types default ['bigint', 'bigint'] vs generic ['bigint', 'numeric']",
                      rows["other"]["detail"])
        self.assertIn("no result_schema line published by the generic run", rows["none"]["detail"])

    def test_a_default_run_without_its_fused_list_fails_and_runs_no_generic_route(self) -> None:
        self.add_case("c", fused=None)
        self.engines[("c", "default")]["fused"] = None
        self.route_run("default")
        self.route_run("generic")
        failures, rows, _ = self.report()
        self.assertFalse(any("--force-generic" in args for _, args in self.calls))
        self.assertEqual((failures, rows["c"]["status"]), (1, "FAIL"))
        self.assertIn("no select event with its fused implementations", rows["c"]["detail"])

    def test_a_strategy_that_reads_demand_is_graded_against_the_generic_route(self) -> None:
        self.add_case("demand", demand=["POINT_METRIC_SCAN"])
        self.add_case("plain")
        failures, rows, out = self.gate()
        self.assertEqual(failures, 0, out)
        self.assertEqual((rows["demand"]["status"], rows["plain"]["status"]), ("fused-compared", "same-plan"))
        self.assertIn(("demand", ("--force-generic",)), self.calls)
        self.assertNotIn(("plain", ("--force-generic",)), self.calls)

    def test_a_generic_run_that_reads_demand_fails(self) -> None:
        self.add_case("c", demand=["POINT_METRIC_SCAN"], generic={"strategies": ["DEFAULT", "POINT_METRIC_SCAN"]})
        _, rows, _ = self.gate()
        self.assertEqual(rows["c"]["status"], "FAIL")
        self.assertIn("the generic run chose POINT_METRIC_SCAN, not DEFAULT", rows["c"]["detail"])

    def test_a_region_reduction_record_without_its_demand_flag_fails_closed(self) -> None:
        err = Path(self.dir.name) / "run.err"
        case = {"skip": {}, "generic_tier": "merge"}

        def meta(stage: dict) -> dict:
            events = [{"cugeo_geometry_cudf_query_profile": 1, "stage": "select", "selection": "stage:READ,SPATIAL_JOIN",
                       "fused": []},
                      {"cugeo_geometry_cudf_query_profile": 1, "stage": "strategies",
                       "stages": [{"stage": 0, "implementation": "READ", "demands": [], "strategy": "DEFAULT",
                                   "reads_demand": False},
                                  {"stage": 1, "implementation": "SPATIAL_JOIN", "strategy": "REGION_REDUCTION"} | stage]}]
            err.write_text("".join(json.dumps(event) + "\n" for event in events))
            return {"status": "ok", "engine": {"rc": 0}, "plans": run.plans(str(err)),
                    "strategies": run.strategies(str(err))}

        for stage in ({}, {"demands": []}, {"demands": False}, {"demands": ["REDUCE"]}):
            with self.subTest(stage=stage):
                record = meta(stage)
                self.assertEqual(run.generic_need(case, "sf1", record, "merge"),
                                 ("FAIL", "the default run published no complete strategies record for a stage plan"))
                self.assertEqual(run.generic_problem(record, record),
                                 "the generic run published no complete strategies record for a stage plan")
        for demands in (None, [], False, ["REDUCE"]):
            with self.subTest(demands=demands):
                record = meta({"reads_demand": True} | ({} if demands is None else {"demands": demands}))
                self.assertEqual(run.generic_need(case, "sf1", record, "merge"), ("run", ""))
                self.assertEqual(run.generic_problem(record, record),
                                 "the generic run chose REGION_REDUCTION, not DEFAULT")

    def test_a_default_stage_run_without_its_strategies_fails_and_runs_no_generic_route(self) -> None:
        self.add_case("c")
        self.engines[("c", "default")]["strategies"] = None
        self.route_run("default")
        self.route_run("generic")
        failures, rows, _ = self.report()
        self.assertFalse(any("--force-generic" in args for _, args in self.calls))
        self.assertEqual((failures, rows["c"]["status"]), (1, "FAIL"))
        self.assertIn("the default run published no strategies event", rows["c"]["detail"])

    def test_a_generic_stage_run_without_its_strategies_fails(self) -> None:
        self.add_case("c", demand=["POINT_METRIC_SCAN"], generic={"strategies": None})
        failures, rows, _ = self.gate()
        self.assertEqual(rows["c"]["status"], "FAIL")
        self.assertNotEqual(failures, 0)
        self.assertIn("the generic run published no strategies event", rows["c"]["detail"])

    def test_a_malformed_strategies_record_fails_either_route(self) -> None:
        malformed = ([], [{}], [{"stage": 0, "implementation": "FILTER", "strategy": "POINT_METRIC_SCAN"}],
                     [{"stage": 0, "implementation": "FILTER", "strategy": "POINT_METRIC_SCAN", "reads_demand": "true"}],
                     [{"stage": 1, "implementation": "FILTER", "strategy": "DEFAULT", "reads_demand": False}],
                     [{"stage": 0, "implementation": "FILTER", "reads_demand": False}], "stages")
        err = Path(self.dir.name) / "run.err"
        for stages in malformed:
            with self.subTest(stages=stages):
                events = [{"cugeo_geometry_cudf_query_profile": 1, "stage": "select", "selection": "stage:FILTER", "fused": []},
                          {"cugeo_geometry_cudf_query_profile": 1, "stage": "strategies", "stages": stages}]
                err.write_text("".join(json.dumps(event) + "\n" for event in events))
                meta = {"status": "ok", "engine": {"rc": 0}, "plans": run.plans(str(err)),
                        "strategies": run.strategies(str(err))}
                missing = "no strategies event" if meta["strategies"] is None else \
                    "no complete strategies record for a stage plan"
                need, detail = run.generic_need({"skip": {}, "generic_tier": "merge"}, "sf1", meta, "merge")
                self.assertEqual((need, detail), ("FAIL", f"the default run published {missing}"))
                self.assertEqual(run.generic_problem(meta, meta), f"the generic run published {missing}")

    def test_a_strategies_record_that_does_not_cover_its_plan_fails_either_route(self) -> None:
        err = Path(self.dir.name) / "run.err"
        selection = "stage:READ,READ,SPATIAL_JOIN,AGGREGATE,RESULT"
        planned = selection.removeprefix("stage:").split(",")
        whole = [{"stage": i, "implementation": name, "strategy": "DEFAULT", "reads_demand": False}
                 for i, name in enumerate(planned)]
        swapped = [dict(stage) for stage in whole]
        swapped[2]["implementation"] = "EQUI_JOIN"
        extra = whole + [{"stage": 5, "implementation": "RESULT", "strategy": "DEFAULT", "reads_demand": False}]
        for name, stages in (("prefix", whole[:1]), ("missing", whole[:4]), ("extra", extra),
                             ("another plan", swapped)):
            with self.subTest(record=name):
                events = [{"cugeo_geometry_cudf_query_profile": 1, "stage": "select", "selection": selection, "fused": []},
                          {"cugeo_geometry_cudf_query_profile": 1, "stage": "strategies", "stages": stages}]
                err.write_text("".join(json.dumps(event) + "\n" for event in events))
                meta = {"status": "ok", "engine": {"rc": 0}, "plans": run.plans(str(err)),
                        "strategies": run.strategies(str(err))}
                self.assertEqual(run.generic_need({"skip": {}, "generic_tier": "merge"}, "sf1", meta, "merge"),
                                 ("FAIL", "the default run published no complete strategies record for a stage plan"))
                self.assertEqual(run.generic_problem(meta, meta),
                                 "the generic run published no complete strategies record for a stage plan")
        events = [{"cugeo_geometry_cudf_query_profile": 1, "stage": "select", "selection": selection, "fused": []},
                  {"cugeo_geometry_cudf_query_profile": 1, "stage": "strategies", "stages": whole}]
        err.write_text("".join(json.dumps(event) + "\n" for event in events))
        meta = {"status": "ok", "engine": {"rc": 0}, "plans": run.plans(str(err)),
                        "strategies": run.strategies(str(err))}
        self.assertEqual(run.generic_need({"skip": {}, "generic_tier": "merge"}, "sf1", meta, "merge"),
                         ("same-plan", ""))
        self.assertEqual(meta["plans"][0]["demand"], [])

    def test_conflicting_strategies_records_of_one_plan_fail(self) -> None:
        err = Path(self.dir.name) / "run.err"
        select = {"cugeo_geometry_cudf_query_profile": 1, "stage": "select", "selection": "stage:FILTER", "fused": []}
        record = {"cugeo_geometry_cudf_query_profile": 1, "stage": "strategies",
                  "stages": [{"stage": 0, "implementation": "FILTER", "strategy": "DEFAULT", "reads_demand": False}]}
        other = record | {"stages": [{"stage": 0, "implementation": "FILTER", "strategy": "POINT_METRIC_SCAN",
                                      "reads_demand": True}]}
        for events, demand in (([select, record, record], []), ([select, record, other], None)):
            with self.subTest(demand=demand):
                err.write_text("".join(json.dumps(event) + "\n" for event in events))
                self.assertEqual(run.plans(str(err))[0]["demand"], demand)

    def test_a_default_route_that_fused_in_any_plan_runs_the_generic_route(self) -> None:
        self.add_case("c")
        self.route_run("default")
        meta_path = self.out / "runs" / "sf1" / "c.meta.json"
        meta = json.loads(meta_path.read_text())
        meta["plans"] = [{"selection": "stage:first", "fused": ["REGION_PAIR_AREAS"], "demand": []},
                         {"selection": "stage:replanned", "fused": [], "demand": []}]
        meta_path.write_text(json.dumps(meta))
        self.route_run("generic")
        self.assertEqual([cid for cid, args in self.calls if "--force-generic" in args], ["c"])
        _, rows, out = self.report()
        self.assertEqual((rows["c"]["status"], rows["c"]["default_selection"]),
                         ("fused-compared", "stage:replanned"), out)

    def test_a_later_tier_defers_the_generic_route_and_keeps_its_pin(self) -> None:
        self.add_case("slow", fused=["GROUPED_HULL_AREA_TOP_K"], run_table='\n[run]\ngeneric_tier = "nightly"\n')
        self.route_run("default", "nightly")
        self.route_run("generic", "nightly")
        self.assertEqual(self.report("nightly", update_pins=True)[0], 0)
        self.assertEqual(run.read_pins(), {("sf1", "slow"): "fused-compared"})
        self.calls.clear()
        self.out = Path(self.dir.name) / "merge"
        failures, rows, out = self.gate("merge")
        self.assertEqual(failures, 0, out)
        self.assertEqual(rows["slow"]["status"], "fused-deferred")
        self.assertFalse(any("--force-generic" in args for _, args in self.calls))

    def test_an_unknown_generic_tier_is_refused(self) -> None:
        self.add_case("c", run_table='\n[run]\ngeneric_tier = "weekly"\n')
        with self.assertRaises(ValueError):
            run.load_cases(None)

    def test_compare_regrades_the_generic_route(self) -> None:
        self.add_case("c", fused=["GROUPED_HULL_AREA_TOP_K"], generic={"rows": [[1, 12]]})
        self.route_run("default")
        self.route_run("generic")
        meta_path = self.out / "generic" / "runs" / "sf1" / "c.meta.json"
        self.assertEqual(json.loads(meta_path.read_text())["status"], "wrong")
        self.refs["c"] = [[1, 12]]
        with mock.patch.object(run, "reference", side_effect=self.reference), \
                contextlib.redirect_stdout(io.StringIO()):
            run.cmd_compare(argparse.Namespace(out=str(self.out), refs=None, scale=["sf1"], cases=None,
                                               ref_timeout=1))
        self.assertEqual(json.loads(meta_path.read_text())["status"], "ok")

    def test_a_failed_default_route_fails_and_runs_no_generic_route(self) -> None:
        self.add_case("crashed", fused=["GROUPED_HULL_AREA_TOP_K"])
        self.engines[("crashed", "default")]["rc"] = -11
        self.add_case("refused", fused=["GROUPED_HULL_AREA_TOP_K"])
        self.engines[("refused", "default")] |= {"rc": 5, "failure": failure()}
        self.route_run("default")
        self.route_run("generic")
        failures, rows, out = self.report()
        self.assertFalse(any("--force-generic" in args for _, args in self.calls))
        for cid in ("crashed", "refused"):
            self.assertEqual(rows[cid]["status"], "FAIL", out)
            self.assertIn("the default route did not return rows", rows[cid]["detail"])

    def test_a_generic_run_without_its_fused_list_fails(self) -> None:
        self.add_case("c", fused=["GROUPED_HULL_AREA_TOP_K"], generic={"fused": None})
        _, rows, _ = self.gate()
        self.assertEqual(rows["c"]["status"], "FAIL")
        self.assertIn("the generic run published no select event", rows["c"]["detail"])

    def test_published_types_differ_in_either_order(self) -> None:
        self.add_case("c", fused=["GROUPED_HULL_AREA_TOP_K"], generic={"types": ["bigint", "bigint"]})
        self.engines[("c", "default")]["types"] = ["bigint", "numeric"]
        _, rows, _ = self.gate()
        self.assertIn("published types default ['bigint', 'numeric'] vs generic ['bigint', 'bigint']",
                      rows["c"]["detail"])

    def test_a_case_the_engine_rejects_is_no_subject(self) -> None:
        self.add_case("admitted")
        self.add_case("rejected", admission='outcome = "reject"\nlayer = "frontend"')
        self.engines[("rejected", "default")] |= {"rc": 5, "failure": failure()}
        self.route_run("default")
        _, rows, _ = self.report()
        self.assertEqual(sorted(rows), ["admitted"])

    def test_the_latest_attempt_decides_when_attempts_start_together(self) -> None:
        runs = self.out / "runs" / "sf1"
        runs.mkdir(parents=True)
        for attempt, status in (("", "wrong"), (".2", "ok")):
            (runs / f"c{attempt}.meta.json").write_text(json.dumps(
                {"case": {"id": "c"}, "started": "2026-01-01T00:00:00", "attempt": attempt, "status": status}))
        self.assertEqual(run.latest_metas(self.out, "sf1")["c"]["status"], "ok")

    def test_select_events_are_read_among_other_stderr_lines(self) -> None:
        err = Path(self.dir.name) / "run.err"
        err.write_text("\n".join([
            "warning: not JSON",
            "{not json",
            '{"cugeo_geometry_cudf_query_profile":1,"stage":"sql_compile","elapsed_ms":1.0}',
            '{"cugeo_geometry_cudf_query_profile":2,"stage":"select","selection":"stage:other-version","fused":[]}',
            '{"cugeo_geometry_cudf_query_profile":1,"stage":"select","selection":"stage:READ,FILTER","fused":["GROUPED_HULL_AREA_TOP_K"]}',
            '{"cugeo_geometry_cudf_query_profile":1,"stage":"strategies","stages":[{"stage":0,"implementation":"READ",'
            '"strategy":"DEFAULT","reads_demand":false},{"stage":1,"implementation":"FILTER",'
            '"strategy":"POINT_METRIC_SCAN","reads_demand":true}]}',
            "{also not json",
            '{"cugeo_geometry_cudf_query_profile":0,"stage":"select","selection":"stage:old","fused":[]}',
            '{"cugeo_geometry_cudf_query_profile":1,"stage":"select","selection":"stage:b","fused":[1]}',
            '{"cugeo_geometry_cudf_query_profile":1,"stage":"select","selection":"stage:c","fu',
        ]) + "\n")
        self.assertEqual(run.plans(str(err)), [{"selection": "stage:READ,FILTER", "fused": ["GROUPED_HULL_AREA_TOP_K"],
                                                "demand": ["POINT_METRIC_SCAN"]},
                                               {"selection": "stage:b", "fused": None, "demand": None},
                                               {"selection": "", "fused": None, "demand": []}])


    def test_a_missing_generic_run_fails_with_pins_in_place(self) -> None:
        self.add_case("c", fused=["GROUPED_HULL_AREA_TOP_K"])
        self.assertEqual(self.gate()[0], 0)
        self.out = Path(self.dir.name) / "again"
        self.route_run("default")
        failures, rows, out = self.report()
        self.assertEqual((failures, rows["c"]["status"], rows["c"]["detail"]),
                         (1, "FAIL", "the generic route did not run"), out)

    def test_a_default_run_with_any_plan_lacking_its_fused_list_fails(self) -> None:
        default = {"engine": {"rc": 0}, "status": "ok",
                   "plans": [{"selection": "stage:a", "fused": ["REGION_PAIR_AREAS"]},
                             {"selection": "stage:b", "fused": None}]}
        self.add_case("c")
        [c] = run.load_cases(None)
        self.assertEqual(run.generic_need(c, "sf1", default, "merge"),
                         ("FAIL", "the default run published no select event with its fused implementations"))

    def test_a_generic_run_fused_in_an_earlier_plan_or_without_a_reference_fails(self) -> None:
        plain = {"selection": "stage:generic", "fused": [], "demand": []}
        fused_first = {"plans": [{"selection": "stage:first", "fused": ["REGION_PAIR_AREAS"]}, plain],
                       "status": "ok", "detail": ""}
        self.assertEqual(run.generic_problem({}, fused_first),
                         "--force-generic selected a fused implementation: stage:generic")
        unlisted = {"plans": [plain, {"selection": "stage:late", "fused": None}], "status": "ok", "detail": ""}
        self.assertEqual(run.generic_problem({}, unlisted),
                         "the generic run published no select event with its fused implementations")
        unreferenced = {"plans": [plain], "strategies": [], "status": "ref-unavailable", "detail": "no reference"}
        self.assertEqual(run.generic_problem({}, unreferenced), "generic route outcome ref-unavailable: no reference")

    def test_a_run_without_its_reference_is_ref_unavailable(self) -> None:
        self.add_case("c")
        unavailable = {"status": "ref-unavailable", "detail": "reference not computed (--no-ref)"}
        with mock.patch.object(self, "reference", return_value=unavailable):
            self.route_run("default")
        meta = json.loads((self.out / "runs" / "sf1" / "c.meta.json").read_text())
        self.assertEqual((meta["status"], meta["detail"], meta["ref_status"], meta["ref_rows"]),
                         ("ref-unavailable", "reference not computed (--no-ref)", "ref-unavailable", None))

    def test_a_case_generic_timeout_limits_only_its_generic_route(self) -> None:
        self.add_case("slow", fused=["GROUPED_HULL_AREA_TOP_K"], run_table="\n[run]\ngeneric_timeout = 1800\n")
        self.add_case("other", fused=["GROUPED_HULL_AREA_TOP_K"])
        self.assertEqual(self.gate()[0], 0)
        self.assertEqual(self.timeouts, {("slow", "default"): 60, ("slow", "generic"): 1800,
                                         ("other", "default"): 60, ("other", "generic"): 60})

    def test_a_generic_timeout_must_be_a_positive_whole_number_of_seconds(self) -> None:
        self.add_case("c", run_table="\n[run]\ngeneric_timeout = 1\n")
        self.assertEqual([c["generic_timeout"] for c in run.load_cases(None)], [1])
        for value in ("0", "-5", "1.5", '"1800"', "true"):
            with self.subTest(value=value):
                shutil.rmtree(self.cases_dir, ignore_errors=True)
                self.add_case("c", run_table=f"\n[run]\ngeneric_timeout = {value}\n")
                with self.assertRaisesRegex(SystemExit, "generic_timeout must be a positive number of seconds"):
                    run.load_cases(None)

    def test_a_device_memory_limit_applies_to_its_scale_on_the_default_route(self) -> None:
        self.add_case("limited", fused=["GROUPED_HULL_AREA_TOP_K"],
                      run_table='\n[run]\ndevice_memory_limit = { sf10 = "6GiB" }\n')
        self.add_case("plain", fused=["GROUPED_HULL_AREA_TOP_K"])
        for scale in ("sf1", "sf10"):
            self.route_run("default", scale=scale)
        self.route_run("generic", scale="sf10")
        self.assertEqual(
            self.calls,
            [("limited", ()), ("plain", ()),
             ("limited", ("--device-memory-limit", "6GiB")), ("plain", ()),
             ("limited", ("--force-generic",)), ("plain", ("--force-generic",))])

    def test_a_device_memory_limit_given_on_the_command_line_replaces_the_case_s(self) -> None:
        self.add_case("limited", run_table='\n[run]\ndevice_memory_limit = { sf10 = "6GiB" }\n')
        for option in (("--device-memory-limit", "2GiB"), ("--device-memory-limit=2GiB",)):
            with self.subTest(option=option):
                shutil.rmtree(self.out, ignore_errors=True)
                self.calls.clear()
                self.route_run("default", scale="sf10", sx_arg=option)
                self.assertEqual(self.calls, [("limited", option)])

    def test_a_device_memory_limit_must_be_a_size_of_at_least_one_gib_at_a_scale(self) -> None:
        self.add_case("c", run_table='\n[run]\ndevice_memory_limit = { sf10 = "1024MiB", sf100 = "2T" }\n')
        self.assertEqual(run.load_cases(None)[0]["device_memory_limit"], {"sf10": "1024MiB", "sf100": "2T"})
        for value in ('{ sf10 = "512MiB" }', '{ sf10 = 6 }', '{ sf10 = "6 GiB" }', '{ sf10 = "0G" }',
                      '{ sf10 = "6GB" }', '{ sf2 = "6GiB" }', '"6GiB"'):
            with self.subTest(value=value):
                shutil.rmtree(self.cases_dir, ignore_errors=True)
                self.add_case("c", run_table=f"\n[run]\ndevice_memory_limit = {value}\n")
                with self.assertRaisesRegex(SystemExit, "device_memory_limit"):
                    run.load_cases(None)

    def test_a_device_reserve_applies_to_its_scale_on_the_default_route(self) -> None:
        self.add_case("reserved", fused=["GROUPED_HULL_AREA_TOP_K"],
                      run_table='\n[run]\ndevice_memory_limit = { sf10 = "6GiB" }\n'
                                'device_reserve = { sf10 = "4GiB", sf100 = "limit" }\n')
        self.add_case("plain", fused=["GROUPED_HULL_AREA_TOP_K"])
        for scale in ("sf1", "sf10", "sf100"):
            self.route_run("default", scale=scale)
        self.route_run("generic", scale="sf10")
        self.assertEqual(
            self.calls,
            [("plain", ()), ("reserved", ()),
             ("plain", ()), ("reserved", ("--device-memory-limit", "6GiB", "--device-reserve", "4GiB")),
             ("plain", ()), ("reserved", ("--device-reserve", "limit")),
             ("plain", ("--force-generic",)), ("reserved", ("--force-generic",))])

    def test_a_device_reserve_given_on_the_command_line_replaces_the_case_s(self) -> None:
        self.add_case("reserved", run_table='\n[run]\ndevice_reserve = { sf10 = "4GiB" }\n')
        for option in (("--device-reserve", "limit"), ("--device-reserve=1GiB",)):
            with self.subTest(option=option):
                shutil.rmtree(self.out, ignore_errors=True)
                self.calls.clear()
                self.route_run("default", scale="sf10", sx_arg=option)
                self.assertEqual(self.calls, [("reserved", option)])

    def test_a_device_reserve_must_be_a_size_or_limit_at_a_scale(self) -> None:
        self.add_case("c", run_table='\n[run]\ndevice_reserve = { sf10 = "512MiB", sf100 = "limit" }\n')
        self.assertEqual(run.load_cases(None)[0]["device_reserve"], {"sf10": "512MiB", "sf100": "limit"})
        for value in ('{ sf10 = "0G" }', '{ sf10 = 6 }', '{ sf10 = "6 GiB" }', '{ sf10 = "6GB" }',
                      '{ sf10 = "Limit" }', '{ sf2 = "limit" }', '"limit"'):
            with self.subTest(value=value):
                shutil.rmtree(self.cases_dir, ignore_errors=True)
                self.add_case("c", run_table=f"\n[run]\ndevice_reserve = {value}\n")
                with self.assertRaisesRegex(SystemExit, "device_reserve"):
                    run.load_cases(None)

    def oracle(self, cid: str, oracle: str, parent: str = "none", fused: list[str] | None = None) -> None:
        self.add_case(cid, parent=parent, fused=fused)
        toml = self.cases_dir / "fam" / cid / "case.toml"
        toml.write_text(toml.read_text().replace('oracle = "duckdb"', f'oracle = "{oracle}"'))

    def oracle_none(self, cid: str, parent: str = "none", fused: list[str] | None = None) -> None:
        self.oracle(cid, "none", parent, fused)

    def test_a_case_that_must_fuse_needs_a_reference_oracle(self) -> None:
        for cid, parent in (("k", "Q12"), ("q2", "Q2")):
            with self.subTest(case=cid):
                shutil.rmtree(self.cases_dir, ignore_errors=True)
                self.oracle_none(cid, parent)
                with self.assertRaisesRegex(SystemExit, f"{cid}/case.toml: a case that must select a fused "
                                                        "implementation needs a reference oracle"):
                    run.load_cases(None)
        shutil.rmtree(self.cases_dir)
        self.oracle_none("plain", "Q3")
        self.oracle("k", "sedonadb,duckdb", "Q12")
        self.assertEqual([c["ref_engine"] for c in run.load_cases(None)], ["sedonadb,duckdb", "none"])

    def test_a_fused_subject_without_a_reference_oracle_fails(self) -> None:
        self.oracle_none("n", fused=["GROUPED_HULL_AREA_TOP_K"])
        self.oracle_none("same")
        self.oracle("s", "sedonadb,duckdb", fused=["GROUPED_HULL_AREA_TOP_K"])
        _, rows, out = self.gate()
        self.assertEqual(rows["n"]["status"], "FAIL")
        self.assertIn("the case has no reference oracle", rows["n"]["detail"])
        self.assertEqual(rows["same"]["status"], "same-plan")
        self.assertNotIn("FAIL sf1 same (", out)
        self.assertEqual(rows["s"]["status"], "fused-compared", out)


class EmptyInputTests(DifferentialFixture):
    """Every command that grades or gates fails, rather than passes, when it has nothing to grade."""

    def test_a_gated_report_without_results_fails(self) -> None:
        self.add_case("c")
        self.out.mkdir()
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(run.report(self.out, None, {}, gate=False, differential=True), 0)
            self.assertEqual(run.report(self.out, None, {}, gate=True, differential=False), 1)
            self.assertEqual(run.report(self.out, None, {}, gate=True, differential=True), 2)
        self.assertIn(f"FAIL no results to grade under {self.out} (scales discovered: none)", stdout.getvalue())
        self.assertIn("FAIL differential: no subject at scales [] (0 subjects)", stdout.getvalue())

    def test_a_differential_without_a_subject_fails(self) -> None:
        self.add_case("r", admission='outcome = "reject"\nlayer = "native"')
        self.engines[("r", "default")] |= {"rc": 5, "failure": failure()}
        self.route_run("default")
        failures, rows, out = self.report()
        self.assertEqual((failures, rows), (1, {}), out)
        self.assertIn("FAIL differential: no subject at scales ['sf1'] (0 subjects)", out)

    def test_no_matching_case_exits(self) -> None:
        self.cases_dir.mkdir()
        with self.assertRaisesRegex(SystemExit, "no case under"):
            run.load_cases(None)
        self.add_case("c")
        with self.assertRaisesRegex(SystemExit, r"no case under .* matches \['zz\*'\]"):
            run.load_cases(["zz*"])

    def test_compare_without_engine_runs_exits(self) -> None:
        self.add_case("c")
        args = argparse.Namespace(out=str(self.out), refs=None, scale=["sf1"], cases=None, ref_timeout=1)
        with self.assertRaisesRegex(SystemExit, "no engine run of the selected cases to grade at sf1"):
            run.cmd_compare(args)

    def test_the_generic_route_without_a_subject_exits(self) -> None:
        self.add_case("r", admission='outcome = "reject"\nlayer = "frontend"')
        self.engines[("r", "default")] |= {"rc": 5, "failure": failure()}
        self.route_run("default")
        with self.assertRaisesRegex(SystemExit, "sf1: no differential subject among the selected cases"):
            self.route_run("generic")

    def test_the_differential_command_without_a_subject_exits(self) -> None:
        self.add_case("r", admission='outcome = "reject"\nlayer = "frontend"')
        args = argparse.Namespace(out=str(self.out), refs=None, bin_dir=None, cases=None, scale=["sf1"],
                                  timeout=60, ref_timeout=1, tier="merge", update_pins=False, sx_arg=[])
        with self.assertRaisesRegex(SystemExit, "no differential subject among the cases"):
            run.cmd_differential(args)
        self.assertEqual(self.calls, [])


class UnrelatedRunTests(DifferentialFixture):
    """A stored run of an unselected case neither satisfies nor fails a command over the selected cases."""

    def setUp(self) -> None:
        super().setUp()
        self.add_case("q1", fused=["GROUPED_HULL_AREA_TOP_K"])
        self.add_case("q2", fused=["GROUPED_HULL_AREA_TOP_K"])

    def compare(self, *cases: str, scales: tuple[str, ...] = ("sf1",)) -> str:
        stdout = io.StringIO()
        with mock.patch.object(run, "reference", side_effect=self.reference), contextlib.redirect_stdout(stdout):
            run.main(["compare", "--scale", *scales, "--out", str(self.out), "--cases", *cases])
        return stdout.getvalue()

    def test_compare_of_a_case_with_no_run_exits_though_another_case_ran(self) -> None:
        self.route_run("default", cases=["q1"])
        with self.assertRaisesRegex(SystemExit, "no engine run of the selected cases to grade at sf1") as exit_:
            self.compare("q2")
        self.assertNotEqual(exit_.exception.code, 0)
        graded = len(self.allow_run)
        with self.assertRaisesRegex(SystemExit, "no engine run of the selected cases to grade at sf10"):
            self.compare("q1", scales=("sf10", "sf1"))
        self.assertEqual(self.allow_run[graded:], [False])

    def test_compare_grades_the_runs_it_has_then_names_the_selected_case_without_one(self) -> None:
        self.route_run("default", cases=["q1"])
        graded = len(self.allow_run)
        with self.assertRaisesRegex(SystemExit, r"sf1: no default-route run of \['q2'\]"):
            self.compare("q1", "q2")
        self.assertEqual(self.allow_run[graded:], [False])

    def test_compare_passes_when_every_selected_case_ran_or_skips_the_scale(self) -> None:
        self.add_case("s", run_table='\n[run]\nskip = { sf1 = "too slow" }\n')
        self.route_run("default")
        self.assertIn("sf1\tq2\tok", self.compare("q1", "q2", "s"))

    def test_the_generic_route_fails_on_a_subject_whose_default_route_did_not_run(self) -> None:
        self.route_run("default", cases=["q1"])
        with self.assertRaisesRegex(SystemExit, r"sf1: the default route did not run \['q2'\]"):
            self.route_run("generic")
        self.assertIn(("q1", ("--force-generic",)), self.calls)
        with self.assertRaisesRegex(SystemExit, r"sf1: the default route did not run \['q2'\]"):
            self.route_run("generic", cases=["q2"])

    def test_report_grades_only_the_selected_cases(self) -> None:
        self.engines[("q1", "default")] |= {"rows": [[1, 11]]}
        self.route_run("default", cases=["q1"])
        cases = {c["id"]: c for c in run.load_cases(["q2"])}
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            failures = run.report(self.out, None, cases, gate=True, differential=False)
        self.assertEqual(failures, 1, stdout.getvalue())
        self.assertIn("FAIL sf1 q2 (not-run)", stdout.getvalue())
        self.assertNotRegex(stdout.getvalue(), r"\bq1\b")
        self.route_run("default", cases=["q2"])
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(run.report(self.out, None, cases, gate=True, differential=False), 0, stdout.getvalue())
        rows = (self.out / "results.tsv").read_text().splitlines()
        self.assertEqual([row.split("\t")[0] for row in rows[1:]], ["q2"])


class DifferentialPinTests(DifferentialFixture):
    """report --differential: bucket pins and the fused selections that must not fall back."""

    def setUp(self) -> None:
        super().setUp()
        self.add_case("q2", parent="Q2", fused=["FILTER:REGION_POINT_COUNT"])
        self.add_case("a", fused=["FILTER:REGION_POINT_COUNT"])
        self.add_case("b", parent="Q3")

    def test_pins_round_trip_and_an_unchanged_gate_passes(self) -> None:
        failures, _, out = self.gate()
        self.assertEqual(failures, 0, out)
        self.assertEqual(run.read_pins(), {("sf1", "q2"): "fused-compared", ("sf1", "a"): "fused-compared",
                                           ("sf1", "b"): "same-plan"})

    def test_selected_report_cannot_replace_complete_pins(self) -> None:
        self.assertEqual(self.gate()[0], 0)
        run.write_pins(run.read_pins() | {("sf0.1", "a"): "same-plan"})
        before = self.pins.read_bytes()
        command = ["report", "--out", str(self.out), "--scale", "sf1", "--cases", "b", "--differential"]

        for gate in (False, True):
            with self.subTest(gate=gate):
                argv = command + (["--gate"] if gate else [])
                with contextlib.redirect_stdout(io.StringIO()):
                    run.main(argv)
                for name, columns in (("results.tsv", run.RESULT_COLUMNS),
                                      ("differential.tsv", run.DIFFERENTIAL_COLUMNS)):
                    lines = (self.out / name).read_text().splitlines()[1:]
                    self.assertEqual([dict(zip(columns, line.split("\t")))["case_id"] for line in lines], ["b"])
                self.assertEqual(self.pins.read_bytes(), before)

                with contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaises(SystemExit) as stopped:
                        run.main(argv + ["--update-pins"])
                self.assertNotEqual(stopped.exception.code, 0)
                self.assertEqual(self.pins.read_bytes(), before)

        with contextlib.redirect_stdout(io.StringIO()):
            run.main(["report", "--out", str(self.out), "--scale", "sf1", "--differential", "--update-pins"])
        self.assertEqual(self.pins.read_bytes(), before)

    def test_a_bucket_change_fails_with_the_update_hint(self) -> None:
        self.gate()
        self.engines[("a", "default")]["fused"] = []
        self.out = Path(self.dir.name) / "again"
        failures, _, out = self.gate()
        self.assertEqual(failures, 1, out)
        self.assertIn("PIN FAIL sf1 a: bucket changed from fused-compared to same-plan", out)
        self.assertIn("--update-pins", out)

    def test_a_dropped_or_unpinned_subject_fails(self) -> None:
        self.gate()
        shutil.rmtree(self.cases_dir / "fam" / "b")
        self.add_case("new")
        self.out = Path(self.dir.name) / "again"
        failures, _, out = self.gate()
        self.assertEqual(failures, 2, out)
        self.assertIn("sf1 b: pinned same-plan but no longer a differential subject", out)
        self.assertIn("sf1 new: no pinned bucket (now same-plan)", out)

    def test_pins_are_not_rewritten_while_a_row_fails(self) -> None:
        self.gate()
        before = self.pins.read_text()
        self.engines[("a", "generic")]["rows"] = [[1, 99]]
        self.engines[("b", "default")]["fused"] = ["REGION_PAIR_AREAS"]
        self.out = Path(self.dir.name) / "again"
        self.route_run("default")
        self.route_run("generic")
        self.assertNotEqual(self.report(update_pins=True)[0], 0)
        self.assertEqual(self.pins.read_text(), before)

    def test_a_must_fuse_family_fails_without_its_fused_implementation(self) -> None:
        self.add_case("k", parent="Q12", fused=["REGION_PAIR_AREAS"])
        self.route_run("default")
        self.route_run("generic")
        failures, rows, out = self.report(update_pins=True)
        self.assertNotEqual(failures, 0)
        self.assertIn("the Q12 family must select KNN_GROUP_BOUND", rows["k"]["detail"])
        self.assertFalse(self.pins.exists())

    def test_a_deferred_subject_counts_as_fused_compared_against_its_pin(self) -> None:
        self.add_case("slow", fused=["GROUPED_HULL_AREA_TOP_K"], run_table='\n[run]\ngeneric_tier = "nightly"\n')
        self.assertEqual(self.gate("nightly")[0], 0)
        self.pins.write_text(self.pins.read_text().replace("sf1\tslow\tfused-compared", "sf1\tslow\tsame-plan"))
        self.out = Path(self.dir.name) / "merge"
        failures, rows, out = self.gate("merge")
        self.assertEqual(rows["slow"]["status"], "fused-deferred")
        self.assertEqual(failures, 1, out)
        self.assertIn("PIN FAIL sf1 slow: bucket changed from same-plan to fused-compared", out)

    def test_options_other_than_force_generic_keep_the_fusion_checks_and_skip_the_pins(self) -> None:
        self.add_case("k", parent="Q12", fused=["REGION_PAIR_AREAS"])
        self.engines[("q2", "default")]["fused"] = []
        self.route_run("default")
        self.route_run("generic")
        cases = {c["id"]: c for c in run.load_cases(None)}

        def gated(sx_args: tuple[str, ...], update_pins: bool = False) -> tuple[int, str]:
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                failures = run.report(self.out, ["sf1"], cases, gate=True, differential=True, sx_args=sx_args,
                                      update_pins=update_pins, run_tier="merge")
            return failures, stdout.getvalue()
        failures, out = gated(("--unique-key", "t.k"))
        self.assertEqual(failures, 2, out)
        self.assertIn("the Q12 family must select KNN_GROUP_BOUND", out)
        self.assertIn("canonical q2 did not select a fused implementation or a demand strategy", out)
        self.assertIn("pins not checked: --sx-arg --unique-key t.k", out)
        failures, out = gated(("--force-generic",))
        self.assertEqual(failures, 0, out)
        self.assertIn("pins not checked: --sx-arg --force-generic", out)
        with self.assertRaisesRegex(SystemExit, "--update-pins pins the default options"):
            gated(("--unique-key", "t.k"), update_pins=True)
        self.engines[("k", "default")]["strategies"] = ["DEFAULT", "KNN_GROUP_BOUND"]
        self.engines[("q2", "default")]["fused"] = ["SCALAR_REGION_POINT_COUNT"]
        self.out = Path(self.dir.name) / "fused"
        self.route_run("default")
        self.route_run("generic")
        self.assertEqual(gated(("--unique-key", "t.k"))[0], 0)
        self.assertFalse(self.pins.exists())

    def test_canonical_q2_must_stay_fused(self) -> None:
        self.gate()
        self.engines[("q2", "default")]["fused"] = []
        self.out = Path(self.dir.name) / "again"
        failures, rows, out = self.gate()
        self.assertEqual(rows["q2"]["status"], "FAIL")
        self.assertIn("canonical q2 did not select a fused implementation or a demand strategy",
                      rows["q2"]["detail"])
        # A strategy that reads demand stands for the fused implementation.
        self.engines[("q2", "default")]["strategies"] = ["DEFAULT", "REGION_POINT_COUNT"]
        self.out = Path(self.dir.name) / "demand"
        failures, rows, out = self.gate()
        self.assertNotIn("canonical q2 did not select", rows["q2"]["detail"], out)
        self.assertEqual(rows["q2"]["status"], "fused-compared", out)

    def test_the_differential_command_runs_both_routes_over_the_subjects(self) -> None:
        args = argparse.Namespace(out=str(self.out), refs=None, bin_dir=None, cases=None, scale=["sf1"],
                                  timeout=60, ref_timeout=1, tier="merge", update_pins=True, sx_arg=[])
        with mock.patch.dict(os.environ, {"CUGEO_GEOMETRY_CUDF_LIBRARY": "/nonexistent"}), \
                mock.patch.object(run, "run_engine", side_effect=self.engine), \
                mock.patch.object(run, "reference", side_effect=self.reference), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(run.cmd_differential(args), 0)
            args.update_pins = False
            self.assertEqual(run.cmd_differential(args), 0)
            self.engines[("a", "generic")]["rows"] = [[1, 99]]
            self.assertEqual(run.cmd_differential(args), 1)
            args.sx_arg, args.cases = ["--unique-key", "t.k"], ["a"]
            self.engines[("a", "generic")]["rows"] = [[1, 10]]
            self.calls.clear()
            self.assertEqual(run.cmd_differential(args), 0)
        self.assertEqual(self.calls, [("a", ("--unique-key", "t.k")),
                                      ("a", ("--unique-key", "t.k", "--force-generic"))])
        self.assertEqual(run.read_pins()[("sf1", "a")], "fused-compared")
        self.assertTrue(self.allow_run and all(self.allow_run), "the differential computes its references")

    def test_the_differential_command_leaves_skipped_cases_unrun(self) -> None:
        self.add_case("s", fused=["GROUPED_HULL_AREA_TOP_K"], run_table='\n[run]\nskip = { sf1 = "too slow" }\n')
        args = argparse.Namespace(out=str(self.out), refs=None, bin_dir=None, cases=None, scale=["sf1"],
                                  timeout=60, ref_timeout=1, tier="merge", update_pins=True, sx_arg=[])
        with mock.patch.dict(os.environ, {"CUGEO_GEOMETRY_CUDF_LIBRARY": "/nonexistent"}), \
                mock.patch.object(run, "run_engine", side_effect=self.engine), \
                mock.patch.object(run, "reference", side_effect=self.reference), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(run.cmd_differential(args), 0)
        self.assertNotIn("s", {cid for cid, _ in self.calls})
        self.assertEqual(run.read_pins()[("sf1", "s")], "skipped")


class SxArgParsingTests(unittest.TestCase):
    def test_both_spellings_pass_the_option(self) -> None:
        for argv in (["differential", "--out", "o", "--sx-arg", "--unique-key", "--sx-arg", "trip.t_tripkey",
                      "--scale", "sf1"],
                     ["differential", "--out", "o", "--sx-arg=--unique-key", "--sx-arg=trip.t_tripkey",
                      "--scale", "sf1"]):
            with mock.patch.object(run, "cmd_differential", return_value=0) as differential:
                run.main(argv)
            args = differential.call_args.args[0]
            self.assertEqual(args.sx_arg, ["--unique-key", "trip.t_tripkey"], argv)
            self.assertEqual(args.scale, ["sf1"], argv)

    def test_repeated_options_keep_their_order(self) -> None:
        argv = ["run", "--out", "o", "--sx-arg", "--force-generic", "--sx-arg=--unique-key", "--sx-arg",
                "trip.t_tripkey"]
        with mock.patch.object(run, "cmd_run") as cmd_run:
            run.main(argv)
        self.assertEqual(cmd_run.call_args.args[0].sx_arg, ["--force-generic", "--unique-key", "trip.t_tripkey"])


# Tier: every merge (CPU only; the engine is a stand-in script, the GPU locks live in a temporary directory).
class EngineAdmissionTests(unittest.TestCase):
    """run_engine runs each engine command under tools/gpu_run (one slot of device 0) and times it from
    the moment gpu_run started it."""

    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        self.locks = self.dir / "locks"
        self.locks.mkdir()
        self.env = dict(os.environ, CUGEO_GPU_LOCK_DIR=str(self.locks), CUGEO_GPU_SLOTS="1")
        self.env.pop("CUGEO_GPU_HELD", None)
        self.stub = self.dir / "sx.sh"
        self.stub.write_text(f'#!/bin/sh\nprintf %s "$CUGEO_GPU_HELD" >"{self.dir}/held"\nexit 0\n')
        self.stub.chmod(0o755)

    def engine(self, env: dict[str, str]) -> dict:
        with mock.patch.object(run, "cap_owner", return_value="container"):
            return run.run_engine(case(id="c", sql="SELECT 1", tables={}), "sf1", self.dir / "out", 60,
                                  str(self.stub), env, "")

    def test_the_engine_runs_in_a_gpu_run_slot(self) -> None:
        result = self.engine(self.env)
        self.assertEqual(result["rc"], 0, result["error"])
        [hold] = json.loads((self.dir / "held").read_text())
        self.assertEqual((hold["dir"], hold["device"], hold["slots"], hold["exclusive"]),
                         (str(self.locks), "0", [0], False))

    def test_process_time_covers_the_engine_process_inside_the_launch(self) -> None:
        self.stub.write_text("#!/bin/sh\nsleep 0.3\n")
        result = self.engine(self.env)
        self.assertEqual(result["rc"], 0, result["error"])
        # The engine sleeps 0.3 s, so its process lasts at least that, and the launch from gpu_run holds it.
        self.assertGreaterEqual(result["process_ms"], 300.0)
        self.assertLessEqual(result["process_ms"], result["wall_ms"] + 0.1)

    def test_without_a_lock_directory_the_engine_does_not_run(self) -> None:
        result = self.engine(self.env | {"CUGEO_GPU_LOCK_DIR": str(self.dir / "missing")})
        self.assertEqual(result["rc"], 2)
        self.assertNotEqual(result["error"], "")
        self.assertFalse((self.dir / "held").exists())

    def test_wall_time_excludes_the_wait_for_the_gpu(self) -> None:
        release = self.dir / "release"
        holder = subprocess.Popen([str(ROOT / "tools/gpu_run"), "--", "sh", "-c",
                                   f'touch "{self.dir}/holding"; while [ ! -e "{release}" ]; do sleep 0.02; done'],
                                  env=self.env)
        self.addCleanup(holder.wait)
        self.addCleanup(release.touch)
        deadline = time.monotonic() + 60
        while not (self.dir / "holding").exists():
            self.assertLess(time.monotonic(), deadline, "the holder never started")
            time.sleep(0.02)
        result: dict = {}
        engine = threading.Thread(target=lambda: result.update(self.engine(self.env)))
        engine.start()
        err = self.dir / "out/runs/sf1/c.err"
        while not (err.exists() and "waiting" in err.read_text()):
            self.assertLess(time.monotonic(), deadline, "the engine run never waited")
            time.sleep(0.02)
        released = time.monotonic()
        release.touch()
        engine.join(timeout=60)
        returned = time.monotonic()
        self.assertEqual(result["rc"], 0, result["error"])
        # The engine could start only after the release, so its wall time fits between the release and
        # run_engine's return (0.1 ms slack for wall_ms's rounding).
        self.assertGreater(result["wall_ms"], 0.0)
        self.assertLessEqual(result["wall_ms"], (returned - released) * 1000.0 + 0.1)


# Tier: every merge (CPU only; a stand-in script replaces cugeo-geometry-query).
class QueryProfileReaderTests(unittest.TestCase):
    # The end_to_end record follows crates/execution/src/query_cli.rs.
    END = ('{"cugeo_geometry_cudf_query_profile":1,"stage":"end_to_end","elapsed_ms":1.234,'
           '"attributed_ms":0.500,"native_execute_ms":0.250,"unattributed_ms":0.734}')
    SELECT = '{"cugeo_geometry_cudf_query_profile":1,"stage":"select","selection":"stage:READ,RESULT"}'

    def test_emitter_record_and_other_stages(self) -> None:
        parsed = run.read_profile(self.SELECT + "\n" + self.END + "\n")
        self.assertEqual(parsed.e2e_ms, 1.234)
        self.assertIsNone(parsed.error)
        self.assertEqual(parsed.other_stages, (json.loads(self.SELECT),))

    def test_invalid_record_then_exact_restoration(self) -> None:
        original = self.SELECT + "\n" + self.END + "\n"
        corruptions = (
            self.SELECT + "\n",
            original + self.END + "\n",
            original.replace('"elapsed_ms":1.234', '"elapsed_ms":"1.234"'),
            original.replace('"elapsed_ms":1.234', '"elapsed_ms":NaN'),
            original.replace('"elapsed_ms":1.234', '"elapsed_ms":-1'),
            original.replace('"cugeo_geometry_cudf_query_profile":1', '"cugeo_geometry_cudf_query_profile":2'),
            original.replace('"cugeo_geometry_cudf_query_profile":1', '"cugeo_geometry_cudf_query_profile":1.0'),
            original.replace('"cugeo_geometry_cudf_query_profile":1', '"cugeo_geometry_cudf_query_profile":true'),
            original.replace('"elapsed_ms":1.234', '"elapsed_ms":true'),
            original.replace('"elapsed_ms":1.234', '"elapsed_ms":' + '9' * 5000),
            self.END[:-1] + ',"nested":' + '[' * 10000 + '0' + ']' * 10000 + '}\n',
            '["cugeo_geometry_cudf_query_profile"]\n',
            original.replace('"stage":"end_to_end"', '"stage":7'),
            self.END[:-1] + "\n",
        )
        for corrupted in corruptions:
            with self.subTest(corrupted=corrupted):
                parsed = run.read_profile(corrupted)
                self.assertIsNone(parsed.e2e_ms)
                self.assertIsNotNone(parsed.error)
        restored = run.read_profile(original)
        self.assertEqual((restored.e2e_ms, restored.error), (1.234, None))

    def test_nesting_limit_counts_containers_outside_strings(self) -> None:
        limit = sys.modules["spatialbench_generalization.profile"].MAX_NESTING

        def nested(depth: int, text: str = "0") -> str:
            return self.END[:-1] + ',"nested":' + "[" * depth + text + "]" * depth + "}\n"

        # The record object is the first level.
        at_limit = run.read_profile(nested(limit - 1))
        self.assertEqual((at_limit.e2e_ms, at_limit.error), (1.234, None))
        over = run.read_profile(nested(limit))
        self.assertIsNone(over.e2e_ms)
        self.assertIsNotNone(over.error)
        quoted = run.read_profile(nested(1, '"' + "[{" * 10 * limit + '\\"[{"'))
        self.assertEqual((quoted.e2e_ms, quoted.error), (1.234, None))

    def test_run_engine_exposes_disposition_without_accepting_failed_process(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            accepted = sx_run(directory, "accepted", [self.SELECT, self.END], 0)
            self.assertEqual((accepted["e2e_ms"], accepted["profile_error"]), (1.234, None))
            self.assertNotIn("profile_stages", accepted)
            self.assertEqual(run.read_profile(Path(accepted["err"]).read_text()).other_stages,
                             (json.loads(self.SELECT),))
            malformed = sx_run(directory, "malformed", [self.END, self.END], 0)
            self.assertEqual(malformed["rc"], 0)
            self.assertIsNone(malformed["e2e_ms"])
            self.assertIsNotNone(malformed["profile_error"])
            failed = sx_run(directory, "failed", [self.END, json.dumps(failure())], 5)
            self.assertEqual(failed["failure"], failure())
            self.assertIsNone(failed["e2e_ms"])


# Tier: every merge (CPU only; a stand-in script replaces cugeo-geometry-query).
class FailureRecordTests(unittest.TestCase):
    """Tier 2 classifies a cugeo-geometry-query failure by the fields of its failure record."""

    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        root = Path(self.dir.name)
        self.cases = root / "cases"
        d = self.cases / "mutate-q1" / "q1-binder"
        d.mkdir(parents=True)
        (d / "query.sql").write_text("SELECT 1 FROM trip\n")
        (d / "case.toml").write_text('parent = "Q1"\nclass = "param"\n\n[compare]\noracle = "none"\n\n'
                                     '[admission]\noutcome = "reject"\nlayer = "binder"\n')
        patcher = mock.patch.object(run, "CASES", self.cases)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_the_record_line_is_found_among_profile_lines(self) -> None:
        record = failure()
        err = ('{"cugeo_geometry_cudf_query_profile":1,"stage":"select","selection":"stage:READ,RESULT"}\n'
               "not json\n" + json.dumps(record) + "\n")
        self.assertEqual(run.failure_records(err), [record])
        self.assertEqual(run.failure_records('{"cugeo_geometry_cudf_query_profile":1}\nthread panicked\n'), [])

    def test_admission_layer_reads_layer_and_sql_code(self) -> None:
        frontend = failure(stage="sql_compilation", layer="frontend", refusal_class=None, native_status=None,
                           native_status_name=None, sqlstate=None)
        self.assertEqual(run.admission_layer(frontend | {"sql_code": "Binder"}), "binder")
        self.assertEqual(run.admission_layer(frontend | {"sql_code": "TypeMismatch"}), "sql-frontend")
        self.assertEqual(run.admission_layer(failure(layer="planner")), "planner")
        self.assertEqual(run.admission_layer(failure()), "native")
        self.assertIsNone(run.admission_layer(bootstrap_failure()))
        self.assertIsNone(run.admission_layer(None))

    def run_and_report(self, engine: dict) -> dict:
        """The report row of one run of the case, in an output directory of its own."""
        self.runs = getattr(self, "runs", 0) + 1
        self.out = Path(self.dir.name) / f"out{self.runs}"
        args = argparse.Namespace(out=str(self.out), refs=None, bin_dir=None, cases=None, scale=["sf1"], rerun=True,
                                  include_skipped=False, no_ref=True, ref_timeout=1, timeout=60, sx_arg=[],
                                  route="default", tier=None)
        with mock.patch.dict(os.environ, {"CUGEO_GEOMETRY_CUDF_LIBRARY": "/nonexistent"}), \
                mock.patch.object(run, "run_engine", return_value=engine), \
                contextlib.redirect_stdout(io.StringIO()):
            run.cmd_run(args)
            run.cmd_report(argparse.Namespace(out=str(self.out), scale=["sf1"], cases=None, output=None, gate=False,
                                              differential=False, update_pins=False, tier=None))
        lines = (self.out / "results.tsv").read_text().splitlines()
        return dict(zip(run.RESULT_COLUMNS, lines[-1].split("\t")))

    def engine(self, rc: int, record: dict | None, oom: str | None = None) -> dict:
        err = Path(self.dir.name) / "failed.err"
        err.write_text("" if record is None else json.dumps(record) + "\n")
        return {"cmd": [], "rc": rc, "oom": oom, "wall_ms": 1.0, "e2e_ms": None, "failure": record,
                "error": record["message"] if record else "thread 'main' panicked",
                "tsv": "none.tsv", "err": str(err)}

    def test_a_kill_at_the_time_limit_is_a_hang_and_before_it_a_crash(self) -> None:
        cap = f"oom@{run.MEM_MAX} host memory cap"
        for rc, wall_ms, observed, outcome, detail in (
                (124, 1.0, None, "hang", "timeout after 60s"),
                (-9, 60000.0, None, "hang", "timeout after 60s"),
                (137, 60001.0, None, "hang", "timeout after 60s"),
                (-9, 59999.0, "cap", "crash", f"{cap} (rc=-9)"),
                (137, 1.0, "cap", "crash", f"{cap} (rc=137)"),
                (137, 1.0, "outside", "crash", "OOM kill from outside the cap (rc=137)"),
                (-9, 59999.0, "unknown", "crash", "killed by signal 9; cause unknown (rc=-9)"),
                (137, 1.0, "unknown", "crash", "killed by signal 9; cause unknown (rc=137)")):
            row = self.run_and_report(self.engine(rc, None, observed) | {"wall_ms": wall_ms})
            self.assertEqual((row["outcome"], row["detail"]), (outcome, detail), (rc, wall_ms, observed))

    def test_report_layer_and_admission_ratchet_come_from_the_record(self) -> None:
        binder = failure(stage="sql_compilation", layer="frontend", refusal_class=None, native_status=None,
                         native_status_name=None, sql_code="Binder", sqlstate=None)
        row = self.run_and_report(self.engine(5, binder))
        self.assertEqual((row["outcome"], row["layer"]), ("rejected", "binder"))
        self.assertNotIn("admission changed", row["detail"])
        row = self.run_and_report(self.engine(5, binder | {"sql_code": "TypeMismatch"}))
        self.assertEqual((row["outcome"], row["layer"]), ("rejected", "sql-frontend"))
        self.assertIn("admission changed: recorded reject@binder, observed reject@sql-frontend", row["detail"])

    def test_a_record_counts_only_with_its_kinds_exit_status(self) -> None:
        directory = Path(self.dir.name)
        record = failure()
        accepted = sx_run(directory, "query", ['{"cugeo_geometry_cudf_query_profile":1}', json.dumps(record)], 5)
        self.assertEqual(accepted["failure"], record)
        for label, exit in (("exit-1", 1), ("bootstrap-status", 4), ("signal", "SEGV")):
            result = sx_run(directory, label, [json.dumps(record)], exit)
            self.assertIsNone(result["failure"], label)
            self.assertNotEqual(result["rc"], 5, label)
            row = self.run_and_report(self.engine(result["rc"], result["failure"]))
            self.assertEqual((row["outcome"], row["layer"]), ("crash", ""), label)

    def test_a_malformed_record_is_a_crash_and_the_sweep_goes_on(self) -> None:
        directory = Path(self.dir.name)
        lacking = {key: value for key, value in failure().items() if key != "layer"}
        frontend = failure(stage="sql_compilation", layer="frontend", refusal_class=None, native_status=None,
                           native_status_name=None, sql_code="TypeMismatch", sqlstate=None)
        for label, record in (("no-layer", lacking),
                              ("format-1", failure(query_error=1)),
                              ("bool-status", failure(native_status=True)),
                              ("unknown-kind", failure(kind="other")),
                              ("unknown-stage", failure(stage="planning")),
                              ("unknown-layer", failure(layer="engine")),
                              ("unknown-class", failure(refusal_class="not_a_refusal")),
                              ("unknown-sql-code", frontend | {"sql_code": "Typo"}),
                              ("unknown-status-name", failure(native_status_name="CUGEO_GEOMETRY_CUDF_NOTHING")),
                              ("misnamed-status", failure(native_status=26)),
                              ("bad-sqlstate", failure(sqlstate="0A")),
                              ("internal-refusal", failure(native_status=18,
                                                           native_status_name="CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE")),
                              ("not-executable-unrefused", failure(refusal_class=None)),
                              ("exhausted-without-resource-status", failure(device_memory_exhausted=True)),
                              ("host-exhausted-without-resource-status", failure(host_memory_exhausted=True)),
                              ("host-allocation-as-device", failure(
                                  stage="input_load", refusal_class="resource_limit", native_status=32,
                                  native_status_name="CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED", sqlstate="53200",
                                  device_memory_exhausted=True)),
                              ("device-allocation-as-host", failure(
                                  stage="execution", refusal_class="resource_limit", native_status=17,
                                  native_status_name="CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED", sqlstate="53200",
                                  device_memory_exhausted=True, host_memory_exhausted=True)),
                              ("sql-code-at-native-stage", failure(sql_code="TypeMismatch")),
                              ("bootstrap-with-stage", failure(kind="bootstrap")),
                              ("bootstrap-with-codes", bootstrap_failure() | {"native_status": 25,
                                                       "native_status_name": "CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE"}),
                              ("bootstrap-refused-as-resource-limit",
                               conflict_failure() | {"refusal_class": "resource_limit", "sqlstate": "54000"}),
                              ("bootstrap-refusal-without-sqlstate", conflict_failure() | {"sqlstate": None}),
                              ("unstaged-query-refusal", conflict_failure() | {"kind": "query"}),
                              ("stage-without-layer", failure(layer=None)),
                              ("syntax-as-refusal", frontend | {"sql_code": "Syntax",
                                                                "refusal_class": "unsupported_meaning",
                                                                "sqlstate": "0A000"}),
                              ("unsupported-unrefused", frontend | {"sql_code": "Unsupported"}),
                              ("unsupported-without-sqlstate", frontend | {"sql_code": "Unsupported",
                                                                           "refusal_class": "unsupported_meaning"}),
                              ("limit-as-capability", frontend | {"sql_code": "LimitExceeded",
                                                                  "refusal_class": "missing_capability",
                                                                  "sqlstate": "0A000"}),
                              ("value-out-of-range-without-sqlstate", frontend | {"sql_code": "NumericValueOutOfRange"}),
                              ("not-executable-as-internal", failure(sqlstate="XX000")),
                              ("backend-mismatch-unrefused", failure(
                                  refusal_class=None, native_status=19,
                                  native_status_name="CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH")),
                              ("allocation-failed-unexhausted", failure(
                                  stage="execution", refusal_class="resource_limit", native_status=17,
                                  native_status_name="CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED", sqlstate="53200"))):
            result = sx_run(directory, label, [json.dumps(record)], 5)
            self.assertIsNone(result["failure"], label)
            self.assertIn("malformed failure record", result["error"], label)
            row = self.run_and_report(self.engine(5, result["failure"]))
            self.assertEqual(row["outcome"], "crash", label)
        known = failure() | {"added_in_a_later_release": 1}
        self.assertEqual(sx_run(directory, "extra-key", [json.dumps(known)], 5)["failure"], known)

    def test_scalar_causes_reject_corrupted_owner_payloads(self):
        payload = {"mode": "Equality", "reason": "NoCommonType", "index": None, "types": [{"kind": "Boolean"}, {"kind": "Int64"}], "construction": None}
        record = failure(stage="sql_compilation", layer="frontend", native_status=None, native_status_name=None,
                         sql_code="TypeMismatch", refusal_class=None, sqlstate=None, deciding_origin="coercion",
                         deciding_code="TypeMismatch", deciding_subject=None, deciding_source=None, deciding_payload=payload)
        self.assertIsNone(run.record_problem(record))
        for changes in ({"mode": "Unknown"}, {"reason": "Opaque"}, {"construction": "ResourceLimit"}, {"index": True}, {"index": 2},
                        {"types": [{"kind": "Decimal", "detail": {"precision": 39, "scale": 0}}]},
                        {"types": [{"kind": "Int64", "extra": 1}]}, {"extra": 1}):
            self.assertIsNotNone(run.record_problem(record | {"deciding_payload": payload | changes}), changes)
        for changes in ({"sql_code": "Unsupported"}, {"refusal_class": "unsupported_meaning"},
                        {"deciding_subject": {"Text": "x"}}, {"deciding_code": "Unknown"}, {"native_status": 25}):
            self.assertIsNotNone(run.record_problem(record | changes), changes)
        resource = record | {"deciding_code": "ResourceLimit", "sql_code": "LimitExceeded", "refusal_class": "resource_limit", "sqlstate": "54000",
                             "deciding_payload": payload | {"reason": "Allocation", "index": 0, "construction": "ResourceLimit"}}
        self.assertIsNone(run.record_problem(resource), resource)
        self.assertIsNotNone(run.record_problem(resource | {"deciding_payload": {key: value for key, value in resource["deciding_payload"].items() if key != "construction"}}))
        self.assertIsNotNone(run.record_problem(resource | {"deciding_payload": resource["deciding_payload"] | {"construction": None}}))
        vector = resource | {"deciding_payload": resource["deciding_payload"] | {"index": None, "construction": None}}
        self.assertIsNone(run.record_problem(vector), vector)

        self.assertIsNotNone(run.record_problem(resource | {"deciding_payload": resource["deciding_payload"] | {"construction": "MalformedParts"}}))
        self.assertIsNotNone(run.record_problem(resource | {"deciding_payload": resource["deciding_payload"] | {"index": None}}))
        for code, refusal in (("MalformedParts", None), ("PrecisionOrScaleOutOfBounds", "unsupported_meaning")):
            decimal = record | {"deciding_origin": "decimal", "deciding_code": code, "deciding_payload": {},
                                "sql_code": "Unsupported", "refusal_class": refusal, "sqlstate": "0A000" if refusal else None}
            self.assertIsNone(run.record_problem(decimal), decimal)
            self.assertIsNotNone(run.record_problem(decimal | {"deciding_payload": {"detail": "pretend binder"}}))

    def test_common_causes_override_coarse_sql_classes_and_reject_corruption(self) -> None:
        capability = failure(stage="sql_compilation", layer="frontend", native_status=None,
                             native_status_name=None, sql_code="Unsupported", deciding_origin="binder",
                             deciding_code="UnsupportedSemanticProperty", deciding_subject={"Node": {"Expression": 2}},
                             deciding_source={"adapter": "spatial-sql/postgresql17", "location": "byte:7"},
                             deciding_payload={"detail": "XYZ area"})
        error = capability | {"sql_code": "Binder", "deciding_code": "TypeMismatch",
                              "refusal_class": None, "sqlstate": None}
        builder = error | {"sql_code": None, "stage": "source_binding", "layer": "planner",
                           "deciding_origin": "builder", "deciding_code": "MissingInput",
                           "deciding_subject": None, "deciding_source": None, "deciding_payload": {"input": "missing"}}
        for record, layer in ((capability, "sql-frontend"), (error, "binder"), (builder, "planner")):
            self.assertIsNone(run.record_problem(record), record)
            self.assertEqual(run.admission_layer(record), layer)
            self.assertIsNone(run.record_problem(record | {"future_additive_key": {"x": 1}}))
            for key in ("deciding_origin", "deciding_code", "deciding_subject", "deciding_source", "deciding_payload"):
                self.assertIsNotNone(run.record_problem({k: v for k, v in record.items() if k != key}))
        for changes in ({"deciding_origin": "sql"}, {"deciding_origin": "builder"}, {"deciding_code": "Unknown"},
                        {"deciding_code": None}, {"deciding_subject": None}, {"deciding_subject": {}},
                        {"deciding_subject": {"Node": {"Field": 2}}}, {"deciding_subject": {"Node": {}}},
                        {"deciding_subject": {"Node": {"Relation": 0, "Expression": 1}}},
                        {"deciding_subject": {"Node": "X"}}, {"deciding_subject": {"Field": True}},
                        {"deciding_subject": {"Field": -1}}, {"deciding_subject": {"Field": 0x100000000}},
                        {"deciding_subject": {"Expression": 2, "Text": "x"}},
                        {"deciding_source": {"adapter": "sql"}}, {"deciding_source": {"adapter": 2, "location": "x"}},
                        {"deciding_source": {"adapter": "sql", "location": "x", "unknown": 1}},
                        {"deciding_payload": None}, {"deciding_payload": {}}, {"deciding_payload": {"detail": 2}},
                        {"deciding_payload": {"detail": "x", "unknown": 1}}, {"refusal_class": "unsupported_meaning"},
                        {"sqlstate": "22000"}, {"sql_code": "Syntax"}, {"native_status": 25},
                        {"deciding_origin": None}):
            self.assertIsNotNone(run.record_problem(capability | changes), changes)
        for subject in ({"Node": "Root"}, {"Node": {"Relation": 0}}, {"Relation": 0}, {"Expression": 1},
                        {"Field": 2}, {"Field": 0xffffffff}, {"Occurrence": 3}, {"Text": "parameter"}):
            self.assertIsNone(run.record_problem(error | {"deciding_subject": subject}))
        for changes in ({"deciding_subject": {"Text": "x"}}, {"deciding_source": {"adapter": "x", "location": "x"}},
                        {"deciding_payload": {"input": 1}}, {"sql_code": "Binder"}, {"layer": "native"}):
            self.assertIsNotNone(run.record_problem(builder | changes), changes)
        self.assertIsNotNone(run.record_problem(error | {"sqlstate": "0A000"}))
        self.assertIsNotNone(run.record_problem(error | {"refusal_class": "missing_capability"}))
        ranged = error | {"deciding_code": "NumericValueOutOfRange", "sql_code": "NumericValueOutOfRange", "sqlstate": "22003"}
        for record in (ranged, ranged | {"sql_code": None, "stage": "source_binding", "layer": "planner"}):
            self.assertIsNone(run.record_problem(record))
            self.assertIsNotNone(run.record_problem(record | {"sqlstate": None}))
        for coarse, state in (("Unsupported", "0A000"), ("DivisionByZero", "22012"),
                              ("LimitExceeded", "54000"), ("MissingDeclaration", None)):
            for value in (None, state):
                self.assertIsNotNone(run.record_problem(error | {"sql_code": coarse, "sqlstate": value}))
        self.assertIsNotNone(run.record_problem(builder | {"stage": None, "layer": None}))
        self.assertIsNotNone(run.record_problem(builder | {"stage": "sql_compilation", "layer": "frontend",
                                                          "sql_code": "Binder"}))
        self.assertIsNotNone(run.record_problem({}))

    def test_valid_records_of_each_kind_are_accepted(self) -> None:
        frontend = failure(stage="sql_compilation", layer="frontend", refusal_class=None, native_status=None,
                           native_status_name=None, sql_code="TypeMismatch", sqlstate=None)
        exhausted = failure(stage="execution", refusal_class="resource_limit", native_status=17,
                            native_status_name="CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED", sqlstate="53200",
                            device_memory_exhausted=True)
        host_exhausted = failure(stage="input_load", refusal_class="resource_limit", native_status=32,
                                 native_status_name="CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED", sqlstate="53200",
                                 host_memory_exhausted=True)
        refused_sql = frontend | {"sql_code": "Unsupported", "refusal_class": "unsupported_meaning",
                                  "sqlstate": "0A000"}
        limited_sql = frontend | {"sql_code": "LimitExceeded", "refusal_class": "resource_limit",
                                  "sqlstate": "54000"}
        out_of_range = frontend | {"sql_code": "DatetimeValueOutOfRange", "sqlstate": "22008"}
        backend_mismatch = failure(native_status=19, native_status_name="CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH")
        internal = failure(refusal_class=None, native_status=18, native_status_name="CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE",
                           sqlstate="XX000")
        for record in (failure(), frontend, exhausted, host_exhausted, refused_sql, limited_sql, out_of_range,
                       backend_mismatch, internal,
                       bootstrap_failure(), conflict_failure()):
            self.assertIsNone(run.record_problem(record), record)

    def test_status_and_sql_code_tables_are_readable(self) -> None:
        self.assertEqual(run.cugeo_geometry_cudf_statuses()["CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE"], 25)
        self.assertIn("Binder", run.sql_codes())

    def test_dataframe_stage_accepts_common_causes_and_rejects_sql_codes(self) -> None:
        frontend = failure(stage="dataframe_compilation", layer="frontend", refusal_class=None,
                           native_status=None, native_status_name=None, sql_code=None, sqlstate=None)
        self.assertIsNone(run.record_problem(frontend))
        builder = frontend | {"deciding_origin": "builder", "deciding_code": "MissingInput",
                              "deciding_payload": {"input": "absent"}}
        binder = frontend | {"deciding_origin": "binder", "deciding_code": "TypeMismatch",
                             "deciding_subject": {"Node": "Root"},
                             "deciding_payload": {"detail": "invalid projection"}}
        for record in (builder, binder):
            self.assertIsNone(run.record_problem(record))
            for sql_code in run.sql_codes():
                self.assertIsNotNone(run.record_problem(record | {"sql_code": sql_code}))

    def test_native_statuses_and_sql_codes_take_their_table_rows(self) -> None:
        self.assertEqual(run.native_status_failure("CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE"),
                         ("missing_capability", "0A000", False, False))
        self.assertEqual(run.native_status_failure("CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH"),
                         ("missing_capability", "0A000", False, False))
        self.assertEqual(run.native_status_failure("CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED"), ("resource_limit", "53000", True, False))
        self.assertEqual(run.native_status_failure("CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED"), ("resource_limit", "53200", True, False))
        self.assertEqual(run.native_status_failure("CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED"),
                         ("resource_limit", "53200", False, True))
        self.assertEqual(run.native_status_failure("CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE"), (None, "XX000", False, False))
        self.assertEqual(run.native_status_failure("CUGEO_GEOMETRY_CUDF_DATA_CONTRACT"), (None, None, False, False))
        self.assertEqual(run.sql_code_failure("LimitExceeded"), ("resource_limit", "54000"))
        self.assertEqual(run.sql_code_failure("Unsupported"), ("unsupported_meaning", "0A000"))
        self.assertEqual(run.sql_code_failure("DivisionByZero"), (None, "22012"))
        self.assertEqual(run.sql_code_failure("Syntax"), (None, None))

    def test_the_documented_record_is_a_valid_query_record(self) -> None:
        record = documented_record()
        self.assertIsNone(run.record_problem(record))
        self.assertEqual(set(record), set(run.RECORD_FIELDS))
        self.assertEqual(run.KIND_EXIT_STATUS[record["kind"]], 5)
        self.assertEqual(run.admission_layer(record), "native")

    def test_a_failure_without_a_query_layer_is_a_crash(self) -> None:
        row = self.run_and_report(self.engine(101, None))
        self.assertEqual((row["outcome"], row["layer"]), ("crash", ""))
        row = self.run_and_report(self.engine(4, bootstrap_failure()))
        self.assertEqual((row["outcome"], row["layer"]), ("crash", ""))


class SkipTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        root = Path(self.dir.name)
        self.cases = root / "cases"
        d = self.cases / "mutate-q1" / "q1-slow"
        d.mkdir(parents=True)
        (d / "query.sql").write_text("SELECT 1 FROM trip\n")
        (d / "case.toml").write_text('parent = "Q1"\nclass = "param"\n\n[compare]\noracle = "none"\n\n'
                                     '[run]\nskip = { sf1 = "too slow at SF1" }\n')
        self.out = root / "out"
        patcher = mock.patch.object(run, "CASES", self.cases)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_run_skips_the_named_scale_without_running(self) -> None:
        args = argparse.Namespace(out=str(self.out), refs=None, bin_dir=None, cases=None, scale=["sf1"],
                                  rerun=False, include_skipped=False, no_ref=True, ref_timeout=1, timeout=1,
                                  sx_arg=[], route="default", tier=None)
        stdout = io.StringIO()
        with mock.patch.dict(os.environ, {"CUGEO_GEOMETRY_CUDF_LIBRARY": "/nonexistent"}), \
                mock.patch.object(run, "run_engine", side_effect=AssertionError("ran a skipped case")), \
                contextlib.redirect_stdout(stdout):
            run.cmd_run(args)
        self.assertEqual(stdout.getvalue().strip(), "sf1\tq1-slow\tskipped\ttoo slow at SF1")

    def test_report_emits_and_counts_the_skip(self) -> None:
        (self.out / "runs" / "sf1").mkdir(parents=True)
        args = argparse.Namespace(out=str(self.out), scale=["sf1"], cases=None, output=None, gate=True, differential=False,
                                  update_pins=False, tier=None)
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            self.assertEqual(run.cmd_report(args), 0)
        lines = (self.out / "results.tsv").read_text().splitlines()
        row = dict(zip(run.RESULT_COLUMNS, lines[1].split("\t")))
        self.assertEqual((row["case_id"], row["scale"], row["outcome"], row["detail"]),
                         ("q1-slow", "sf1", "skipped", "too slow at SF1"))
        self.assertIn("sf1\tskipped\t1", stdout.getvalue())


class ReportGateTests(unittest.TestCase):
    """report --gate fails on every outcome that is not a graded pass or an honest skip."""

    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        root = Path(self.dir.name)
        self.cases = root / "cases"
        self.out = root / "out"
        (self.out / "runs" / "sf1").mkdir(parents=True)
        patcher = mock.patch.object(run, "CASES", self.cases)
        patcher.start()
        self.addCleanup(patcher.stop)

    def add_case(self, cid: str, oracle: str = "duckdb", admission: str = "") -> None:
        d = self.cases / "novel" / cid
        d.mkdir(parents=True)
        (d / "query.sql").write_text("SELECT 1 FROM trip\n")
        (d / "case.toml").write_text(f'parent = "none"\nclass = "novel"\n{admission}\n[compare]\n'
                                     f'oracle = "{oracle}"\n')

    def add_run(self, cid: str, status: str, rc: int = 0, error: str = "", layer: str = "",
                profile: list[dict] | None = None) -> None:
        """A run of `cid`; with `profile`, its stderr holds these cugeo-geometry-query profile events."""
        engine = {"rc": rc, "e2e_ms": 1.0, "wall_ms": 2.0, "error": error}
        if profile is not None:
            err = self.out / "runs" / "sf1" / f"{cid}.err"
            err.write_text("".join(json.dumps({"cugeo_geometry_cudf_query_profile": 1} | event) + "\n" for event in profile))
            engine["err"] = str(err)
        meta = {"case": {"id": cid, "family": "novel", "parent": "none", "class": "novel"}, "scale": "sf1",
                "attempt": "", "started": "2026-10-07T00:00:00", "status": status, "detail": status,
                "engine": engine, "rows": 1, "ref_rows": 1,
                "ref_engine": "duckdb", "ref_ms": 1.0, "layer": layer}
        (self.out / "runs" / "sf1" / f"{cid}.meta.json").write_text(json.dumps(meta))

    def gate(self) -> tuple[int, str]:
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            failures = run.cmd_report(argparse.Namespace(out=str(self.out), scale=["sf1"], cases=None, output=None, gate=True,
                                                         differential=False, update_pins=False, tier=None))
        return failures, stdout.getvalue()

    def peak_run(self, cid: str, peak: int, limit: int) -> None:
        self.add_case(cid)
        self.add_run(cid, "ok", profile=[{"stage": "bootstrap", "device_memory_limit_bytes": limit},
                                         {"stage": "device_memory", "peak_bytes": peak // 2},
                                         {"stage": "device_memory", "peak_bytes": peak}])

    def test_a_device_peak_above_the_headroom_fraction_warns_and_at_or_below_it_does_not(self) -> None:
        limit = 10 << 30
        self.peak_run("above", 9 * (1 << 30) + 1, limit)
        self.peak_run("boundary", 9 * (1 << 30), limit)
        self.peak_run("below", 1 << 30, limit)
        failures, out = self.gate()
        self.assertEqual(failures, 0, out)
        warnings = [line for line in out.splitlines() if line.startswith("WARN ")]
        self.assertEqual(warnings, ["WARN sf1 above: device peak 9.00 GiB of 10.00 GiB limit (90.0%), above 90%"])

    def test_a_run_without_a_device_memory_limit_has_no_headroom_warning(self) -> None:
        self.peak_run("unlimited", 9 << 30, 0)
        self.add_case("bare")
        self.add_run("bare", "ok", profile=[{"stage": "device_memory", "peak_bytes": 9 << 30}])
        failures, out = self.gate()
        self.assertEqual((failures, [line for line in out.splitlines() if line.startswith("WARN ")]), (0, []))

    def test_a_run_that_took_an_out_of_memory_retry_warns_naming_it(self) -> None:
        self.add_case("retried")
        self.add_run("retried", "ok", profile=[{"stage": "reclaim_retry"}, {"stage": "reclaim_retry"},
                                               {"stage": "partition_fallback"}, {"stage": "select"}])
        self.add_case("clean")
        self.add_run("clean", "ok", profile=[{"stage": "select"}])
        failures, out = self.gate()
        self.assertEqual(failures, 0, out)
        self.assertEqual([line for line in out.splitlines() if line.startswith("WARN ")],
                         ["WARN sf1 retried: out-of-memory retry: reclaim_retry x2, partition_fallback x1"])

    def retry_warnings(self, *profile: dict) -> list[str]:
        if not (self.cases / "novel/a").exists():
            self.add_case("a")
        self.add_run("a", "ok", profile=list(profile))
        failures, out = self.gate()
        self.assertEqual(failures, 0, out)
        return [line for line in out.splitlines() if line.startswith("WARN ")]

    def test_a_counter_of_work_run_again_after_a_refusal_warns_when_positive_and_not_at_zero(self) -> None:
        counters = ("refused_batches", "input_reclaims", "point_metric_capacity_retries", "knn_join_capacity_retries",
                    "room_retries", "group_splits", "area_splits")
        self.assertEqual(sorted(run.OOM_RETRY_COUNTERS), sorted(counters))
        for counter in counters:
            stage = "parquet_filtered_read" if counter == "refused_batches" else "operator"
            with self.subTest(counter=counter):
                self.assertEqual(self.retry_warnings({"stage": stage, counter: 0}), [])
                self.assertEqual(self.retry_warnings({"stage": stage, counter: 2}, {"stage": stage, counter: 1}),
                                 [f"WARN sf1 a: out-of-memory retry: {counter} x3"])

    def test_counters_of_planned_splitting_are_not_retries(self) -> None:
        self.assertEqual(self.retry_warnings({"stage": "aggregate", "splits": 3},
                                             {"stage": "operator", "spatial_join_classify_splits": 2}), [])

    def test_only_an_allocation_eviction_counts_as_a_retry(self) -> None:
        self.assertEqual(self.retry_warnings({"stage": "prepared_eviction", "trigger": "child"},
                                             {"stage": "prepared_eviction", "trigger": "attempt"}), [])
        self.assertEqual(self.retry_warnings({"stage": "prepared_eviction", "trigger": "allocation"}),
                         ["WARN sf1 a: out-of-memory retry: prepared_eviction x1"])

    def test_a_warned_row_still_passes_the_gate(self) -> None:
        self.peak_run("tight", 10 << 30, 10 << 30)
        failures, out = self.gate()
        self.assertEqual(failures, 0, out)
        self.assertIn("WARN sf1 tight:", out)
        self.assertIn("gate: 0 failing of 1 rows", out)

    def test_graded_passes_and_a_declared_missing_oracle_pass(self) -> None:
        self.add_case("a")
        self.add_run("a", "ok")
        self.add_case("b", oracle="none")
        self.add_run("b", "ref-unavailable")
        self.assertEqual(self.gate()[0], 0)

    def test_wrong_crash_and_hang_fail(self) -> None:
        for cid, status in (("w", "wrong"), ("c", "crash"), ("h", "hang")):
            self.add_case(cid)
            self.add_run(cid, status, rc=0 if status == "wrong" else 124)
        failures, out = self.gate()
        self.assertEqual(failures, 3)
        self.assertIn("FAIL sf1 w (wrong)", out)

    def test_a_missing_reference_fails(self) -> None:
        self.add_case("a")
        self.add_run("a", "ref-unavailable")
        failures, out = self.gate()
        self.assertEqual(failures, 1)
        self.assertIn("(missing reference)", out)

    def test_a_case_without_an_attempt_fails(self) -> None:
        self.add_case("a")
        failures, out = self.gate()
        self.assertEqual(failures, 1)
        self.assertIn("(not-run)", out)

    def test_a_new_refusal_fails_and_a_recorded_one_passes(self) -> None:
        self.add_case("new", admission='[admission]\noutcome = "admit"\n')
        self.add_run("new", "rejected", rc=5, layer="planner")
        self.add_case("unrecorded")
        self.add_run("unrecorded", "rejected", rc=5, layer="planner")
        self.add_case("kept", admission='[admission]\noutcome = "reject"\nlayer = "planner"\n')
        self.add_run("kept", "rejected", rc=5, layer="planner")
        failures, out = self.gate()
        self.assertEqual(failures, 2, out)
        self.assertIn("FAIL sf1 new (admission changed)", out)
        self.assertIn("FAIL sf1 unrecorded (unrecorded refusal)", out)

    def test_a_new_admission_fails(self) -> None:
        self.add_case("a", admission='[admission]\noutcome = "reject"\nlayer = "planner"\n')
        self.add_run("a", "ok")
        self.assertEqual(self.gate()[0], 1)

    def test_without_scales_the_report_covers_every_scale_directory(self) -> None:
        self.add_case("a")
        self.add_run("a", "ok")
        (self.out / "runs" / "sf10").mkdir()
        (self.out / "runs" / "notes").write_text("")
        with contextlib.redirect_stdout(io.StringIO()):
            run.cmd_report(argparse.Namespace(out=str(self.out), scale=None, cases=None, output=None, gate=False,
                                              differential=False, update_pins=False, tier=None))
        rows = [dict(zip(run.RESULT_COLUMNS, line.split("\t")))
                for line in (self.out / "results.tsv").read_text().splitlines()[1:]]
        self.assertEqual([(r["case_id"], r["scale"], r["outcome"]) for r in rows],
                         [("a", "sf1", "ok-fast"), ("a", "sf10", "not-run")])

    def test_without_gate_the_report_never_fails(self) -> None:
        self.add_case("a")
        self.add_run("a", "wrong")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(run.cmd_report(argparse.Namespace(out=str(self.out), scale=["sf1"], cases=None, output=None,
                                                               gate=False, differential=False, update_pins=False,
                                                               tier=None)), 0)


class CompareCommandTests(unittest.TestCase):
    def setUp(self) -> None:
        patch_reference_roots(self)

    def regrade(self, status: str, version: str | None = None, detail: str = "graded earlier",
                cache: str = "current", ours: str = "1") -> dict:
        """Runs compare on one run arriving with `status` and `detail`, against a cached reference that is
        `cache`: "current" (computed under DuckDB `version`, default the declared one), "unreadable" or
        "missing"; the run's one value is `ours`, the reference's is 1; returns the regraded meta."""
        root = Path(tempfile.mkdtemp())
        self.addCleanup(__import__("shutil").rmtree, root)
        d = root / "cases" / "novel" / "c"
        d.mkdir(parents=True)
        (d / "query.sql").write_text("SELECT x FROM trip\n")
        (d / "case.toml").write_text('parent = "none"\nclass = "novel"\n\n[compare]\noracle = "duckdb"\n')
        out, refs = root / "out", root / "refs"
        rdir = out / "runs" / "sf1"
        rdir.mkdir(parents=True)
        (rdir / "c.tsv").write_text(f"x\n{ours}\n")
        (rdir / "c.err").write_text("")
        meta = {"case": {"id": "c"}, "scale": "sf1", "status": status, "detail": detail,
                "engine": {"rc": 0, "tsv": str(rdir / "c.tsv"), "err": str(rdir / "c.err")}}
        (rdir / "c.meta.json").write_text(json.dumps(meta))
        with mock.patch.object(run, "CASES", root / "cases"):
            c = run.load_cases(None)[0]
            (refs / "sf1").mkdir(parents=True)
            identity = run.reference_identity(c, "sf1", c["ref_sql"], ["duckdb"])
            if version:
                identity["versions"]["duckdb"] = identity["versions"]["duckdb"] | {"duckdb": version}
            if cache != "missing":
                (refs / "sf1" / "c.json").write_text(
                    "" if cache == "unreadable" else json.dumps({"reference": identity, "engine": "duckdb",
                                                                 "columns": ["x"], "rows": [[["int", 1]]]}))
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                run.cmd_compare(argparse.Namespace(out=str(out), refs=str(refs), scale=["sf1"], cases=None,
                                                   ref_timeout=1))
        return json.loads((rdir / "c.meta.json").read_text())

    def test_every_finished_run_is_regraded_against_the_cached_reference(self) -> None:
        self.assertEqual(self.regrade("wrong")["status"], "ok")

    def test_a_passing_verdict_without_a_current_reference_becomes_ref_unavailable(self) -> None:
        for status in ("ok", "wrong"):
            meta = self.regrade(status, version="0.0.0")
            self.assertEqual(meta["status"], "ref-unavailable", status)
            self.assertIn("stale", meta["detail"])

    NO_REF = "reference not computed (--no-ref)"

    def test_a_no_ref_run_graded_against_a_stale_entry_reports_the_stale_entry(self) -> None:
        meta = self.regrade("ref-unavailable", version="0.0.0", detail=self.NO_REF)
        self.assertEqual(meta["status"], "ref-unavailable")
        self.assertIn("c.json is stale", meta["detail"])
        self.assertIn("not recomputed (--no-ref)", meta["detail"])

    def test_a_no_ref_run_graded_against_an_unreadable_entry_reports_the_unreadable_entry(self) -> None:
        meta = self.regrade("ref-unavailable", detail=self.NO_REF, cache="unreadable")
        self.assertEqual(meta["status"], "ref-unavailable")
        self.assertIn("c.json is unreadable", meta["detail"])

    def test_a_no_ref_run_graded_against_a_missing_entry_reports_the_workstation_s_outcome(self) -> None:
        for arrived in (self.NO_REF, "duckdb rc=1: reference failed on the host"):
            meta = self.regrade("ref-unavailable", detail=arrived, cache="missing")
            self.assertEqual((meta["status"], meta["detail"], meta.get("ref_status")),
                             ("ref-unavailable", self.NO_REF, "ref-unavailable"), arrived)

    def test_a_no_ref_run_graded_against_a_current_entry_is_graded_against_it(self) -> None:
        self.assertEqual(self.regrade("ref-unavailable", detail=self.NO_REF)["status"], "ok")
        wrong = self.regrade("ref-unavailable", detail=self.NO_REF, ours="2")
        self.assertEqual(wrong["status"], "wrong")


class SelectedCaseGradeTests(unittest.TestCase):
    """compare and report --gate grade a run of selected cases on the selection, as the workstation grades a
    fetched run started with --cases: the corpus holds a, b, c and r; the run holds only a and c, from a host run
    with --no-ref, and the reference cache holds a's current answer. Only r records an expected planner refusal."""

    NO_REF = "reference not computed (--no-ref)"

    def setUp(self) -> None:
        patch_reference_roots(self)
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root)
        self.cases, self.out, self.refs = root / "cases", root / "out", root / "refs"
        refusal = '[admission]\noutcome = "reject"\nlayer = "planner"\n'
        for cid, oracle, admission in (("a", "duckdb", ""), ("b", "duckdb", ""), ("c", "none", ""),
                                       ("r", "duckdb", refusal)):
            d = self.cases / "novel" / cid
            d.mkdir(parents=True)
            (d / "query.sql").write_text("SELECT x FROM trip\n")
            (d / "case.toml").write_text(f'parent = "none"\nclass = "novel"\n{admission}\n[compare]\n'
                                         f'oracle = "{oracle}"\n')
        patcher = mock.patch.object(run, "CASES", self.cases)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.add_run("a")
        self.add_run("c")
        self.write_reference("a")

    def add_run(self, cid: str, scale: str = "sf1", **fields) -> None:
        """A host run of `cid` with --no-ref that finished (rc 0), unless `fields` override its meta."""
        runs = self.out / "runs" / scale
        runs.mkdir(parents=True, exist_ok=True)
        (runs / f"{cid}.tsv").write_text("x\n1\n")
        (runs / f"{cid}.err").write_text("")
        meta = {"case": {"id": cid, "family": "novel", "parent": "none", "class": "novel"}, "scale": scale,
                "attempt": "", "started": "2026-10-07T00:00:00", "status": "ref-unavailable", "detail": self.NO_REF,
                "engine": {"rc": 0, "e2e_ms": 1.0, "wall_ms": 2.0, "error": "", "tsv": str(runs / f"{cid}.tsv"),
                           "err": str(runs / f"{cid}.err")},
                "rows": 1, "ref_rows": None, "ref_engine": "", "ref_ms": None, "layer": ""}
        (runs / f"{cid}.meta.json").write_text(json.dumps(meta | fields))

    def write_reference(self, cid: str) -> None:
        [case] = run.load_cases([cid])
        (self.refs / "sf1").mkdir(parents=True, exist_ok=True)
        identity = run.reference_identity(case, "sf1", case["ref_sql"], ["duckdb"])
        (self.refs / "sf1" / f"{cid}.json").write_text(json.dumps(
            {"reference": identity, "engine": "duckdb", "columns": ["x"], "rows": [[["int", 1]]]}))

    def grade(self, selection: list[str] | None, scale: str = "sf1") -> tuple[int, int, str]:
        """compare then report --gate at `scale` over `selection` (None: the whole corpus); returns compare's exit
        status (0 when it returns, else its SystemExit code, 1 for a message), which the grade of a fetched run
        fails on, the gate's failure count and the output."""
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()):
            try:
                run.cmd_compare(argparse.Namespace(out=str(self.out), refs=str(self.refs), scale=[scale],
                                                   cases=selection, ref_timeout=1))
                compared = 0
            except SystemExit as stop:
                compared = stop.code if isinstance(stop.code, int) else 1 if stop.code else 0
            failures = run.cmd_report(argparse.Namespace(out=str(self.out), scale=[scale], cases=selection,
                                                         output=None, gate=True, differential=False,
                                                         update_pins=False, tier=None))
        return compared, failures, stdout.getvalue()

    def reported(self) -> list[str]:
        lines = (self.out / "results.tsv").read_text().splitlines()[1:]
        return [dict(zip(run.RESULT_COLUMNS, line.split("\t")))["case_id"] for line in lines]

    def test_a_selected_case_that_matches_its_reference_passes_and_no_other_case_is_graded(self) -> None:
        compared, failures, out = self.grade(["a"])
        self.assertEqual((compared, failures), (0, 0), out)
        self.assertEqual(self.reported(), ["a"])

    def test_a_selected_case_without_a_run_fails(self) -> None:
        compared, failures, out = self.grade(["a", "b"])
        self.assertEqual((compared, failures), (1, 1), out)
        self.assertIn("FAIL sf1 b (not-run)", out)
        self.assertEqual(self.reported(), ["a", "b"])

    def test_a_selected_case_without_a_current_reference_fails(self) -> None:
        (self.refs / "sf1" / "a.json").unlink()
        compared, failures, out = self.grade(["a"])
        self.assertEqual((compared, failures), (0, 2), out)
        self.assertIn("FAIL sf1 a (missing reference)", out)
        self.assertEqual(self.reported(), ["a"])

    def test_a_selection_none_of_whose_cases_was_compared_against_a_reference_fails(self) -> None:
        compared, failures, out = self.grade(["c"])
        self.assertEqual((compared, failures), (0, 1), out)
        self.assertIn("FAIL sf1: no selected case was compared against a reference", out)
        self.assertEqual(self.reported(), ["c"])

    REJECTED = {"status": "rejected", "detail": "planner refusal", "layer": "planner",
                "engine": {"rc": 5, "e2e_ms": 1.0, "wall_ms": 2.0, "error": "refused"}}

    def test_a_selection_of_expected_rejections_does_not_count_a_cached_reference_as_a_comparison(self) -> None:
        self.add_run("r", **self.REJECTED, ref_status="ok", ref_rows=1)
        self.write_reference("r")
        compared, failures, out = self.grade(["r"])
        self.assertEqual((compared, failures), (0, 1), out)
        self.assertIn("FAIL sf1: no selected case was compared against a reference", out)
        self.assertEqual(self.reported(), ["r"])

    def test_a_selected_run_comparing_nothing_fails_at_sf100_and_is_timing_only_at_sf1000(self) -> None:
        for scale, failing in (("sf100", 1), ("sf1000", 0)):
            with self.subTest(scale):
                for cid in ("a", "b", "c"):
                    self.add_run(cid, scale)
                self.add_run("r", scale, **self.REJECTED)
                compared, failures, out = self.grade(["c"], scale)
                self.assertEqual((compared, failures), (0, failing), out)
                if failing:
                    self.assertIn(f"FAIL {scale}: no selected case was compared against a reference", out)
                else:
                    self.assertIn(f"{scale} c: not compared: no {scale} reference", out)
                    self.assertNotIn("was compared", out)
                self.assertEqual(self.reported(), ["c"])
                compared, failures, out = self.grade(None, scale)
                self.assertEqual((compared, failures), (0, 0), out)
                self.assertEqual(self.reported(), ["a", "b", "c", "r"])

    def test_without_a_selection_every_corpus_case_is_graded(self) -> None:
        compared, failures, out = self.grade(None)
        self.assertEqual((compared, failures), (1, 2), out)
        self.assertIn("FAIL sf1 b (not-run)", out)
        self.assertIn("FAIL sf1 r (not-run)", out)
        self.assertEqual(self.reported(), ["a", "b", "c", "r"])


class EnvironmentCheckTests(unittest.TestCase):
    """check_environment and `ref`: the versions the sedona-spatialbench environment runs against the declared ones."""

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.sedona = Path(directory.name)
        (self.sedona / ".venv").mkdir()
        patcher = mock.patch.object(run, "SEDONA", self.sedona)
        patcher.start()
        self.addCleanup(patcher.stop)
        run.check_environment.cache_clear()
        self.addCleanup(run.check_environment.cache_clear)
        self.declared = run.declared_versions(run.SEDONA_ENV)

    def probe(self, **running) -> mock.Mock:
        """A version probe that reports the declared versions with `running` (engine: {part: version}) merged in."""
        versions = {engine: parts | running.get(engine, {}) for engine, parts in self.declared.items()}
        return mock.Mock(returncode=0, stdout=json.dumps(versions), stderr="")

    def test_the_declared_versions_pass(self) -> None:
        with mock.patch.object(run.subprocess, "run", return_value=self.probe()) as ran:
            self.assertIsNone(run.check_environment())
        self.assertIn(run.VERSION_PROBE, ran.call_args.args[0])

    def test_a_mismatched_version_is_refused_naming_it(self) -> None:
        for engine, part in (("duckdb", "duckdb"), ("duckdb", "spatial"), ("sedonadb", "sedonadb")):
            with self.subTest(part=part), mock.patch.object(run.subprocess, "run",
                                                             return_value=self.probe(**{engine: {part: "9.9.9"}})), \
                    self.assertRaises(SystemExit) as refused:
                run.check_environment()
            self.assertIn(f"{engine} {part}: declared {self.declared[engine][part]}, running 9.9.9",
                          str(refused.exception.code))

    def test_a_failed_probe_is_refused(self) -> None:
        failed = mock.Mock(returncode=1, stdout="", stderr="ModuleNotFoundError: No module named 'sedonadb'\n")
        with mock.patch.object(run.subprocess, "run", return_value=failed), self.assertRaises(SystemExit) as refused:
            run.check_environment()
        self.assertIn("No module named 'sedonadb'", str(refused.exception.code))

    def test_computing_a_reference_refuses_a_mismatched_environment_before_any_engine(self) -> None:
        refs = self.sedona / "refs"
        case = {"id": "c", "class": "novel", "expect": "", "ref_sql": "SELECT 1", "ref_engine": "sedonadb,duckdb",
                "tables": {}}
        with mock.patch.object(run.subprocess, "run", return_value=self.probe(sedonadb={"sedonadb": "9.9.9"})) as ran, \
                self.assertRaises(SystemExit) as refused:
            run.reference(case, "sf1", refs, 1, True)
        self.assertIn(f"sedonadb sedonadb: declared {self.declared['sedonadb']['sedonadb']}, running 9.9.9",
                      str(refused.exception.code))
        self.assertEqual([call.args[0][-1] for call in ran.call_args_list], [run.VERSION_PROBE])
        self.assertFalse((refs / "sf1" / "c.json").exists())
        self.assertFalse((refs / "sf1" / "c.fail").exists())

    def test_ref_refuses_a_mismatched_environment_before_any_reference(self) -> None:
        out = self.sedona / "out"
        args = argparse.Namespace(out=str(out), refs=None, scale=["sf1"], cases=None, ref_timeout=1)
        with mock.patch.object(run.subprocess, "run", return_value=self.probe(duckdb={"duckdb": "1.0.0"})) as ran, \
                self.assertRaises(SystemExit) as refused:
            run.cmd_ref(args)
        self.assertIn("duckdb duckdb: declared", str(refused.exception.code))
        self.assertEqual(ran.call_count, 1)
        self.assertFalse(out.exists())


class ReferenceCacheTests(unittest.TestCase):
    """reference() over its cache: one self-identifying JSON entry per stem, `<stem>.json` or `<stem>.fail`."""

    ANSWER = {"engine": "duckdb", "elapsed_s": 0.0, "columns": ["x"], "rows": [[["int", 1]]]}
    OLD_ANSWER = {"engine": "duckdb", "elapsed_s": 0.0, "columns": ["x"], "rows": [[["int", 0]]]}

    def setUp(self) -> None:
        patch_reference_roots(self)
        for name, patch in (("scoped", {"side_effect": started_scope}), ("cap_owner", {"return_value": "scope"})):
            patcher = mock.patch.object(run, name, **patch)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.refs = Path(self.dir.name) / "refs"
        self.rdir = self.refs / "sf1"
        self.rdir.mkdir(parents=True)
        self.case = {"id": "c", "class": "novel", "expect": "", "ref_sql": "SELECT 1", "ref_engine": "sedonadb,duckdb",
                     "tables": {}}
        self.entry("c.json", **self.ANSWER)

    FAILED = ("sedonadb", "duckdb")

    def identity(self, sql: str = "SELECT 1", engines: str | None = "sedonadb,duckdb",
                 answered: tuple[str, ...] = ("duckdb",), **fields) -> dict:
        """The identity an entry `answered` records under the declared versions, with `fields` replaced; a field
        None is left out."""
        identity = run.reference_identity(self.case | {"ref_engine": engines}, "sf1", sql, answered) | fields
        return {name: value for name, value in identity.items() if value is not None}

    def entry(self, name: str, rdir: Path | None = None, identity: dict | None = None, **body) -> str:
        if identity is None:
            identity = self.identity(answered=self.FAILED if name.endswith(".fail") else ("duckdb",))
        text = json.dumps({"reference": identity, **body})
        ((rdir or self.rdir) / name).write_text(text)
        return text

    def cached(self, sql: str = "SELECT 1", engines: str | None = "sedonadb,duckdb", **fields) -> dict:
        self.entry("c.json", identity=self.identity(sql, engines, **fields), **self.ANSWER)
        return run.reference(self.case, "sf1", self.refs, 0, False)

    def query(self, sql: str, refs: Path | None = None) -> dict:
        return run.reference(self.case | {"ref_sql": sql}, "sf1", refs or self.refs, 0, False)

    def shared_and_run(self) -> tuple[Path, Path]:
        """A shared cache holding the answer to SELECT 0, and an empty run copy."""
        shared, own = Path(self.dir.name) / "cache", Path(self.dir.name) / "run"
        for root in (shared, own):
            (root / "tier2-refs/sf1").mkdir(parents=True)
        self.entry("c.json", shared / "tier2-refs/sf1", self.identity("SELECT 0"), **self.OLD_ANSWER)
        return shared, own

    def test_when_an_answer_and_a_failure_both_answer_the_answer_wins(self) -> None:
        self.entry("c.fail", errors="duckdb rc=1: engine error")
        self.assertEqual(self.query("SELECT 1"), {"status": "ok", **self.ANSWER})

    def test_matching_sql_engines_and_pin_use_the_cache(self) -> None:
        self.assertEqual(self.cached()["status"], "ok")

    def test_changed_reference_sql_is_stale(self) -> None:
        ref = self.cached("SELECT 2")
        self.assertEqual(ref["status"], "ref-unavailable")
        self.assertIn("stale", ref["detail"])

    def test_changed_engine_order_is_stale(self) -> None:
        self.assertEqual(self.cached(engines="duckdb,sedonadb")["status"], "ref-unavailable")

    def test_an_unrecorded_engine_order_is_stale(self) -> None:
        self.assertEqual(self.cached(engines=None)["status"], "ref-unavailable")

    def test_another_engine_version_worker_or_dataset_is_stale(self) -> None:
        versions = {"duckdb": {"duckdb": "0.0.0", "spatial": "eb1e57c"}}
        for fields in ({"versions": versions}, {"versions": None}, {"worker": "0" * 64}, {"worker": None},
                       {"dataset": "v0.0.0/sf1"}, {"dataset": None}):
            self.assertEqual(self.cached(**fields)["status"], "ref-unavailable", fields)

    def test_an_answer_of_an_engine_outside_the_case_order_is_stale(self) -> None:
        self.entry("c.json", identity=self.identity(answered=("pycanopy",)), **self.ANSWER | {"engine": "pycanopy"})
        self.assertEqual(self.query("SELECT 1")["status"], "ref-unavailable")

    def test_an_identity_that_is_not_an_identity_object_is_stale(self) -> None:
        """A recorded `reference` of another type never answers, from an engine of the case order or outside it."""
        for engine in ("duckdb", "pycanopy"):
            for identity in (False, True, 0, 1, 0.0, None, [], "", {}):
                with self.subTest(engine=engine, identity=identity):
                    (self.rdir / "c.json").write_text(json.dumps({"reference": identity, **self.ANSWER,
                                                                  "engine": engine}))
                    ref = self.query("SELECT 1")
                    self.assertEqual(ref["status"], "ref-unavailable")
                    self.assertIn("stale", ref["detail"])
        for identity in (False, 0):
            with self.subTest(failure=identity):
                (self.rdir / "c.json").unlink(missing_ok=True)
                self.entry("c.fail", identity=identity, errors="duckdb rc=1: engine error")
                self.assertIn("stale", self.query("SELECT 1")["detail"])

    def declare(self, duckdb: str = "1.5.5", sedonadb: str = "0.4.0", spatial: str | None = "eb1e57c") -> None:
        """Points SEDONA_ENV at a declaration of these versions; spatial None declares none."""
        declaration = Path(self.dir.name) / "sedona-env"
        declaration.mkdir(exist_ok=True)
        (declaration / "uv.lock").write_text(
            f'version = 1\n\n[[package]]\nname = "duckdb"\nversion = "{duckdb}"\n\n'
            f'[[package]]\nname = "sedonadb"\nversion = "{sedonadb}"\n')
        (declaration / "pyproject.toml").write_text(
            "" if spatial is None else f'[tool.cugeo]\nduckdb-spatial = "{spatial}"\n')
        run.declared_versions.cache_clear()
        patcher = mock.patch.object(run, "SEDONA_ENV", declaration)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(run.declared_versions.cache_clear)

    def test_a_changed_engine_version_stales_only_the_entries_that_engine_answered(self) -> None:
        """Three cases: one SedonaDB answers, one DuckDB answers after SedonaDB errs, one both engines fail. An
        unchanged declaration reuses all three; a new DuckDB or spatial version stales the DuckDB answer and the
        failure, a new SedonaDB version the SedonaDB answer and the failure."""
        self.declare()
        (self.rdir / "c.json").unlink()
        outcomes = {"a": {"sedonadb": 0}, "b": {"sedonadb": 1, "duckdb": 0}, "f": {"sedonadb": 1, "duckdb": 1}}

        def engine(cmd, **_):
            args = worker_args(cmd)
            case = Path(args["sql"]).name.split(".")[1]
            returncode = outcomes[case][args["engine"]]
            if returncode == 0:
                Path(args["out"]).write_text(json.dumps(self.ANSWER | {"engine": args["engine"]}))
            return mock.Mock(returncode=returncode, stderr="engine error\n")

        def states() -> dict[str, str]:
            return {cid: run.reference(self.case | {"id": cid}, "sf1", self.refs, 1, False)["status"]
                    for cid in outcomes}
        with mock.patch.object(run.subprocess, "run", side_effect=engine):
            for cid in outcomes:
                run.reference(self.case | {"id": cid}, "sf1", self.refs, 1, True)
        self.assertEqual(sorted(p.name for p in self.rdir.iterdir()), ["a.json", "b.json", "f.fail"])
        current = {"a": "ok", "b": "ok", "f": "ref-unavailable"}
        with mock.patch.object(run.subprocess, "run") as ran:
            self.assertEqual(states(), current)
            ran.assert_not_called()
        for declared, stale in (({"duckdb": "1.5.6"}, ("b", "f")), ({"spatial": "0000000"}, ("b", "f")),
                                ({"sedonadb": "0.5.0"}, ("a", "f"))):
            with self.subTest(declared):
                self.declare(**declared)
                for cid in outcomes:
                    ref = run.reference(self.case | {"id": cid}, "sf1", self.refs, 1, False)
                    self.assertEqual("stale" in ref.get("detail", ""), cid in stale, (cid, ref))
                    if cid not in stale:
                        self.assertEqual(ref["status"], current[cid], cid)
                self.declare()

    def test_a_declaration_without_a_version_is_refused(self) -> None:
        self.declare(spatial=None)
        with self.assertRaises(SystemExit) as refused:
            run.reference_identity(self.case, "sf1", "SELECT 1", ["duckdb"])
        self.assertIn("duckdb spatial", str(refused.exception.code))

    def compute(self, returncode: int, stderr: str = "engine error\n") -> dict:
        """Computes the reference with every engine run exiting `returncode`."""
        for name in ("c.json", "c.fail"):
            (self.rdir / name).unlink(missing_ok=True)
        self.case["tables"] = {}
        done = mock.Mock(returncode=returncode, stderr=stderr)
        with mock.patch.object(run.subprocess, "run", return_value=done):
            return run.reference(self.case, "sf1", self.refs, 1, True)

    def test_an_engine_error_is_cached(self) -> None:
        self.assertEqual(self.compute(1)["status"], "ref-unavailable")
        self.assertTrue((self.rdir / "c.fail").exists())

    def test_a_multiline_fallback_exception_retains_its_reason(self) -> None:
        cases = (
            ("Binder Error: missing column zone_id\nLINE 1: SELECT zone_id FROM zones\n                    ^\n",
             "Binder Error: missing column zone_id"),
            ("Traceback (most recent call last):\n  File \"<string>\", line 1, in <module>\n"
             "_duckdb.BinderException: Binder Error: Referenced column zone_idx not found\n"
             "Candidate bindings: zones.zone_id\n\nLINE 1: SELECT zone_idx FROM zones\n               ^\n",
             "_duckdb.BinderException: Binder Error: Referenced column zone_idx not found"),
            ("Traceback (most recent call last):\n  File \"<string>\", line 1, in <module>\n"
             "_duckdb.CatalogException: Catalog Error: Table zonez does not exist\nDid you mean zones?\n",
             "_duckdb.CatalogException: Catalog Error: Table zonez does not exist"),
        )
        for stderr, reason in cases:
            with self.subTest(reason=reason):
                (self.rdir / "c.json").unlink(missing_ok=True)
                engines = iter([mock.Mock(returncode=124, stderr=""), mock.Mock(returncode=1, stderr=stderr)])
                with mock.patch.object(run.subprocess, "run", side_effect=lambda *a, **k: next(engines)):
                    ref = run.reference(self.case, "sf1", self.refs, 1, True)
                self.assertEqual(ref["status"], "ref-unavailable")
                self.assertIn("sedonadb rc=124: timeout 1s", ref["detail"])
                self.assertIn(f"duckdb rc=1: {reason}", ref["detail"])
                self.assertIn(reason, self.reported(ref))
                self.assertFalse((self.rdir / "c.fail").exists())

    def test_empty_and_format_only_engine_stderr_has_a_bounded_detail(self) -> None:
        for stderr in ("", "\n  ^\n", "\nLINE 1: SELECT 1\n  ^\n"):
            with self.subTest(stderr=stderr):
                ref = self.compute(1, stderr)
                self.assertEqual(ref["status"], "ref-unavailable")
                self.assertEqual(ref["detail"], "sedonadb rc=1: ?; duckdb rc=1: ?")

    def test_a_long_multiline_reason_is_bounded(self) -> None:
        reason = "Binder Error: " + self.LONG
        ref = self.compute(1, reason + "\nLINE 1: SELECT 1\n  ^\n")
        self.assertEqual(ref["status"], "ref-unavailable")
        for detail in ref["detail"].split("; "):
            self.assertTrue(detail.endswith(reason[:run.MESSAGE_CHARS]))

    def test_a_timeout_or_memory_kill_is_not_cached(self) -> None:
        for returncode in (124, 137):
            ref = self.compute(returncode)
            self.assertEqual(ref["status"], "ref-unavailable", returncode)
            self.assertFalse((self.rdir / "c.fail").exists(), returncode)

    def test_a_resource_limit_exit_is_not_cached(self) -> None:
        ref = self.compute(run.RESOURCE_EXIT)
        self.assertEqual(ref, {"status": "ref-unavailable", "detail": "resource limit (sedonadb)"})
        self.assertFalse((self.rdir / "c.fail").exists())

    def after_an_engine_error(self, returncode: int, message: str = "engine error") -> dict:
        """Computes the reference with the first engine failing with `message` as an engine error and the second
        exiting `returncode`."""
        (self.rdir / "c.json").unlink(missing_ok=True)
        self.case["tables"] = {}
        engines = iter([mock.Mock(returncode=1, stderr=message + "\n"), mock.Mock(returncode=returncode, stderr="")])
        with mock.patch.object(run.subprocess, "run", side_effect=lambda *a, **k: next(engines)):
            ref = run.reference(self.case, "sf1", self.refs, 1, True)
        self.assertFalse((self.rdir / "c.fail").exists(), returncode)
        return ref

    def test_a_resource_limit_after_an_engine_error_names_both_and_caches_nothing(self) -> None:
        ref = self.after_an_engine_error(run.RESOURCE_EXIT)
        self.assertEqual(ref, {"status": "ref-unavailable",
                               "detail": "sedonadb rc=1: engine error; resource limit (duckdb)"})

    def test_a_memory_kill_after_an_engine_error_names_both_and_caches_nothing(self) -> None:
        for returncode in (137, -9):
            with mock.patch.object(run, "oom_cause", killed_as("cap")):
                ref = self.after_an_engine_error(returncode)
            self.assertEqual(ref, {"status": "ref-unavailable",
                                   "detail": f"sedonadb rc=1: engine error; oom@{run.MEM_MAX} (duckdb); not cached"}, returncode)

    def test_a_kill_from_outside_the_scope_is_named_so_after_an_engine_error_and_caches_nothing(self) -> None:
        with mock.patch.object(run, "oom_cause", killed_as("outside")):
            ref = self.after_an_engine_error(137)
        self.assertEqual(ref, {"status": "ref-unavailable",
                               "detail": "sedonadb rc=1: engine error; OOM kill from outside the cap (duckdb); not cached"})

    def test_a_kill_without_a_scope_oom_event_is_unknown_after_an_engine_error_and_caches_nothing(self) -> None:
        for returncode in (137, -9):
            ref = self.after_an_engine_error(returncode)
            self.assertEqual(ref, {"status": "ref-unavailable",
                                   "detail": "sedonadb rc=1: engine error; killed by signal 9 (duckdb); cause unknown"},
                             returncode)

    def test_a_signal_kill_after_an_engine_error_names_both_and_caches_nothing(self) -> None:
        ref = self.after_an_engine_error(143)
        self.assertEqual(ref, {"status": "ref-unavailable",
                               "detail": "sedonadb rc=1: engine error; killed by signal 15 (duckdb)"})

    LONG = "x" * 800

    def reported(self, ref: dict) -> str:
        """The `results.tsv` detail of a run whose reference is `ref`."""
        out = Path(self.dir.name) / "out"
        (out / "runs" / "sf1").mkdir(parents=True, exist_ok=True)
        meta = {"case": {"id": "c", "family": "novel", "parent": "none", "class": "novel"}, "scale": "sf1",
                "attempt": "", "started": "2026-10-07T00:00:00", "status": ref["status"], "detail": ref["detail"],
                "engine": {"rc": 1, "e2e_ms": 1.0, "wall_ms": 2.0, "error": ""}, "rows": 1, "ref_rows": None,
                "ref_engine": "duckdb", "ref_ms": None, "layer": ""}
        (out / "runs" / "sf1" / "c.meta.json").write_text(json.dumps(meta))
        return run.report_rows(out, ["sf1"], {"c": self.case})[0]["detail"]

    def test_a_long_first_engine_error_never_hides_the_second_engine_or_the_killed_class(self) -> None:
        for returncode, killed in ((137, "killed by signal 9 (duckdb); cause unknown"),
                                   (run.RESOURCE_EXIT, "resource limit (duckdb)"),
                                   (143, "killed by signal 15 (duckdb)")):
            with self.subTest(returncode):
                detail = self.reported(self.after_an_engine_error(returncode, self.LONG))
                self.assertTrue(detail.startswith("sedonadb rc=1: "))
                self.assertIn(killed, detail)

    def test_two_long_engine_errors_name_both_engines_computed_and_cached(self) -> None:
        engines = iter([mock.Mock(returncode=1, stderr=self.LONG + "\n")] * 2)
        (self.rdir / "c.json").unlink()
        with mock.patch.object(run.subprocess, "run", side_effect=lambda *a, **k: next(engines)):
            computed = run.reference(self.case, "sf1", self.refs, 1, True)
        cached = run.reference(self.case, "sf1", self.refs, 1, False)
        self.assertEqual(cached, computed)
        for ref in (computed, cached):
            detail = self.reported(ref)
            self.assertIn("sedonadb rc=1: ", detail)
            self.assertIn("duckdb rc=1: ", detail)

    def test_a_signal_kill_is_not_cached(self) -> None:
        for returncode in (143, -15):
            ref = self.compute(returncode)
            self.assertEqual(ref, {"status": "ref-unavailable", "detail": "killed by signal 15 (sedonadb)"}, returncode)
            self.assertFalse((self.rdir / "c.fail").exists(), returncode)

    def test_the_resource_limit_status_is_not_a_signal_status(self) -> None:
        self.assertLess(run.RESOURCE_EXIT, 128)
        self.assertIsNone(run.memory_cap.exit_signal(run.RESOURCE_EXIT))
        for returncode in (0, 1, 124):
            self.assertIsNone(run.memory_cap.exit_signal(returncode), returncode)

    def run_engines(self, returncode: int, spill_dir: Path | None) -> list[dict]:
        """Computes the reference with every engine run exiting `returncode` after writing a spill file; returns per
        engine run the worker's spill argument and TMPDIR, whether the spill file existed during the run and whether
        the spill directory exists afterwards."""
        for entry in ("c.json", "c.fail"):
            (self.rdir / entry).unlink(missing_ok=True)
        self.case["tables"] = {}
        runs = []

        def engine(cmd, **kwargs):
            args = worker_args(cmd)
            spill = Path(args["spill"])
            (spill / "spill.tmp").write_text("x")
            runs.append({"spill": spill, "tmpdir": kwargs["env"]["TMPDIR"], "during": (spill / "spill.tmp").exists()})
            if returncode == 0:
                Path(args["out"]).write_text(json.dumps(self.ANSWER))
            return mock.Mock(returncode=returncode, stderr="engine error\n")
        with mock.patch.object(run, "SPILL_DIR", spill_dir and str(spill_dir)), \
                mock.patch.object(run.subprocess, "run", side_effect=engine):
            run.reference(self.case, "sf1", self.refs, 1, True)
        return [r | {"after": r["spill"].exists()} for r in runs]

    def test_each_engine_run_spills_into_its_own_removed_subdirectory(self) -> None:
        spill_dir = Path(self.dir.name) / "spill"
        for returncode in (0, 1, 137):
            runs = self.run_engines(returncode, spill_dir)
            self.assertNotEqual(len(runs), 0, returncode)
            for r in runs:
                self.assertEqual(r["spill"].parent, spill_dir, returncode)
                self.assertEqual(r["tmpdir"], str(r["spill"]), returncode)
                self.assertTrue(r["during"], returncode)
                self.assertFalse(r["after"], returncode)
            self.assertEqual(len({r["spill"] for r in runs}), len(runs), returncode)
            self.assertEqual(list(spill_dir.iterdir()), [], returncode)

    def test_an_interrupted_engine_run_leaves_no_spill(self) -> None:
        spill_dir = Path(self.dir.name) / "spill"
        (self.rdir / "c.json").unlink()
        self.case["tables"] = {}

        def interrupted(cmd, **_):
            (Path(worker_args(cmd)["spill"]) / "spill.tmp").write_text("x")
            raise KeyboardInterrupt
        with mock.patch.object(run, "SPILL_DIR", str(spill_dir)), \
                mock.patch.object(run.subprocess, "run", side_effect=interrupted), \
                self.assertRaises(KeyboardInterrupt):
            run.reference(self.case, "sf1", self.refs, 1, True)
        self.assertEqual(list(spill_dir.iterdir()), [])

    def test_an_unset_spill_directory_is_the_system_temp_directory(self) -> None:
        runs = self.run_engines(1, None)
        self.assertNotEqual(len(runs), 0)
        for r in runs:
            self.assertEqual(r["spill"].parent, Path(tempfile.gettempdir()))
            self.assertFalse(r["after"])

    def test_the_spill_cap_defaults_to_200G(self) -> None:
        def cap(env: dict[str, str]) -> str:
            spec = importlib.util.spec_from_file_location("sbg_run_cap", ROOT / "tools/spatialbench_generalization/run.py")
            module = importlib.util.module_from_spec(spec)
            with mock.patch.dict(os.environ):
                os.environ.pop("SBR_SPILL_MAX", None)
                os.environ.update(env)
                spec.loader.exec_module(module)
            return module.SPILL_MAX
        self.assertEqual(cap({}), "200G")
        self.assertEqual(cap({"SBR_SPILL_MAX": "1G"}), "1G")

    def engine_caps(self, cap: str) -> dict[str, str]:
        """The spill cap each engine's worker receives for SBR_SPILL_MAX=`cap`, by engine."""
        (self.rdir / "c.json").unlink(missing_ok=True)
        self.case["tables"] = {}
        done = mock.Mock(returncode=1, stderr="engine error\n")
        with mock.patch.object(run, "SPILL_MAX", cap), mock.patch.object(run.subprocess, "run", return_value=done) as ran:
            run.reference(self.case, "sf1", self.refs, 1, True)
        return {args["engine"]: args["spill_max"] for args in (worker_args(call.args[0]) for call in ran.call_args_list)}

    def test_each_engine_receives_the_spelling_it_takes_for_the_same_byte_count(self) -> None:
        for cap, duckdb_spelling in (("200G", "200GiB"), ("500M", "500MiB"), ("1K", "1KiB"), ("9G", "9GiB")):
            with self.subTest(cap=cap):
                self.assertEqual(self.engine_caps(cap), {"sedonadb": cap, "duckdb": duckdb_spelling})
                (self.rdir / "c.fail").unlink()

    def test_a_malformed_cap_is_refused_before_the_cache_or_any_engine(self) -> None:
        for cap in ("garbage", "", "0", "0G", "-1G", "1.5G", "1T", "1TB", "200g", "200GB", "200GiB", "200 G", " 200G",
                    "200G\n", "01G", "1000000000", "1073741824G"):
            with self.subTest(cap=cap), mock.patch.object(run, "SPILL_MAX", cap), \
                    mock.patch.object(run.subprocess, "run") as ran, self.assertRaises(SystemExit) as refused:
                run.reference(self.case, "sf1", self.refs, 1, True)
            self.assertIn("SBR_SPILL_MAX", str(refused.exception.code))
            ran.assert_not_called()
            self.assertEqual(sorted(p.name for p in self.rdir.iterdir()), ["c.json"])

    def test_a_corrected_cap_computes_after_a_refused_one(self) -> None:
        (self.rdir / "c.json").unlink()
        self.case["tables"] = {}
        with mock.patch.object(run, "SPILL_MAX", "garbage"), mock.patch.object(run.subprocess, "run") as ran, \
                self.assertRaises(SystemExit):
            run.reference(self.case, "sf1", self.refs, 1, True)
        ran.assert_not_called()
        self.assertEqual(list(self.rdir.iterdir()), [])
        with mock.patch.object(run, "SPILL_MAX", "200G"):
            self.assertEqual(self.recomputed(), {"status": "ok", **self.ANSWER})

    def test_stale_failure_marker_is_not_reported(self) -> None:
        (self.rdir / "c.json").unlink()
        self.entry("c.fail", identity=self.identity("SELECT 2", answered=self.FAILED), errors="old engine error")
        ref = self.query("SELECT 1")
        self.assertNotIn("old engine error", ref["detail"])
        self.assertIn("stale", ref["detail"])

    def recomputed(self) -> dict:
        """The reference with references allowed to run, each engine run writing ANSWER as the worker does."""
        self.case["tables"] = {}

        def engine(cmd, **_):
            Path(worker_args(cmd)["out"]).write_text(json.dumps(self.ANSWER))
            return mock.Mock(returncode=0, stderr="")
        with mock.patch.object(run.subprocess, "run", side_effect=engine) as ran:
            ref = run.reference(self.case, "sf1", self.refs, 1, True)
        self.assertNotEqual(ran.call_count, 0, "the reference was not recomputed")
        return ref

    def assert_unreadable_entry_is_missing(self, name: str, content: str) -> None:
        """An unreadable cached entry `name` is reported, never raised, under --no-ref, naming the entry, and is
        recomputed when references may run."""
        self.cached()
        (self.rdir / "c.json").unlink()
        (self.rdir / name).write_text(content)
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            ref = run.reference(self.case, "sf1", self.refs, 0, False)
        self.assertEqual(ref["status"], "ref-unavailable")
        self.assertIn(str(self.rdir / name), ref["detail"])
        self.assertIn(str(self.rdir / name), stderr.getvalue())
        with contextlib.redirect_stderr(io.StringIO()):
            ref = self.recomputed()
        self.assertEqual(ref, {"status": "ok", **self.ANSWER})
        self.assertEqual(json.loads((self.rdir / "c.json").read_text()), {"reference": self.identity(), **self.ANSWER})
        self.assertFalse((self.rdir / "c.fail").exists())

    def test_an_empty_cached_answer_is_missing(self) -> None:
        self.assert_unreadable_entry_is_missing("c.json", "")

    def test_a_truncated_cached_answer_is_missing(self) -> None:
        self.assert_unreadable_entry_is_missing("c.json", json.dumps(self.ANSWER)[:20])

    def test_a_cached_answer_without_rows_is_missing(self) -> None:
        self.assert_unreadable_entry_is_missing("c.json", '{"engine": "duckdb", "columns": ["x"]}')

    def test_a_cached_answer_without_columns_is_missing(self) -> None:
        self.assert_unreadable_entry_is_missing("c.json", '{"engine": "duckdb", "rows": []}')

    def test_a_cached_answer_whose_columns_are_not_a_list_is_missing(self) -> None:
        self.assert_unreadable_entry_is_missing("c.json", '{"engine": "duckdb", "columns": "x", "rows": []}')

    def test_an_empty_cached_failure_is_missing(self) -> None:
        self.assert_unreadable_entry_is_missing("c.fail", "")

    def test_an_answer_the_engine_left_unreadable_is_not_a_pass_and_not_cached(self) -> None:
        self.case["tables"] = {}

        def engine(cmd, **_):
            Path(worker_args(cmd)["out"]).write_text("")
            return mock.Mock(returncode=0, stderr="")
        with mock.patch.object(run.subprocess, "run", side_effect=engine), \
                contextlib.redirect_stderr(io.StringIO()):
            (self.rdir / "c.json").unlink()
            ref = run.reference(self.case, "sf1", self.refs, 1, True)
        self.assertEqual(ref["status"], "ref-unavailable")
        self.assertFalse((self.rdir / "c.json").exists())
        self.assertFalse((self.rdir / "c.fail").exists())

    def test_a_reference_cut_short_by_a_full_disk_publishes_no_partial_entry(self) -> None:
        """Each write reference() makes while computing (the worker's SQL file, the worker's answer, then the
        cached answer; or the SQL file, then the cached failure after engine errors) in turn hits a full disk
        partway: the entry is absent or whole, and no scratch or temporary file is left."""
        failed = self.entry("c.fail", errors="sedonadb rc=1: engine error; duckdb rc=1: engine error")
        answered = self.entry("c.json", **self.ANSWER)
        real_open = io.open
        for engines_fail, whole, count in ((True, {"c.fail": failed}, 2), (False, {"c.json": answered}, 3)):
            for failing in range(1, count + 1):
                for entry in self.rdir.iterdir():
                    entry.unlink()
                writes = 0

                def opened(file, mode="r", *args, **kwargs):
                    handle = real_open(file, mode, *args, **kwargs)
                    if "w" not in mode:
                        return handle
                    nonlocal writes
                    writes += 1
                    if writes == failing:
                        def disk_full(text, handle=handle):
                            handle.buffer.write(text[: len(text) // 2].encode())
                            handle.buffer.flush()
                            raise OSError(28, "No space left on device")
                        handle.write = disk_full
                    return handle

                def engine(cmd, **_):
                    if engines_fail:
                        return mock.Mock(returncode=1, stderr="engine error\n")
                    Path(worker_args(cmd)["out"]).write_text(json.dumps(self.ANSWER))
                    return mock.Mock(returncode=0, stderr="")
                label = f"engines fail {engines_fail}, write {failing}"
                with mock.patch.object(run.subprocess, "run", side_effect=engine), mock.patch("io.open", opened), \
                        contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises((OSError, run.ScopeFailure), msg=label):
                        run.reference(self.case, "sf1", self.refs, 1, True)
                for entry in self.rdir.iterdir():
                    self.assertIn(entry.name, whole, label)
                    self.assertEqual(entry.read_text(), whole[entry.name], label)

    def test_an_interrupted_cache_write_leaves_no_partial_entry(self) -> None:
        entry = self.rdir / "c.fail"
        entry.write_text("old engine error\n")
        with mock.patch.object(run.os, "fsync", side_effect=OSError(28, "No space left on device")):
            with self.assertRaises(OSError):
                run.write_atomic(entry, "new engine error\n")
        self.assertEqual(entry.read_text(), "old engine error\n")
        self.assertEqual(sorted(p.name for p in self.rdir.iterdir()), ["c.fail", "c.json"])
        run.write_atomic(entry, "new engine error\n")
        self.assertEqual(entry.read_text(), "new engine error\n")


class ReferenceWorkerTests(unittest.TestCase):
    """REF_WORKER run as a process against stand-in `duckdb` and `sedonadb` modules that record what the worker
    applies; the real engines' settings are checked on demand."""

    DUCKDB = """
import json, os
class OutOfMemoryException(Exception): pass
class Failure(Exception): pass
class Cursor:
    description = [("x",)]
    def fetchall(self): return []
class Connection:
    def execute(self, sql):
        with open(os.environ["STUB_LOG"], "a") as log: log.write(json.dumps(sql) + "\\n")
        if sql.startswith("SELECT") and os.environ["STUB_RAISE"]:
            raise {"oom": OutOfMemoryException, "other": Failure}[os.environ["STUB_RAISE"]]("boom")
        return Cursor()
def connect(config=None):
    with open(os.environ["STUB_LOG"], "a") as log: log.write(json.dumps(config) + "\\n")
    return Connection()
"""
    SEDONADB = """
import json, os
class Frame:
    columns = ["x"]
    def to_pandas(self): return self
    def itertuples(self, **kw): return iter([])
    def to_view(self, *a, **k): pass
class Connection:
    def sql(self, text):
        with open(os.environ["STUB_LOG"], "a") as log: log.write(json.dumps(text) + "\\n")
        return Frame()
    def read_parquet(self, *a): return Frame()
def connect(): return Connection()
"""

    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)
        (self.root / "stubs").mkdir()
        (self.root / "stubs/duckdb.py").write_text(self.DUCKDB)
        (self.root / "stubs/sedonadb.py").write_text(self.SEDONADB)
        (self.root / "query.sql").write_text("SELECT 1")

    def worker(self, engine: str, raises: str = "") -> subprocess.CompletedProcess:
        env = {**os.environ, "PYTHONPATH": str(self.root / "stubs"), "STUB_LOG": str(self.root / "log"), "STUB_RAISE": raises}
        args = [engine, str(self.root), str(self.root / "query.sql"), str(self.root / "out.json"), "{}",
                str(self.root / "spill"), "9G", str(run.RESOURCE_EXIT)]
        return subprocess.run([sys.executable, "-c", run.REF_WORKER, *args], env=env, cwd=self.root,
                              capture_output=True, text=True)

    def test_duckdb_spills_into_the_given_directory_under_the_given_cap(self) -> None:
        done = self.worker("duckdb")
        self.assertEqual(done.returncode, 0, done.stderr)
        config, *statements = [json.loads(line) for line in (self.root / "log").read_text().splitlines()]
        self.assertEqual(config, {"temp_directory": str(self.root / "spill")})
        self.assertIn("SET max_temp_directory_size = '9G';", statements)

    def test_sedonadb_receives_the_spill_cap(self) -> None:
        done = self.worker("sedonadb")
        self.assertEqual(done.returncode, 0, done.stderr)
        statements = [json.loads(line) for line in (self.root / "log").read_text().splitlines()]
        self.assertIn("SET datafusion.runtime.max_temp_directory_size = '9G'", statements)

    def test_duckdb_out_of_memory_exits_with_the_resource_status(self) -> None:
        self.assertEqual(self.worker("duckdb", "oom").returncode, run.RESOURCE_EXIT)

    def test_any_other_duckdb_error_exits_as_an_engine_error(self) -> None:
        done = self.worker("duckdb", "other")
        self.assertNotIn(done.returncode, (0, run.RESOURCE_EXIT))


class SpatialBenchRootTests(unittest.TestCase):
    """The sedona-spatialbench checkout and the data root come from $SEDONA_SPATIALBENCH and $SPATIALBENCH_DATA;
    a command that needs one the environment lacks exits naming it."""

    def refusal(self, call, name: str) -> None:
        with self.assertRaises(SystemExit) as raised:
            call()
        self.assertIn(name, str(raised.exception.code))

    def test_an_unset_checkout_refuses_naming_the_variable(self) -> None:
        with mock.patch.object(run, "SEDONA", None), mock.patch.object(run, "DATA", None):
            self.refusal(run.sedona, "SEDONA_SPATIALBENCH")
            self.refusal(lambda: run.data_root(), "SPATIALBENCH_DATA")
            with tempfile.TemporaryDirectory() as refs:
                self.refusal(lambda: run.reference({"id": "c", "ref_sql": "SELECT 1", "ref_engine": "duckdb",
                                                    "tables": {}}, "sf1", Path(refs), 1, True),
                             "SEDONA_SPATIALBENCH")

    def test_the_data_root_follows_its_variable_else_the_checkout(self) -> None:
        with mock.patch.object(run, "SEDONA", Path("/s")), mock.patch.object(run, "DATA", None):
            self.assertEqual(run.data_root(), Path("/s/spatialbench-data/v0.1.0"))
        with mock.patch.object(run, "SEDONA", Path("/s")), mock.patch.object(run, "DATA", Path("/d")):
            self.assertEqual(run.data_root(), Path("/d"))

    def test_the_variables_are_read_when_the_module_loads(self) -> None:
        environment = {"SEDONA_SPATIALBENCH": "/s", "SPATIALBENCH_DATA": "/d"}
        script = ("import importlib.util, sys; "
                  f"spec = importlib.util.spec_from_file_location('r', {str(ROOT / 'tools/spatialbench_generalization/run.py')!r}); "
                  "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); print(m.SEDONA, m.DATA)")
        with_variables = subprocess.run([sys.executable, "-c", script], env=os.environ | environment,
                                        capture_output=True, text=True, check=True)
        self.assertEqual(with_variables.stdout.split(), ["/s", "/d"])
        without = {k: v for k, v in os.environ.items() if k not in environment}
        unset = subprocess.run([sys.executable, "-c", script], env=without, capture_output=True, text=True, check=True)
        self.assertEqual(unset.stdout.split(), ["None", "None"])


def bench_manifest(runs: list[dict] | None = None, profiled: list[dict] | None = None) -> dict:
    """A manifest holding every field cmd_bench records, with timed `runs` (default one run of q1 at sf1) and
    `profiled` runs (default the profiled run of q1 at sf1)."""
    return {
        "commit": {"sha": "a" * 40, "clean": True},
        "build": {"build_type": "Release", "cuda_architectures": "110", "cxx": "g++ 13", "rustc": "rustc 1.85.1",
                  "nvcc": "Build cuda_13.0", "cuda_toolkit": "13.0", "cudf": "26.10", "rmm": "26.10", "cccl": "3.1",
                  "uv_lock_sha256": "b" * 64,
                  "artifacts": {"cugeo_geometry_query_sha256": "1" * 64, "cugeo_geometry_cudf_sha256": "2" * 64,
                                "libcudf_sha256": "3" * 64, "candidate_inventory_sha256": "4" * 64,
                                "runtime_inventory_sha256": "5" * 64, "cugeo_geometry_cuda_inventory_sha256": "6" * 64}},
        "host": {"name": "thor", "l4t_release": "# R39", "kernel": "6.8", "driver": "595.78", "cuda_driver": "13.2",
                 "power": {"power_mode": "MAXN", "jetson_clocks": "off"}, "cpu_model": "Neoverse-V3AE",
                 "cpu_cores": 14, "memory_bytes": 1 << 36,
                 "storage": {"sf1": {"device": "/dev/nvme0n1p1", "filesystem": "ext4", "model": "x"}}},
        "gpu": {"name": "NVIDIA Thor", "compute_capability": "11.0", "sm_count": 20, "memory_bytes": 1 << 36,
                "max_clock_khz": 1575000, "max_memory_clock_khz": 4266000,
                "clocks": {"graphics": "[N/A]", "memory": "[N/A]", "max_graphics": "[N/A]", "max_memory": "[N/A]"}},
        "data": {"dataset": "v0.1.0", "root": "/data",
                 "files": {"sf1/trip/trip.1.parquet": {"sha256": "c" * 64, "bytes": 3_000_000},
                           "sf1/trip/trip.2.parquet": {"sha256": "d" * 64, "bytes": 1_500_000},
                           "sf1/zone/zone.parquet": {"sha256": "e" * 64, "bytes": 700_000}}},
        "selection": {"scales": ["sf1"], "cases": ["q1"], "rounds": 1, "route": "default", "canonical": False},
        "timeouts": {"sf1": 600},
        "environment": {"SPATIALBENCH_DATA": "/data", "SEDONA_SPATIALBENCH": "/sedona", "CUGEO_GEOMETRY_QUERY": "/b/cugeo-geometry-query",
                        "CUGEO_GEOMETRY_CUDF_LIBRARY": "/b/libcugeo_geometry_cudf.so", "CUGEO_GPU_LOCK_DIR": "/locks"},
        "guard": {"wrapper": ["cugeo-geometry/tools/gpu_run", "--exclusive", "--quiet"], "cap_seconds": {"sf1": 1830}},
        "cache_drop": {"command": ["sudo", "-n", "/usr/local/sbin/drop-caches"],
                       "helper": "/usr/local/sbin/drop-caches", "helper_sha256": "7" * 64,
                       "operations": ["sync", "echo 3 > /proc/sys/vm/drop_caches"]},
        "jit_caches": {"variables": ["CUDA_CACHE_PATH", "LIBCUDF_KERNEL_CACHE_PATH"], "policy": "fresh per run"},
        "command": ["/env/bin/python", "tools/spatialbench_generalization/run.py", "bench", "--scale", "sf1",
                    "--timeout", "sf1=600", "--out", "/log/benchmark-cold", "--refs", "/build/refs", "--host", "h",
                    "--cache-drop", "sudo -n /usr/local/sbin/drop-caches", "--cxx", "/usr/bin/g++-13", "--nvcc",
                    "/prefix/bin/nvcc", "--package-record", "/build/evidence/cudf-candidate-package-record.json"],
        "quiet_before": {"waited_seconds": 0.0, "cpu_busy": 0.02, "cpus": 14, "gpu_utilization": 0},
        "runs": runs if runs is not None else [bench_entry("sf1", "q1", 1)],
        "profiled": profiled if profiled is not None else [profiled_entry("sf1", "q1")],
    }


def bench_entry(scale: str, cid: str, round_number: int) -> dict:
    return {"case": cid, "scale": scale, "round": round_number, "started_utc": "2026-11-08T06:00:00.000+00:00",
            "guard": "quiet",
            "temperatures_before": {"thermal_zone0:cpu": 40000}, "temperatures_after": {"thermal_zone0:cpu": 41000},
            "memory_before": {"mem_available": 1 << 35, "mem_free": 1 << 34, "buff_cache": 1 << 28},
            "memory_after": {"mem_available": 1 << 35, "mem_free": 1 << 34, "buff_cache": 1 << 30},
            "jit_cache_bytes": {"CUDA_CACHE_PATH": 0, "LIBCUDF_KERNEL_CACHE_PATH": 4096},
            "command": ["gpu_run", "--exclusive", "--quiet", "--", "python", "-c", "guarded", "drop", "cugeo-geometry-query"],
            "environment": {"CUDA_CACHE_PATH": "/jit/cuda", "LIBCUDF_KERNEL_CACHE_PATH": "/jit/libcudf",
                            "CUGEO_GPU_EXCLUSIVE_CAP_SECONDS": "1830"},
            "record": f"runs/{scale}/{cid}.{round_number}.meta.json"}


def profiled_entry(scale: str, cid: str, read_bytes: int = 5 << 20) -> dict:
    return {key: value for key, value in bench_entry(scale, cid, 1).items() if key != "round"} | {
        "started_utc": "2026-11-08T06:10:00.000+00:00", "device": "nvme0n1p1",
        "device_read_bytes_before": 1 << 30, "device_read_bytes_after": (1 << 30) + read_bytes,
        "environment": bench_entry(scale, cid, 1)["environment"] | {"CUGEO_GEOMETRY_CUDF_QUERY_PROFILE": "1"},
        "record": f"runs/{scale}/{cid}.profiled.meta.json"}


# The manifest maps whose keys are data (a scale, a file, a power field, a thermal zone): each entry's own keys are
# required, the entries themselves are not, and the map may not be empty.
FREE_KEYS = {("host", "power"), ("host", "storage"), ("data", "files"), ("timeouts",), ("guard", "cap_seconds"),
             ("temperatures_before",), ("temperatures_after",)}
OPTIONAL = {("environment", "SEDONA_SPATIALBENCH"), ("environment", "CUGEO_GPU_LOCK_DIR")}


def required_paths(value: dict, path: tuple[str, ...] = ()) -> list[tuple[str, ...]]:
    """Every key path under `value` that a manifest must hold: each key, recursively, except the entries of a
    FREE_KEYS map (their own keys count) and the OPTIONAL keys."""
    paths = []
    for key, item in value.items():
        child = (*path, key)
        if child in OPTIONAL:
            continue
        if path not in FREE_KEYS:
            paths.append(child)
        if isinstance(item, dict):
            paths += required_paths(item, child)
    return paths


def without(value: dict, path: tuple[str, ...]) -> dict:
    """A deep copy of `value` without the key at `path`."""
    copy = json.loads(json.dumps(value))
    functools.reduce(lambda node, key: node[key], path[:-1], copy).pop(path[-1])
    return copy


def profile_line(stage: str, **fields) -> str:
    return json.dumps({"cugeo_geometry_cudf_query_profile": 1, "stage": stage} | fields)


# One stage of each kind PROFILE_SPANS names, and the attribution it gives.
PROFILE = "\n".join([
    "cugeo-geometry-query: starting",
    profile_line("bootstrap", elapsed_ms=30.0), profile_line("schema_discovery", elapsed_ms=3.0),
    profile_line("scan_plan", input="trip", elapsed_ms=5.0), profile_line("scan_plan", input="zone", registered=1),
    profile_line("parquet_read", input="trip", elapsed_ms=100.0),
    profile_line("parquet_complete_read", elapsed_ms=90.0), profile_line("wkb_decode", input="trip", elapsed_ms=20.0),
    profile_line("geopackage_open", planning_ms=11.0, planning_bytes=64),
    profile_line("geopackage_read", planning_ms=12.0, io_ms=13.0, decode_ms=14.0, io_bytes=4096, transport="staged"),
    profile_line("osm_pbf_source", host_framing_ms=1.0, setup_planning_ms=2.0, staging_ms=3.0,
                 decode_ms=4.0, assembly_ms=5.0, host_publication_ms=6.0, staged_bytes=100),
    profile_line("osm_pbf_read", attributes_ms=7.0, geometry_materialization_ms=8.0, table_publication_ms=9.0, rows=3),
    profile_line("wkb_release", elapsed_ms=2.0), profile_line("select", selection="x", fused=[]),
    profile_line("operator", operator="stage_program", elapsed_ms=50.0, input_advance_ms=70.0),
    profile_line("aggregate", finish_ms=40.0), profile_line("end_to_end", elapsed_ms=250.0), ""])
PROFILE_ATTRIBUTION = {"e2e_ms": 250.0, "read_ms": 108.0, "wkb_ms": 20.0, "operator_ms": 50.0, "advance_ms": 70.0,
                       "other_ms": 72.0}


# Tier: every merge (CPU only; no engine runs).
class BenchManifestTests(unittest.TestCase):
    """The cold benchmark refuses a manifest without any field the Decision lists, or with one of the wrong kind, and
    refuses to time a run whose environment sets CUGEO_GEOMETRY_CUDF_QUERY_PROFILE."""

    def setUp(self) -> None:
        self.out = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.out)

    def report(self, manifest: dict) -> int:
        (self.out / "manifest.json").write_text(json.dumps(manifest))
        with contextlib.redirect_stdout(io.StringIO()):
            return run.cmd_bench_report(argparse.Namespace(out=str(self.out), reproduce=None))

    def assert_refused(self, manifest: dict, problem: str) -> None:
        self.assertEqual(run.manifest_problem(manifest, with_runs=True), problem)
        self.assertEqual(self.report(manifest), run.BENCH_REFUSED)
        self.assertFalse((self.out / "summary.tsv").exists())
        self.assertFalse((self.out / "README.md").exists())

    def test_a_manifest_without_any_required_leaf_is_refused_and_summarized_by_nothing(self) -> None:
        self.assertIsNone(run.manifest_problem(bench_manifest(), with_runs=True))
        top = {key: value for key, value in bench_manifest().items() if key not in ("runs", "profiled")}
        paths = required_paths(top)
        for leaf in (("data", "files", "sf1/zone/zone.parquet", "sha256"), ("host", "storage", "sf1", "filesystem"),
                     ("build", "artifacts", "libcudf_sha256"), ("cache_drop", "helper_sha256"),
                     ("cache_drop", "operations"), ("jit_caches", "policy"), ("quiet_before", "cpu_busy"),
                     ("environment", "CUGEO_GEOMETRY_QUERY"), ("guard", "wrapper")):
            self.assertIn(leaf, paths, "the fixture's leaves include the Decision's")
        for path in paths:
            with self.subTest(path=".".join(path)):
                self.assert_refused(without(bench_manifest(), path), f"the manifest has no {'.'.join(path)}")
        for label, key, entry in (("run", "runs", bench_entry("sf1", "q1", 1)),
                                  ("profiled run", "profiled", profiled_entry("sf1", "q1"))):
            entry_paths = required_paths(entry)
            self.assertIn(("memory_before", "mem_free"), entry_paths)
            self.assertIn(("environment", "CUGEO_GPU_EXCLUSIVE_CAP_SECONDS"), entry_paths)
            for path in entry_paths:
                with self.subTest(entry=key, path=".".join(path)):
                    manifest = bench_manifest()
                    manifest[key] = [without(entry, path)]
                    self.assert_refused(manifest, f"{label} 0 of the manifest has no {'.'.join(path)}")

    def test_an_empty_data_map_or_a_value_of_the_wrong_kind_is_refused(self) -> None:
        for path in sorted(FREE_KEYS - {("temperatures_before",), ("temperatures_after",)}):
            with self.subTest(empty=".".join(path)):
                manifest = bench_manifest()
                functools.reduce(lambda node, key: node[key], path[:-1], manifest)[path[-1]] = {}
                self.assert_refused(manifest, f"the manifest has no {'.'.join(path)}")
        cases = {("commit", "clean"): (False, "true"), ("data", "files", "sf1/zone/zone.parquet", "sha256"):
                 ("e" * 63, "a lowercase hex SHA-256"), ("host", "cpu_cores"): (-1, "a nonnegative integer"),
                 ("selection", "canonical"): ("no", "true or false"), ("selection", "scales"): ("sf1", "a list"),
                 ("quiet_before", "cpu_busy"): (math.nan, "a finite number")}
        for path in (("command",), ("selection", "scales"), ("cache_drop", "operations")):
            with self.subTest(empty=".".join(path)):
                manifest = bench_manifest()
                functools.reduce(lambda node, key: node[key], path[:-1], manifest)[path[-1]] = []
                self.assert_refused(manifest, f"the manifest has no {'.'.join(path)}")
        manifest = bench_manifest()
        manifest["runs"][0]["command"] = []
        self.assertEqual(run.manifest_problem(manifest, with_runs=True), "run 0 of the manifest has no command")
        for path, (value, kind) in cases.items():
            with self.subTest(path=".".join(path)):
                manifest = bench_manifest()
                functools.reduce(lambda node, key: node[key], path[:-1], manifest)[path[-1]] = value
                problem = run.manifest_problem(manifest, with_runs=True)
                self.assertEqual(problem, f"the manifest has {'.'.join(path)} = {value!r}, not {kind}")
        manifest = bench_manifest()
        manifest["runs"][0]["temperatures_before"] = {}
        self.assertEqual(run.manifest_problem(manifest, with_runs=True),
                         "run 0 of the manifest has no temperatures_before")
        manifest = bench_manifest()
        manifest["runs"][0]["memory_before"]["buff_cache"] = None
        self.assertEqual(run.manifest_problem(manifest, with_runs=True),
                         "run 0 of the manifest has no memory_before.buff_cache")

    def test_only_a_run_the_guard_ended_may_lack_the_samples_after_its_cache_drop(self) -> None:
        manifest = bench_manifest()
        manifest["runs"][0]["memory_before"] = None
        manifest["profiled"][0]["device_read_bytes_before"] = None
        self.assertEqual(run.manifest_problem(manifest, with_runs=True), "run 0 of the manifest has no memory_before")
        for entry in manifest["runs"] + manifest["profiled"]:
            entry["guard"] = "gpu_run: foreign compute process 4242 on device 0; ending the run (exit 86)"
        self.assertIsNone(run.manifest_problem(manifest, with_runs=True))

    def bench(self, environment: dict[str, str], cases: list[str], reads: list[int | None] | None = None,
              route: str = "default", grade=None, rounds: int = 2) -> tuple[int, list[tuple[str, str, dict]]]:
        """cmd_bench at sf1 over `cases` (`rounds` rounds) on `route` with the host checks, the manifest and the engine
        replaced, and the data device's bytes read taken in turn from `reads` (default rising by 1 MiB per
        sample): returns its status and each run_case call as (case, attempt, environment); the route and the
        engine options of each call are kept in `self.routes`. `grade(case, attempt, err)`, when given, writes the
        run's standard error at `err` and returns the record's (status, detail), else each record is ok."""
        calls, self.routes = [], []
        samples = iter(reads if reads is not None else range(0, 1 << 30, 1 << 20))

        def run_case(case, scale, root, refs, args, sx, env, attempt, sx_args, route, timeout, guard):
            calls.append((case["id"], attempt, env))
            self.routes.append((case["id"], route, sx_args))
            base = root / "runs" / scale / f"{case['id']}{attempt}"
            base.parent.mkdir(parents=True, exist_ok=True)
            graded = ("ok", "") if grade is None else grade(case, attempt, Path(f"{base}.err"))
            graded = dict(zip(("status", "detail"), graded))
            return graded | {"engine": {"tsv": f"{base}.tsv", "err": f"{base}.err", "cmd": ["cugeo-geometry-query"], "interference": None,
                               "launch": ["gpu_run", "cugeo-geometry-query"],
                               "launch_env": {"CUGEO_GPU_EXCLUSIVE_CAP_SECONDS": "1"},
                               "prepared": {"status": 0, "output": "", "meminfo": "MemFree: 1 kB\n",
                                            "diskstats": ""}}}

        args = argparse.Namespace(
            scale=["sf1"], out=str(self.out), cases=cases, rounds=rounds, timeout=["sf1=60"], refs=str(self.out / "refs"),
            bin_dir=None, host="h", commit="a" * 40, cache_drop="true", power="{}", no_ref=True, ref_timeout=0,
            quiet_wait=0, route=route)
        with mock.patch.dict(os.environ, {"CUGEO_GEOMETRY_CUDF_LIBRARY": "/lib.so"} | environment), \
                mock.patch.object(run, "check_run", return_value={}), \
                mock.patch.object(run, "preflight", return_value=(run.Guard(["true"], Path("/")), {})), \
                mock.patch.object(run, "quiet_before", return_value=bench_manifest()["quiet_before"]), \
                mock.patch.object(run, "run_case", side_effect=run_case), \
                mock.patch.object(run, "collect_manifest", return_value=bench_manifest(runs=[], profiled=[])), \
                mock.patch.object(run, "data_root", return_value=Path("/data")), \
                mock.patch.object(run, "data_device", return_value="nvme0n1p1"), \
                mock.patch.object(run, "device_read_bytes", side_effect=lambda device, diskstats=None: next(samples)), \
                contextlib.redirect_stdout(io.StringIO()):
            if "CUGEO_GEOMETRY_CUDF_QUERY_PROFILE" not in environment:
                os.environ.pop("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE", None)
            return run.cmd_bench(args), calls

    def test_a_timed_round_with_cugeo_geometry_cudf_query_profile_set_is_refused(self) -> None:
        status, calls = self.bench({"CUGEO_GEOMETRY_CUDF_QUERY_PROFILE": "1"}, ["q1"])
        self.assertEqual(status, run.BENCH_REFUSED)
        self.assertEqual(calls, [], "no run is timed")
        self.assertTrue((self.out / "REFUSED").read_text().startswith("REFUSE profile: "))

    def test_timed_rounds_run_unprofiled_in_query_order_then_one_profiled_run_per_query(self) -> None:
        status, calls = self.bench({}, ["q10", "q2"])
        self.assertEqual(status, 0)
        self.assertEqual([(cid, attempt) for cid, attempt, _ in calls],
                         [("q2", ".1"), ("q10", ".1"), ("q2", ".2"), ("q10", ".2"), ("q2", ".profiled"),
                          ("q10", ".profiled")])
        self.assertTrue(all("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE" not in env for _, _, env in calls[:4]), "timed rounds")
        self.assertTrue(all(env.get("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE") == "1" for _, _, env in calls[4:]), "profiled runs")
        manifest = json.loads((self.out / "manifest.json").read_text())
        self.assertEqual([(entry["case"], entry["round"]) for entry in manifest["runs"]],
                         [("q2", 1), ("q10", 1), ("q2", 2), ("q10", 2)])
        self.assertEqual([(entry["case"], entry["device"], entry["device_read_bytes_after"]
                           - entry["device_read_bytes_before"]) for entry in manifest["profiled"]],
                         [("q2", "nvme0n1p1", 1 << 20), ("q10", "nvme0n1p1", 1 << 20)],
                         "each profiled run's device reads are sampled right after its cache drop and after it")
        meta = json.loads((self.out / "runs/sf1/q2.1.meta.json").read_text())
        self.assertEqual((meta["engine"]["tsv"], meta["engine"]["err"]), ("runs/sf1/q2.1.tsv", "runs/sf1/q2.1.err"),
                         "a record names its files relative to the bench directory")

    CID = "nv-sort-text-customer-address"

    @staticmethod
    def published(types):
        """A fake grade: timed runs publish no schema, the profiled run publishes `types` (None: no line)."""
        def grade(case, attempt, err):
            if attempt != ".profiled":
                err.write_text("")
                return run.check_types(case, None, "rows match")
            err.write_text("" if types is None else json.dumps(
                {"cugeo_geometry_cudf_query_profile": 1, "stage": "result_schema",
                 "columns": [{"name": f"c{i}", "type": t} for i, t in enumerate(types)]},
                separators=(",", ":")) + "\n")
            return run.check_types(case, types, "rows match")
        return grade

    def test_a_timed_run_s_result_types_are_checked_against_its_profiled_run(self) -> None:
        cid = self.CID
        declared = run.load_cases([cid])[0]["pg_types"]

        for types, expected in ((declared, "ok"), (["bigint", "bigint"], "wrong"), (None, "unchecked")):
            with self.subTest(types=types):
                status, _ = self.bench({}, [cid], grade=self.published(types))
                self.assertEqual(status, 0)
                for record in ("runs/sf1/" + cid + ".1.meta.json", "runs/sf1/" + cid + ".2.meta.json"):
                    meta = json.loads((self.out / record).read_text())
                    self.assertEqual(meta["status"], expected, meta["detail"])
                    self.assertEqual(run.bench_verdict(meta), "verified" if expected == "ok" else expected)

    def test_a_timed_record_regrades_only_against_the_profiled_run_it_was_bound_to(self) -> None:
        case = run.load_cases([self.CID])[0]
        self.assertEqual(self.bench({}, [self.CID], grade=self.published(case["pg_types"]))[0], 0)
        self.assertEqual(self.bench({}, [self.CID], grade=self.published(["bigint", "bigint"]), rounds=1)[0], 0)

        def regrade(record: str) -> str:
            path = self.out / "runs/sf1" / record
            meta = json.loads(path.read_text())
            err = run.types_err(meta, path)
            return run.check_types(case, None if err is None else run.published_types(err), "")[0]

        older = json.loads((self.out / f"runs/sf1/{self.CID}.2.meta.json").read_text())
        self.assertEqual(older["status"], "ok", "the second bench leaves the first bench's round 2 as graded")
        self.assertEqual(regrade(f"{self.CID}.2.meta.json"), "unchecked",
                         "its profiled run was replaced: never the second bench's types")
        self.assertEqual(regrade(f"{self.CID}.1.meta.json"), "wrong")
        older.pop("types_from")
        self.assertIsNone(run.types_err(older, self.out / f"runs/sf1/{self.CID}.2.meta.json"))

    def test_a_data_device_diskstats_does_not_list_is_refused_before_any_run(self) -> None:
        status, calls = self.bench({}, ["q1"], reads=[None])
        self.assertEqual(status, run.BENCH_REFUSED)
        self.assertEqual(calls, [])
        self.assertTrue((self.out / "REFUSED").read_text().startswith("REFUSE diskstats: "))

    def test_a_case_outside_the_canonical_queries_runs_after_the_canonical_ones(self) -> None:
        status, calls = self.bench({}, ["q1-x-extra-filter", "q2", "nv-pp-building-zone-overlap-area", "q1"])
        self.assertEqual(status, 0, (self.out / "REFUSED").read_text() if status else "")
        self.assertEqual([cid for cid, attempt, _ in calls if attempt == ".1"],
                         ["q1", "q2", "q1-x-extra-filter", "nv-pp-building-zone-overlap-area"])

    def test_the_generic_route_runs_force_generic_and_each_call_names_its_route(self) -> None:
        for route, expected in (("default", False), ("generic", True)):
            with self.subTest(route=route):
                status, _ = self.bench({}, ["q1", "q1-x-extra-filter"], route=route)
                self.assertEqual(status, 0)
                self.assertEqual({r for _, r, _ in self.routes}, {route})
                self.assertEqual({"--force-generic" in sx_args for _, _, sx_args in self.routes}, {expected})

    def test_a_run_is_canonical_only_for_the_twelve_queries_on_the_default_route(self) -> None:
        scales = ["sf1", "sf10", "sf100", "sf1000"]
        cases = sorted(run.load_cases(list(run.BENCH_CASES)), key=lambda case: run.BENCH_CASES.index(case["id"]))
        outside = run.load_cases(["q1-x-extra-filter"])
        for label, scale, selected, route, rounds, canonical in (
                ("the canonical benchmark", scales, cases, "default", 3, True),
                ("the generic route", scales, cases, "generic", 3, False),
                ("a case outside the twelve", scales, [*cases, *outside], "default", 3, False),
                ("a partial selection", scales, cases[:2], "default", 3, False),
                ("fewer rounds", scales, cases, "default", 1, False),
                ("fewer scales", scales[:1], cases, "default", 3, False)):
            with self.subTest(label):
                selection = run.bench_selection(
                    argparse.Namespace(scale=scale, route=route, rounds=rounds), selected)
                self.assertEqual((selection["canonical"], selection["route"]), (canonical, route))

    def test_a_case_outside_the_twelve_with_no_cached_reference_is_timing_only(self) -> None:
        for family, verdict in (("canonical", "unverified"), ("novel-pip", "timing-only")):
            with self.subTest(family):
                meta = {"status": "ref-unavailable", "scale": "sf1", "engine": {"rc": 0}, "case": {"family": family}}
                self.assertEqual(run.bench_verdict(meta), verdict)


# Stand-ins for a guarded run: nvidia-smi lists the PIDs in $FAKE_APPS_FILE once (then empties it) and reports 0%
# utilization; the cache drop and cugeo-geometry-query append what they did to $FAKE_EVENTS.
FAKE_SMI = """#!/bin/sh
case "$*" in
  *query-compute-apps*) [ -s "$FAKE_APPS_FILE" ] && cat "$FAKE_APPS_FILE" && : >"$FAKE_APPS_FILE"; exit 0 ;;
  *utilization.gpu*) cat "$FAKE_UTIL_FILE" 2>/dev/null || echo 0 ;;
  *power.limit*) echo "[N/A], 2418 MHz, [N/A]" ;;
  *temperature.gpu*) echo 40 ;;
  *) echo "[N/A]" ;;
esac
"""
# Drop n leaves Cached at n * 100 kB and the device's sectors read at n * 1000, then, as configured, fails, sets the
# GPU's utilization, or lets a foreign process take the GPU while the drop still runs.
FAKE_DROP = """#!/bin/sh
count=$(($(cat "$FAKE_EVENTS.drops" 2>/dev/null || echo 0) + 1))
echo "$count" >"$FAKE_EVENTS.drops"
echo drop >>"$FAKE_EVENTS"
printf 'MemTotal: 1000000 kB\nMemFree: 800000 kB\nMemAvailable: 900000 kB\nBuffers: 10 kB\nCached: %d kB\n' \
  $((count * 100)) >"$FAKE_ROOT/proc/meminfo"
echo "259 1 nvme0n1p1 10 0 $((count * 1000)) 0 0 0 0 0 0 0 0" >"$FAKE_ROOT/proc/diskstats"
[ "$count" != "${FAKE_DROP_FAILS_AT:-0}" ] || { echo "drop_caches: permission denied" >&2; exit 1; }
[ -z "${FAKE_UTIL_AFTER_DROP:-}" ] || echo "$FAKE_UTIL_AFTER_DROP" >"$FAKE_UTIL_FILE"
case " ${FAKE_DROP_FOREIGN_AT:-} " in *" $count "*) echo 1 >"$FAKE_APPS_FILE"; sleep 5 ;; esac
"""
FAKE_SX = """#!/bin/sh
sql=$(cat "$2")
for cache in "$CUDA_CACHE_PATH" "$LIBCUDF_KERNEL_CACHE_PATH"; do
  [ -d "$cache" ] && [ -z "$(ls -A "$cache")" ] || { echo "cache $cache is not a fresh empty directory" >&2; exit 9; }
  printf '0123456789' >"$cache/kernel"
done
echo "run $CUGEO_GPU_EXCLUSIVE_CAP_SECONDS $CUGEO_GPU_HELD" >>"$FAKE_EVENTS"
printf 'MemTotal: 1000000 kB\nMemFree: 700000 kB\nMemAvailable: 800000 kB\nBuffers: 10 kB\nCached: 50000 kB\n' \
  >"$FAKE_ROOT/proc/meminfo"
sectors=$(($(cut -d' ' -f6 "$FAKE_ROOT/proc/diskstats") + 7))
echo "259 1 nvme0n1p1 10 0 $sectors 0 0 0 0 0 0 0 0" >"$FAKE_ROOT/proc/diskstats"
runs=$(grep -c '^run' "$FAKE_EVENTS")
if [ -n "${FAKE_FOREIGN_AT:-}" ] && [ "$runs" = "$FAKE_FOREIGN_AT" ]; then
  echo 1 >"$FAKE_APPS_FILE"
  sleep 5
fi
[ "$runs" != "${FAKE_BUSY_AFTER:-0}" ] || echo 100 >"$FAKE_UTIL_FILE"
printf 'x\n1\n'
"""
FAKE_PGREP = """#!/bin/sh
exit "${FAKE_PGREP_STATUS:-1}"
"""


POWER_SETUP = run.power_setup


# Stand-ins for the README script's build tools: each refuses unless what it consumes exists, writes the artifact
# the real tool would, and appends its step to $FAKE_EVENTS.
FAKE_BUILD_NATIVE = """import os, sys
from pathlib import Path
args = sys.argv[1:]
prefix = Path(args[args.index("--prefix") + 1])
assert args[args.index("--arch") + 1] == "110", args
assert args[-5:] == ["env", "sdk", "manifest", "proj", "cudf"], args
env = prefix / "env/bin"
env.mkdir(parents=True)
for name in ("nvcc", f"{os.uname().machine}-conda-linux-gnu-g++"):
    (env / name).write_text("compiler")
for name in ("cugeo-geometry-cudf-build/libcugeo_geometry_cudf.so", "evidence/cudf-candidate-package-record.json"):
    (prefix / name).parent.mkdir(parents=True, exist_ok=True)
    (prefix / name).write_text("{}")
with open(os.environ["FAKE_EVENTS"], "a") as events:
    events.write(f"build_native:{' '.join(args)}\\n")
"""
FAKE_CARGO = """import os, sys
from pathlib import Path
args = sys.argv[1:]
assert args[args.index("--bin") + 1] == "cugeo-geometry-query", args
assert Path(os.environ["BUILD"], "cugeo-geometry-cudf-build/libcugeo_geometry_cudf.so").is_file()
release = Path(os.environ["CARGO_TARGET_DIR"]) / "release"
release.mkdir(parents=True)
(release / "cugeo-geometry-query").write_text("binary")
with open(os.environ["FAKE_EVENTS"], "a") as events:
    events.write("cargo:cugeo-geometry-query\\n")
"""
FAKE_UV = """import json, os, sys
from pathlib import Path
assert sys.argv[1:5] == ["run", "--no-project", "python", "tools/spatialbench_generalization/run.py"], sys.argv
script, *args = sys.argv[4:]
assert Path(script).is_file(), script
out = Path(args[args.index("--out") + 1])
for name in ("CUGEO_GEOMETRY_QUERY", "CUGEO_GEOMETRY_CUDF_LIBRARY"):
    assert Path(os.environ[name]).is_file(), name
for option in ("--package-record", "--nvcc", "--cxx"):
    assert Path(args[args.index(option) + 1]).is_file(), option
(out / "bench.json").write_text(json.dumps({"argv": [script, *args], "cwd": os.getcwd()} | {
    name: os.environ.get(name) for name in ("CUGEO_GEOMETRY_QUERY", "CUGEO_GEOMETRY_CUDF_LIBRARY", "SPATIALBENCH_DATA",
                                            "SEDONA_SPATIALBENCH", "CUGEO_GPU_LOCK_DIR")}))
with open(os.environ["FAKE_EVENTS"], "a") as events:
    events.write("bench\\n")
"""


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


# Tier: every merge (CPU only; the cache drop, nvidia-smi and cugeo-geometry-query are stand-ins under the real gpu_run).
class BenchGuardTests(unittest.TestCase):
    """cmd_bench through its job seams: before every timed and profiled run it checks the tree and the power setup,
    then gpu_run --exclusive --quiet runs the cache drop and, right after it, the run, with fresh JIT caches; a
    failed preparation stops before the next engine starts, and a run the quiet guard ends is kept as invalid."""

    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        bin_dir = self.dir / "bin"
        bin_dir.mkdir()
        for name, text in (("nvidia-smi", FAKE_SMI), ("drop", FAKE_DROP), ("cugeo-geometry-query", FAKE_SX),
                           ("pgrep", FAKE_PGREP)):
            (bin_dir / name).write_text(text)
            (bin_dir / name).chmod(0o755)
        (self.dir / "locks").mkdir()
        self.root = self.dir / "root"
        (self.root / "proc").mkdir(parents=True)
        (self.root / "proc/meminfo").write_text("MemFree: 1 kB\nMemAvailable: 1 kB\nBuffers: 1 kB\nCached: 9 kB\n")
        (self.root / "proc/diskstats").write_text("259 1 nvme0n1p1 10 0 1 0 0 0 0 0 0 0 0\n")
        (self.root / "proc/stat").write_text("cpu  100 0 100 1000 0 0 0 0 0 0\n")
        self.events = self.dir / "events"
        self.environment = {"PATH": f"{bin_dir}:{os.environ['PATH']}", "CUGEO_GPU_LOCK_DIR": str(self.dir / "locks"),
                            "FAKE_EVENTS": str(self.events), "FAKE_APPS_FILE": str(self.dir / "apps"),
                            "FAKE_UTIL_FILE": str(self.dir / "utilization"), "FAKE_ROOT": str(self.root),
                            "CUGEO_GEOMETRY_CUDF_LIBRARY": "/lib.so", "CUGEO_GEOMETRY_QUERY": str(bin_dir / "cugeo-geometry-query")}
        self.tree_problems: dict[int, str] = {}  # by the check's number, counting from 1
        self.power_from: int | None = None  # the check from which the graphics clock reads 1000 MHz

    def tree_state(self, sha: str) -> str | None:
        with self.events.open("a") as events:
            events.write("tree\n")
        return self.tree_problems.get(self.events.read_text().splitlines().count("tree"))

    def power_setup(self) -> dict:
        with self.events.open("a") as events:
            events.write("power\n")
        observed = POWER_SETUP()
        if self.power_from is not None and self.events.read_text().splitlines().count("power") >= self.power_from:
            observed["application_graphics_clock"] = "1000 MHz"
        return observed

    def idle_tick(self, seconds: float) -> None:
        """Advances the stand-in /proc/stat by 100 idle ticks per CPU, as an idle host would in a second."""
        stat = self.root / "proc/stat"
        fields = stat.read_text().split()
        fields[4] = str(int(fields[4]) + 100 * (os.cpu_count() or 1))
        stat.write_text(" ".join(fields) + "\n")

    def bench(self, rounds: int = 2, quiet: bool = False, cap: int | None = None, **environment: str
              ) -> tuple[int, list[str]]:
        """cmd_bench of q1 and q2 at sf1 for `rounds` rounds with the stand-ins and `environment`, with the real
        quiet_before when `quiet` and each run's window capped at `cap` seconds when given; returns its status and
        the events: tree and power (check_run), drop (the cache drop) and run (cugeo-geometry-query, with the window's cap and
        gpu_run's hold)."""
        out = self.dir / "out"
        args = argparse.Namespace(
            scale=["sf1"], out=str(out), cases=["q1", "q2"], rounds=rounds, timeout=["sf1=60"],
            refs=str(self.dir / "refs"), bin_dir=None, host="h", commit="a" * 40,
            cache_drop=str(self.dir / "bin/drop"), power='{"application_graphics_clock": "2418 MHz"}', no_ref=True,
            ref_timeout=0,
            quiet_wait=0, route="default")
        with mock.patch.dict(os.environ, self.environment | environment), \
                mock.patch.object(run, "cap_owner", return_value="container"), \
                mock.patch.object(run, "tree_state", side_effect=self.tree_state), \
                mock.patch.object(run, "power_setup", side_effect=self.power_setup), \
                mock.patch.object(run, "quiet_before", side_effect=run.quiet_before if quiet
                                  else lambda limit: bench_manifest()["quiet_before"]), \
                mock.patch.object(run, "QUIET_SAMPLE_SECONDS", 0), \
                mock.patch.object(run.time, "sleep", side_effect=self.idle_tick), \
                mock.patch.object(run, "guard_cap",
                                  side_effect=run.guard_cap if cap is None else lambda timeout: cap), \
                mock.patch.object(run, "collect_manifest", return_value=bench_manifest(runs=[], profiled=[])), \
                mock.patch.object(run, "data_root", return_value=self.dir / "data"), \
                mock.patch.object(run, "data_device", return_value="nvme0n1p1"), \
                mock.patch.object(run, "ROOTFS", self.root), \
                contextlib.redirect_stdout(io.StringIO()):
            os.environ.pop("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE", None)
            os.environ.pop("CUGEO_GPU_HELD", None)
            status = run.cmd_bench(args)
        return status, self.events.read_text().splitlines() if self.events.exists() else []

    def test_an_unreadable_diskstats_is_refused_before_any_run(self) -> None:
        (self.root / "proc/diskstats").unlink()
        status, events = self.bench()
        self.assertEqual(status, run.BENCH_REFUSED)
        self.assertEqual(events, [], "no check, drop or run")
        self.assertTrue((self.dir / "out/REFUSED").read_text().startswith("REFUSE diskstats: "))

    def test_every_run_is_preceded_by_its_checks_and_its_cache_drop_in_its_guarded_window(self) -> None:
        status, events = self.bench()
        self.assertEqual(status, 0, (self.dir / "out/REFUSED").read_text() if status else "")
        runs = [index for index, event in enumerate(events) if event.startswith("run ")]
        self.assertEqual(len(runs), 6, "two rounds of q1 and q2, then the profiled runs")
        self.assertEqual(events[:3], ["tree", "power", "drop"], "the preflight checks and its guarded drop")
        for index in runs:
            self.assertEqual(events[index - 3:index], ["tree", "power", "drop"], f"event {index}: {events}")
            _, cap, held = events[index].split(" ", 2)
            self.assertGreaterEqual(int(cap), 60, "the window's cap is at least the scale's timeout")
            [hold] = json.loads(held)
            self.assertEqual((hold["exclusive"], hold["quiet"]), (True, True), "the run is in the guarded window")
        manifest = json.loads((self.dir / "out/manifest.json").read_text())
        entries = manifest["runs"] + manifest["profiled"]
        self.assertEqual({entry["guard"] for entry in entries}, {"quiet"})
        self.assertEqual([entry["jit_cache_bytes"] for entry in entries],
                         [{"CUDA_CACHE_PATH": 10, "LIBCUDF_KERNEL_CACHE_PATH": 10}] * 6,
                         "each run compiled into its own fresh caches")
        self.assertFalse((self.dir / "out/jit").exists(), "the caches are removed after each run")
        # The preflight's drop is the first, so run i follows drop i + 2, which leaves Cached at (i + 2) * 100 kB
        # and the sectors read at (i + 2) * 1000; each run adds 7 sectors and leaves Cached at 50000 kB.
        self.assertEqual([entry["memory_before"]["buff_cache"] for entry in entries],
                         [(10 + (i + 2) * 100) * 1024 for i in range(6)], "sampled right after each run's drop")
        self.assertEqual({entry["memory_after"]["buff_cache"] for entry in entries}, {(10 + 50000) * 1024})
        self.assertEqual([(entry["device_read_bytes_before"], entry["device_read_bytes_after"])
                          for entry in manifest["profiled"]],
                         [((i + 2) * 1000 * 512, ((i + 2) * 1000 + 7) * 512) for i in (4, 5)])
        launched = entries[-1]
        self.assertEqual(launched["command"][:4], [str(run.GPU_RUN), "--exclusive", "--quiet", "--"])
        self.assertIn(run.GUARDED_RUN, launched["command"], "the command holds the guarded drop step")
        self.assertIn(json.dumps([str(self.dir / "bin/drop")]), launched["command"], "and the drop it runs")
        self.assertGreater(launched["command"].index(self.environment["CUGEO_GEOMETRY_QUERY"]),
                           launched["command"].index(run.GUARDED_RUN), "and the engine run after it")
        self.assertEqual(launched["environment"].keys(), {
            "CUDA_CACHE_PATH", "CUGEO_GPU_EXCLUSIVE_CAP_SECONDS", "LIBCUDF_KERNEL_CACHE_PATH",
            "CUGEO_GEOMETRY_CUDF_QUERY_PROFILE"})
        self.assertEqual(launched["environment"]["CUGEO_GPU_EXCLUSIVE_CAP_SECONDS"], str(run.guard_cap(60)))
        self.assertNotIn("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE", entries[0]["environment"])

    def test_the_window_cap_is_the_timeout_plus_the_quiet_wait_drop_and_kill_allowances(self) -> None:
        self.assertEqual([run.guard_cap(timeout) for timeout in (600, 1800, 3600)], [1830, 3030, 4830])

    def test_a_preparation_that_fails_after_the_first_run_starts_no_later_engine(self) -> None:
        # The preflight is the first check and drop; the first run's are the second, so the third is the second run's.
        failures = {"cache-drop": ({"FAKE_DROP_FAILS_AT": "3"}, {}, None), "tree": ({}, {3: "the tree changed"}, None),
                    "power": ({}, {}, 3)}
        for check, (environment, tree_problems, power_from) in failures.items():
            with self.subTest(check):
                self.events.unlink(missing_ok=True)
                Path(f"{self.events}.drops").unlink(missing_ok=True)
                shutil.rmtree(self.dir / "out", ignore_errors=True)
                self.tree_problems, self.power_from = tree_problems, power_from
                status, events = self.bench(**environment)
                self.assertEqual(status, run.BENCH_REFUSED, events)
                self.assertTrue((self.dir / "out/REFUSED").read_text().startswith(f"REFUSE {check}: "),
                                (self.dir / "out/REFUSED").read_text())
                self.assertEqual(sum(event.startswith("run ") for event in events), 1,
                                 f"only the first run started: {events}")

    def test_a_run_another_gpu_process_interrupts_is_kept_as_invalid_and_the_rest_run(self) -> None:
        status, events = self.bench(rounds=1, FAKE_FOREIGN_AT="2")
        self.assertEqual(status, 0, events)
        self.assertEqual(sum(event.startswith("run ") for event in events), 4)
        manifest = json.loads((self.dir / "out/manifest.json").read_text())
        guards = [entry["guard"] for entry in manifest["runs"] + manifest["profiled"]]
        self.assertEqual(guards[0], "quiet")
        self.assertTrue(guards[1].startswith("gpu_run: foreign compute process 1") and guards[1].endswith("(exit 86)"),
                        guards[1])
        self.assertEqual(guards[2:], ["quiet", "quiet"])
        meta = json.loads((self.dir / "out/runs/sf1/q2.1.meta.json").read_text())
        self.assertEqual((meta["status"], meta["detail"], run.bench_verdict(meta)), ("invalid", guards[1], "invalid"))

    def test_a_run_the_guard_ends_before_its_drop_finishes_is_kept_invalid_and_reported_without_samples(self) -> None:
        # Runs, in order: q1.1, q2.1, q1.profiled, q2.profiled; the preflight's is drop 1, so q2.1's is drop 3.
        interruptions = {
            "cap ends before CMD starts": ({"cap": 4, "FAKE_BUSY_AFTER": "1"}, ("--exclusive cap", "ended before CMD "
                                                                                "started"), [1, 2, 3]),
            "exit 86 during the drop": ({"FAKE_DROP_FOREIGN_AT": "3 4"}, ("foreign compute process 1", "(exit 86)"),
                                        [1, 2])}
        for label, (options, words, ended) in interruptions.items():
            with self.subTest(label):
                for path in (self.events, Path(f"{self.events}.drops"), self.dir / "utilization", self.dir / "apps"):
                    path.unlink(missing_ok=True)
                shutil.rmtree(self.dir / "out", ignore_errors=True)
                status, events = self.bench(rounds=1, **options)
                self.assertEqual(status, 0, events)
                out = self.dir / "out"
                manifest = json.loads((out / "manifest.json").read_text())
                entries = manifest["runs"] + manifest["profiled"]
                for index, entry in enumerate(entries):
                    meta = json.loads((out / entry["record"]).read_text())
                    if index in ended:
                        self.assertTrue(all(word in entry["guard"] for word in words), entry["guard"])
                        self.assertEqual((meta["status"], entry["memory_before"]), ("invalid", None))
                        if "device" in entry:
                            self.assertIsNone(entry["device_read_bytes_before"])
                    else:
                        self.assertEqual(entry["guard"], "quiet")
                    if index == 0:
                        meta["status"] = "ok"  # as compare grades it; the stand-in prints no profile to attribute
                        (out / entry["record"]).write_text(json.dumps(meta))
                manifest["selection"] |= {"scales": ["sf1"], "cases": ["q1", "q2"], "rounds": 1}
                (out / "manifest.json").write_text(json.dumps(manifest))
                with contextlib.redirect_stdout(io.StringIO()) as printed:
                    status = run.cmd_bench_report(argparse.Namespace(out=str(out), reproduce=None))
                self.assertEqual(status, 1, printed.getvalue())
                results = read_rows(out / "results.tsv")
                self.assertEqual([(row["case_id"], row["verdict"], row["buff_cache_before"] == "") for row in results],
                                 [("q1", "verified", False), ("q2", "invalid", True)], "the invalid run is kept")
                attribution = {row["case_id"]: row for row in read_rows(out / "attribution.tsv")}
                for index, cid in ((2, "q1"), (3, "q2")):
                    self.assertEqual(attribution[cid]["device_read_bytes"] == "", index in ended, cid)
                summary = {row["case_id"]: row for row in read_rows(out / "summary.tsv")}
                self.assertEqual((summary["q1"]["runs"], summary["q2"]["runs"]), ("1", "0"))
                self.assertIn("round 1 invalid", summary["q2"]["excluded"])

    def test_a_host_whose_quiet_before_condition_cannot_be_read_starts_no_engine(self) -> None:
        for label, environment in (("utilization [N/A] after the preflight", {"FAKE_UTIL_AFTER_DROP": "[N/A]"}),
                                   ("pgrep fails", {"FAKE_PGREP_STATUS": "2"})):
            with self.subTest(label):
                for path in (self.events, Path(f"{self.events}.drops"), self.dir / "utilization"):
                    path.unlink(missing_ok=True)
                shutil.rmtree(self.dir / "out", ignore_errors=True)
                status, events = self.bench(quiet=True, **environment)
                refused = (self.dir / "out/REFUSED").read_text()
                self.assertEqual(status, run.BENCH_REFUSED, events)
                self.assertTrue(refused.startswith("REFUSE quiet: the quiet-before condition cannot be read"),
                                refused)
                self.assertFalse(any(event.startswith("run ") for event in events), events)
        for path in (self.events, Path(f"{self.events}.drops"), self.dir / "utilization"):
            path.unlink(missing_ok=True)
        status, events = self.bench(rounds=1, quiet=True)
        self.assertEqual(status, 0, (self.dir / "out/REFUSED").read_text() if status else "")
        self.assertEqual(json.loads((self.dir / "out/manifest.json").read_text())["quiet_before"],
                         {"waited_seconds": mock.ANY, "cpu_busy": 0.0, "cpus": os.cpu_count(), "gpu_utilization": 0})

    def test_a_preflight_gpu_run_that_fails_refuses_gpu_before_any_drop(self) -> None:
        (self.dir / "utilization").write_text("[N/A]\n")
        status, events = self.bench()
        refused = (self.dir / "out/REFUSED").read_text()
        self.assertEqual(status, run.BENCH_REFUSED, events)
        self.assertTrue(refused.startswith("REFUSE gpu: the guarded cache drop exited 2: gpu_run: error: "), refused)
        self.assertNotIn("drop", events)
        self.assertFalse(any(event.startswith("run ") for event in events), events)


# Tier: every merge (CPU only; run records are written by the test).
class BenchReportTests(unittest.TestCase):
    """bench-report summarizes each query by the median and range of its admitted runs' wall_ms and leaves out every
    run that is not shown correct, or timing-only at SF1000."""

    def setUp(self) -> None:
        self.out = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.out)

    def record(self, scale: str, cid: str, round_number: int, status: str, process_ms: float | None, rc: int = 0,
               family: str = "canonical"):
        runs = self.out / "runs" / scale
        runs.mkdir(parents=True, exist_ok=True)
        meta = {"case": {"id": cid, "family": family}, "scale": scale, "status": status, "detail": status,
                "rows": 1, "ref_rows": 1,
                "engine": {"rc": rc, "wall_ms": (process_ms or 0.0) + 70.0, "process_ms": process_ms, "e2e_ms": None}}
        (runs / f"{cid}.{round_number}.meta.json").write_text(json.dumps(meta))
        return bench_entry(scale, cid, round_number)

    def profiled(self, scale: str, cid: str, status: str, stderr: str = PROFILE, family: str = "canonical") -> dict:
        """The profiled run of `cid` at `scale`: its record, graded `status`, and its stderr."""
        runs = self.out / "runs" / scale
        runs.mkdir(parents=True, exist_ok=True)
        (runs / f"{cid}.profiled.err").write_text(stderr)
        meta = {"case": {"id": cid, "family": family}, "scale": scale, "status": status, "detail": status,
                "rows": 1, "ref_rows": 1,
                "engine": {"rc": 0, "wall_ms": 400.0, "process_ms": 330.0, "e2e_ms": 250.0,
                           "err": str(runs / f"{cid}.profiled.err")}}
        (runs / f"{cid}.profiled.meta.json").write_text(json.dumps(meta))
        return profiled_entry(scale, cid)

    def report(self, runs: list[dict], scales: list[str], cases: list[str], rounds: int,
               profiled: list[dict] | None = None) -> tuple[int, dict, list]:
        manifest = bench_manifest(runs, profiled if profiled is not None else [])
        manifest["selection"] |= {"scales": scales, "cases": cases, "rounds": rounds}
        (self.out / "manifest.json").write_text(json.dumps(manifest))
        with contextlib.redirect_stdout(io.StringIO()):
            status = run.cmd_bench_report(argparse.Namespace(out=str(self.out), reproduce="reproduce here"))
        summary = {(row[0], row[1]): row for row in
                   (line.split("\t") for line in (self.out / "summary.tsv").read_text().splitlines()[1:])}
        results = [line.split("\t") for line in (self.out / "results.tsv").read_text().splitlines()[1:]]
        return status, summary, results

    def test_the_summary_keeps_correct_and_timing_only_runs_and_leaves_out_the_rest(self) -> None:
        runs = [self.record("sf1", "q1", 1, "ok", 120.0), self.record("sf1", "q1", 2, "ok", 100.0),
                self.record("sf1", "q1", 3, "ok", 110.0),
                self.record("sf1", "q2", 1, "ok", 50.0), self.record("sf1", "q2", 2, "wrong", 10.0),
                self.record("sf1", "q2", 3, "ref-unavailable", 20.0),
                self.record("sf1000", "q1", 1, "ref-unavailable", 900.0),
                self.record("sf1000", "q1", 2, "hang", None, rc=124), self.record("sf1000", "q1", 3, "ref-unavailable", 700.0)]
        profiled = [self.profiled("sf1", "q1", "ok"), self.profiled("sf1", "q2", "wrong"),
                    self.profiled("sf1000", "q1", "ref-unavailable")]
        status, summary, results = self.report(runs, ["sf1", "sf1000"], ["q1", "q2"], 3, profiled)
        self.assertEqual(status, 1, "a wrong, uncompared, timed-out or missing run fails the grade")
        # (scale, case, route, runs, median, min, max)
        self.assertEqual(summary[("sf1", "q1")][3:7], ["3", "110.0", "100.0", "120.0"])
        self.assertEqual(summary[("sf1", "q2")][3:7], ["1", "50.0", "50.0", "50.0"])
        self.assertEqual(summary[("sf1", "q2")][-1], "round 2 wrong, round 3 unverified, profiled wrong")
        columns = list(run.SUMMARY_COLUMNS)
        beside = {column: summary[("sf1", "q1")][columns.index(column)]
                  for column in ("profiled_e2e_ms", *run.ATTRIBUTION_TIMES, "device_read_bytes")}
        self.assertEqual(beside, {"profiled_e2e_ms": "250.0", "read_ms": "108.0", "wkb_ms": "20.0",
                                  "operator_ms": "50.0", "advance_ms": "70.0", "other_ms": "72.0",
                                  "device_read_bytes": str(5 << 20)},
                         "the timed median sits beside the profiled run's e2e_ms, attribution and device reads")
        self.assertEqual(summary[("sf1000", "q1")][columns.index("profiled_e2e_ms")], "250.0", "timing-only is kept")
        self.assertEqual(summary[("sf1", "q2")][columns.index("read_ms")], "", "a wrong profiled run is left out")
        attribution = (self.out / "attribution.tsv").read_text().splitlines()
        self.assertEqual(len(attribution), 4, "one row per profiled run")
        self.assertEqual(summary[("sf1000", "q1")][3:7], ["2", "800.0", "700.0", "900.0"])
        self.assertEqual(summary[("sf1000", "q2")][3:7], ["0", "", "", ""], "q2 at sf1000 never ran")
        verdicts = {(row[0], row[1], row[2]): row[4] for row in results}
        self.assertEqual(verdicts[("sf1000", "q1", "1")], "timing-only")
        self.assertEqual(verdicts[("sf1", "q2", "3")], "unverified")
        self.assertEqual(len(results), len(runs), "every run is kept")
        header = (self.out / "results.tsv").read_text().splitlines()[0].split("\t")
        cache = [(row[header.index("buff_cache_before")], row[header.index("buff_cache_after")]) for row in results]
        self.assertEqual(set(cache), {(str(1 << 28), str(1 << 30))}, "each run's page cache before and after")
        readme = (self.out / "README.md").read_text()
        self.assertIn("reproduce here", readme)
        self.assertIn(run.SPAN_LIMITS, readme)
        self.assertIn("| q1 | 110.0 | 100.0 to 120.0 | 3 | 250.0 | 108.0 | 20.0 | 50.0 | 70.0 | 72.0 | 5.0 | none |",
                      readme)
        self.assertIn("- q1: trip (4.5 MB)\n- q2: trip (4.5 MB), zone (0.7 MB)", readme)
        self.assertIn("FAIL sf1000 q2 profiled: no run", readme)

    def test_the_summary_and_readme_record_the_route_and_keep_an_uncompared_case_outside_the_twelve(self) -> None:
        runs = [self.record("sf1", "q1-x-extra-filter", n, "ref-unavailable", 100.0 + n, family="mutate-q1")
                for n in (1, 2)]
        manifest = bench_manifest(runs, [self.profiled("sf1", "q1-x-extra-filter", "ref-unavailable", family="mutate-q1")])
        manifest["selection"] |= {"cases": ["q1-x-extra-filter"], "rounds": 2, "route": "generic"}
        (self.out / "manifest.json").write_text(json.dumps(manifest))
        with contextlib.redirect_stdout(io.StringIO()):
            status = run.cmd_bench_report(argparse.Namespace(out=str(self.out), reproduce=None))
        self.assertEqual(status, 0, "uncompared runs of a case outside the twelve enter the summary")
        row = dict(zip(run.SUMMARY_COLUMNS, (self.out / "summary.tsv").read_text().splitlines()[1].split("\t")))
        self.assertEqual((row["route"], row["runs"], row["median_wall_ms"]), ("generic", "2", "101.5"))
        self.assertIn("route generic (not the canonical benchmark", (self.out / "README.md").read_text())

    def test_an_invalid_run_is_kept_and_left_out_of_the_summary(self) -> None:
        runs = [self.record("sf1", "q1", 1, "ok", 100.0), self.record("sf1", "q1", 2, "invalid", None, rc=86)]
        status, summary, results = self.report(runs, ["sf1"], ["q1"], 2, [self.profiled("sf1", "q1", "ok")])
        self.assertEqual(status, 1, "a run the guard ended fails the grade")
        self.assertEqual(summary[("sf1", "q1")][3:7], ["1", "100.0", "100.0", "100.0"])
        self.assertEqual(summary[("sf1", "q1")][-1], "round 2 invalid")
        self.assertEqual([row[4] for row in results], ["verified", "invalid"], "the invalid run is kept")

    def test_a_profiled_run_the_guard_ended_contributes_nothing_to_the_summary(self) -> None:
        status, summary, _ = self.report([self.record("sf1000", "q4", 1, "ref-unavailable", 100.0)], ["sf1000"],
                                         ["q4"], 1, [self.profiled("sf1000", "q4", "invalid")])
        self.assertEqual(status, 1, "a profiled run the guard ended fails the grade")
        columns = list(run.SUMMARY_COLUMNS)
        beside = {column: summary[("sf1000", "q4")][columns.index(column)]
                  for column in ("profiled_e2e_ms", *run.ATTRIBUTION_TIMES, "device_read_bytes", "excluded")}
        self.assertEqual(beside, {"profiled_e2e_ms": "", "read_ms": "", "wkb_ms": "", "operator_ms": "",
                                  "advance_ms": "", "other_ms": "", "device_read_bytes": "",
                                  "excluded": "profiled invalid"},
                         "the ended run's partial device reads stay out of the summary")
        self.assertIn("| q4 | 100.0 | 100.0 to 100.0 | 1 |  |  |  |  |  |  |  | profiled invalid |",
                      (self.out / "README.md").read_text())
        header, row = (line.split("\t") for line in (self.out / "attribution.tsv").read_text().splitlines())
        self.assertEqual((row[header.index("verdict")], row[header.index("device_read_bytes")]),
                         ("invalid", str(5 << 20)), "the ended run keeps its own row, marked invalid")

    def readme_script(self) -> tuple[str, Path, dict[str, str]]:
        """The README's reproduction script for a one-run report, a host directory with a checkout whose
        tools/build_native.sh is a stand-in and with stand-in cargo and uv (each refusing unless what it consumes
        exists), and the script's inputs there."""
        self.report([self.record("sf1", "q1", 1, "ok", 100.0)], ["sf1"], ["q1"], 1, [self.profiled("sf1", "q1", "ok")])
        reproduce = (self.out / "README.md").read_text().split("## Reproduce", 1)[1]
        script = re.findall(r"```bash\n(.*?)```", reproduce, re.S)[-1]
        work = self.out / "host"
        tools, src, out, locks = work / "tools", work / "src", work / "out", work / "locks"
        for directory in (tools, src / "tools/spatialbench_generalization", out, locks):
            directory.mkdir(parents=True)
        (src / "tools/spatialbench_generalization/run.py").write_text("")
        for path, text in ((src / "tools/build_native.sh", FAKE_BUILD_NATIVE), (tools / "cargo", FAKE_CARGO),
                           (tools / "uv", FAKE_UV)):
            path.write_text(f"#!{sys.executable}\n{text}")
            path.chmod(0o755)
        inputs = {"SRC": str(src), "BUILD": str(work / "build"), "OUT": str(out), "REFS": str(work / "refs"),
                  "SPATIALBENCH_DATA": str(work / "data"), "SEDONA_SPATIALBENCH": str(work / "sedona"),
                  "CUGEO_GPU_LOCK_DIR": str(locks)}
        return script, work, inputs

    def run_script(self, script: str, work: Path, inputs: dict[str, str]) -> subprocess.CompletedProcess:
        return subprocess.run(["bash", "-c", script], capture_output=True, text=True, stdin=subprocess.DEVNULL,
                              env={"PATH": f"{work / 'tools'}:{os.environ['PATH']}", "HOME": str(work),
                                   "FAKE_EVENTS": str(work / "events")} | inputs, timeout=120)

    def test_the_readme_script_builds_the_commit_and_runs_the_recorded_bench_command(self) -> None:
        host = {"benchmark_power": {"power_mode": "MAXN"}}
        (self.out / "host.json").write_text(json.dumps(host))
        script, work, inputs = self.readme_script()
        reproduce = (self.out / "README.md").read_text().split("## Reproduce", 1)[1]
        self.assertEqual(json.loads(re.findall(r"```json\n(.*?)```", reproduce, re.S)[0]), host)
        self.assertNotIn("/log/benchmark-cold", script, "host paths in the command become the script's inputs")
        done = self.run_script(script, work, inputs)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        build, out = Path(inputs["BUILD"]), Path(inputs["OUT"])
        sx, library = build / "cargo-target/release/cugeo-geometry-query", build / "cugeo-geometry-cudf-build/libcugeo_geometry_cudf.so"
        self.assertTrue(sx.is_file() and library.is_file(), "the build produced cugeo-geometry-query and libcugeo_geometry_cudf")
        bench = json.loads((out / "bench.json").read_text())
        self.assertEqual((bench["cwd"], bench["CUGEO_GEOMETRY_QUERY"], bench["CUGEO_GEOMETRY_CUDF_LIBRARY"]),
                         (inputs["SRC"], str(sx), str(library)))
        self.assertEqual((bench["SPATIALBENCH_DATA"], bench["SEDONA_SPATIALBENCH"], bench["CUGEO_GPU_LOCK_DIR"]),
                         (inputs["SPATIALBENCH_DATA"], inputs["SEDONA_SPATIALBENCH"], inputs["CUGEO_GPU_LOCK_DIR"]),
                         "the bench run shares the host's gpu_run lock directory")
        recorded = bench_manifest()["command"][1:]
        hosted = {"--out": str(out), "--refs": inputs["REFS"], "--nvcc": f"{build}/env/bin/nvcc",
                  "--cxx": f"{build}/env/bin/{os.uname().machine}-conda-linux-gnu-g++",
                  "--package-record": str(build / "evidence/cudf-candidate-package-record.json")}
        self.assertEqual(bench["argv"], [hosted.get(recorded[index - 1], word) if index else word
                                         for index, word in enumerate(recorded)])

    def test_the_readme_script_refuses_a_missing_or_empty_input_before_any_build_or_write(self) -> None:
        script, work, inputs = self.readme_script()
        self.assertIsNone(re.search(r"CUGEO_GPU_LOCK_DIR=", script), "the script never picks a lock directory")
        for name in inputs:
            for label, given in (("missing", {key: value for key, value in inputs.items() if key != name}),
                                 ("empty", inputs | {name: ""})):
                with self.subTest(name=name, input=label):
                    done = self.run_script(script, work, given)
                    self.assertNotEqual(done.returncode, 0)
                    self.assertIn(f"{name}: set {name}", done.stderr)
                    self.assertFalse((work / "events").exists(), "no build command ran")
                    self.assertFalse(Path(inputs["BUILD"]).exists(), "nothing was written")
                    self.assertEqual(list(Path(inputs["OUT"]).iterdir()), [])

    def test_a_profile_stage_the_span_table_does_not_name_refuses_the_report(self) -> None:
        unknown = PROFILE.replace('"stage": "aggregate"', '"stage": "mystery"')
        status, printed = self.report_status([self.record("sf1", "q1", 1, "ok", 120.0)], ["sf1"], ["q1"], 1,
                                             [self.profiled("sf1", "q1", "ok", unknown)])
        self.assertEqual(status, run.BENCH_REFUSED)
        self.assertIn("REFUSE profile: the profile has a stage 'mystery'", printed)
        self.assertEqual(sorted(path.name for path in self.out.iterdir()), ["manifest.json", "runs"],
                         "a refused report writes no results, attribution, summary or README")

    def report_status(self, runs: list[dict], scales: list[str], cases: list[str], rounds: int,
                      profiled: list[dict]) -> tuple[int, str]:
        """cmd_bench_report's status and printed output for these runs and selection."""
        manifest = bench_manifest(runs, profiled)
        manifest["selection"] |= {"scales": scales, "cases": cases, "rounds": rounds}
        (self.out / "manifest.json").write_text(json.dumps(manifest))
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            status = run.cmd_bench_report(argparse.Namespace(out=str(self.out), reproduce=None))
        return status, printed.getvalue()

    def test_a_run_that_refused_writes_no_summary(self) -> None:
        (self.out / "REFUSED").write_text("REFUSE gpu: process(es) 4242 hold the GPU\n")
        with contextlib.redirect_stdout(io.StringIO()):
            status = run.cmd_bench_report(argparse.Namespace(out=str(self.out), reproduce=None))
        self.assertEqual(status, run.BENCH_REFUSED)
        self.assertEqual(sorted(path.name for path in self.out.iterdir()), ["REFUSED"])


# Tier: every merge (CPU only; the host's /etc and /sys and nvpmodel are stand-ins).
class PowerSetupTests(unittest.TestCase):
    """On Jetson the power setup is nvpmodel's mode and whether every CPU policy and devfreq device runs at its
    maximum, the state jetson_clocks sets."""

    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        (self.root / "etc").mkdir()
        (self.root / "etc/nv_tegra_release").write_text("# R39 (release), REVISION: 2.1\n")
        for directory, low, high in (("sys/devices/system/cpu/cpufreq/policy0", "scaling_min_freq", "scaling_max_freq"),
                                     ("sys/class/devfreq/gpu", "min_freq", "max_freq")):
            (self.root / directory).mkdir(parents=True)
            (self.root / directory / low).write_text("2000\n")
            (self.root / directory / high).write_text("2000\n")
        bin_dir = self.root / "bin"
        bin_dir.mkdir()
        (bin_dir / "nvpmodel").write_text("#!/bin/sh\nprintf 'NV Power Mode: MAXN\\n0\\n'\n")
        (bin_dir / "nvpmodel").chmod(0o755)
        for patcher in (mock.patch.object(run, "ROOTFS", self.root),
                        mock.patch.dict(os.environ, {"PATH": f"{bin_dir}:{os.environ['PATH']}"})):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_clocks_at_their_maximum_are_on_and_any_below_is_off(self) -> None:
        self.assertEqual(run.power_setup(), {"power_mode": "MAXN", "jetson_clocks": "on"})
        (self.root / "sys/class/devfreq/gpu/min_freq").write_text("1000\n")
        self.assertEqual(run.power_setup(), {"power_mode": "MAXN", "jetson_clocks": "off"})

    def test_an_unreadable_clock_is_none(self) -> None:
        (self.root / "sys/class/devfreq/gpu/max_freq").unlink()
        self.assertIsNone(run.power_setup()["jetson_clocks"])


# Tier: every merge (CPU only; nvidia-smi is a stand-in and the host is not Jetson).
class PowerFieldTests(unittest.TestCase):
    """Off Jetson the power setup is nvidia-smi's power limit and application clocks, one field each, and a field it
    reports unavailable cannot be measured: naming it in --power refuses."""

    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        bin_dir = self.root / "bin"
        bin_dir.mkdir()
        (bin_dir / "nvidia-smi").write_text('#!/bin/sh\necho "$FAKE_POWER"\n')
        (bin_dir / "nvidia-smi").chmod(0o755)
        for patcher in (mock.patch.object(run, "ROOTFS", self.root), mock.patch.object(run, "tree_state"),
                        mock.patch.dict(os.environ, {"PATH": f"{bin_dir}:{os.environ['PATH']}"})):
            patcher.start()
            self.addCleanup(patcher.stop)

    def check(self, smi: str, power: dict) -> str | dict:
        """check_run's measured fields, or its refusal, with nvidia-smi printing `smi` and `power` configured."""
        run.tree_state.return_value = None
        with mock.patch.dict(os.environ, {"FAKE_POWER": smi}):
            try:
                return run.check_run(argparse.Namespace(commit="a" * 40, power=json.dumps(power)))
            except run.BenchRefusal as refusal:
                return str(refusal)

    def test_an_unavailable_field_reads_as_none(self) -> None:
        # "[Requested functionality has been deprecated]" is what a Jetson Thor's nvidia-smi prints for the clocks.
        for unavailable in ("[N/A]", "[Not Supported]", "Not Supported", "N/A",
                            "[Requested functionality has been deprecated]"):
            with self.subTest(unavailable), mock.patch.dict(os.environ, {"FAKE_POWER": f"{unavailable}, 2418 MHz, "
                                                                                      f"{unavailable}"}):
                self.assertEqual(run.power_setup(), {"power_limit": None, "application_graphics_clock": "2418 MHz",
                                                     "application_memory_clock": None})

    def test_only_measurable_configured_fields_pass(self) -> None:
        smi = "[N/A], 2418 MHz, Not Supported"
        self.assertEqual(self.check(smi, {"application_graphics_clock": "2418 MHz"}),
                         {"application_graphics_clock": "2418 MHz"})
        for field, value in (("power_limit", "[N/A]"), ("application_memory_clock", "Not Supported")):
            with self.subTest(field):
                refusal = self.check(smi, {"application_graphics_clock": "2418 MHz", field: value})
                self.assertEqual(refusal, f"REFUSE power: the configured power field(s) ['{field}'] cannot be "
                                          "measured: nvidia-smi or the host reports them unavailable")
        self.assertTrue(self.check(smi, {"application_graphics_clock": "1000 MHz"}).startswith(
            "REFUSE power: the power setup is "))
        self.assertTrue(self.check(smi, {"application_clocks": "2418 MHz, [N/A]"}).startswith(
            "REFUSE config: --power names ['application_clocks']"))


# Tier: every merge (CPU only; /proc/stat, nvidia-smi and pgrep are stand-ins).
class QuietBeforeTests(unittest.TestCase):
    """Before round 1 the host must be quiet: no GPU compute process, GPU utilization at most 5%, at most
    QUIET_BUSY_CPUS of CPU time busy over the sampling interval (from /proc/stat) and no build process; bench waits
    for it and refuses once its limit passes."""

    QUIET = {"compute_apps": [], "gpu_utilization": 5, "cpu_busy": 0.05, "cpus": 14, "build_processes": []}

    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        (self.root / "proc").mkdir()
        bin_dir = self.root / "bin"
        bin_dir.mkdir()
        for name, text in (("nvidia-smi", '#!/bin/sh\ncase "$*" in *utilization*) echo 0 ;; esac\n'),
                           ("pgrep", "#!/bin/sh\nexit 1\n")):
            (bin_dir / name).write_text(text)
            (bin_dir / name).chmod(0o755)
        for patcher in (mock.patch.object(run, "ROOTFS", self.root),
                        mock.patch.dict(os.environ, {"PATH": f"{bin_dir}:{os.environ['PATH']}"})):
            patcher.start()
            self.addCleanup(patcher.stop)

    def sample(self, cpus: int, busy: int, idle: int, iowait: int = 0) -> dict:
        """quiet_sample on `cpus` CPUs whose /proc/stat moves by `busy` user, `idle` idle and `iowait` iowait ticks
        over the interval."""
        stat = self.root / "proc/stat"
        stat.write_text("cpu  1000 5 300 90000 40 0 7 0 0 0\ncpu0 1 0 0 1 0 0 0 0 0 0\n")
        after = f"cpu  {1000 + busy} 5 300 {90000 + idle} {40 + iowait} 0 7 0 0 0\n"
        with mock.patch.object(run.time, "sleep", side_effect=lambda seconds: stat.write_text(after)), \
                mock.patch.object(run.os, "cpu_count", return_value=cpus):
            return run.quiet_sample(5)

    def test_the_cpu_condition_reads_proc_stat_over_the_interval(self) -> None:
        # The idle peaks measured on a Jetson Thor (14 CPUs, 3.86% busy) and a DGX Spark (20 CPUs, 0.08%) pass; one
        # fully busy CPU on either refuses.
        for label, cpus, busy, idle, iowait, problem in (
                ("Thor idle", 14, 386, 9614, 0, None), ("Spark idle", 20, 8, 9992, 0, None),
                ("idle, waiting on I/O", 14, 100, 4900, 5000, None),
                ("one busy CPU of 14", 14, 500, 6500, 0,
                 "the CPUs are 7.1% busy over 5 s, 1.00 of 14 CPUs, above 0.75"),
                ("one busy CPU of 20", 20, 500, 9500, 0,
                 "the CPUs are 5.0% busy over 5 s, 1.00 of 20 CPUs, above 0.75")):
            with self.subTest(label):
                sample = self.sample(cpus, busy, idle, iowait)
                self.assertEqual((sample["compute_apps"], sample["gpu_utilization"], sample["build_processes"]),
                                 ([], 0, []))
                self.assertEqual(run.quiet_problem(sample), problem)

    def test_an_unreadable_proc_stat_refuses_at_once(self) -> None:
        stat = self.root / "proc/stat"
        for label, text, after in (("absent", None, None), ("no cpu line", "intr 1 2 3\n", None),
                                   ("no tick passed", "cpu  1 0 1 10 0 0 0 0 0 0\n", None),
                                   ("gone after the interval", "cpu  1 0 1 10 0 0 0 0 0 0\n", "absent")):
            with self.subTest(label), mock.patch.object(
                    run.time, "sleep", side_effect=lambda seconds: after and stat.unlink()):
                stat.unlink(missing_ok=True)
                if text is not None:
                    stat.write_text(text)
                with self.assertRaises(run.BenchRefusal) as refused:
                    run.quiet_before(60)
                self.assertTrue(str(refused.exception).startswith(
                    "REFUSE quiet: the quiet-before condition cannot be read"), refused.exception)

    def test_each_condition_of_quiet_before(self) -> None:
        self.assertIsNone(run.quiet_problem(self.QUIET))
        for change, problem in (({"compute_apps": ["4242"]}, "process(es) 4242 hold the GPU"),
                                ({"gpu_utilization": 6}, "GPU utilization is 6%, above 5%"),
                                ({"cpu_busy": 0.06}, "the CPUs are 6.0% busy over 5 s, 0.84 of 14 CPUs, above 0.75"),
                                ({"build_processes": ["77 cargo"]}, "build process(es) run: 77 cargo")):
            with self.subTest(problem):
                self.assertEqual(run.quiet_problem(self.QUIET | change), problem)
        for field in ("gpu_utilization", "cpu_busy"):
            self.assertTrue(run.quiet_problem(self.QUIET | {field: None}).startswith(
                "the quiet-before condition cannot be read"))

    def test_bench_waits_for_quiet_and_refuses_once_the_limit_passes(self) -> None:
        busy = self.QUIET | {"cpu_busy": 0.5}
        with mock.patch.object(run, "quiet_sample", side_effect=[busy, self.QUIET]):
            self.assertEqual(run.quiet_before(60) | {"waited_seconds": 0},
                             {"waited_seconds": 0, "cpu_busy": 0.05, "cpus": 14, "gpu_utilization": 5})
        with mock.patch.object(run, "quiet_sample", return_value=busy), self.assertRaises(run.BenchRefusal) as refused:
            run.quiet_before(0)
        self.assertEqual(str(refused.exception),
                         "REFUSE quiet: the CPUs are 50.0% busy over 5 s, 7.00 of 14 CPUs, above 0.75 after 0 s")


# Tier: every merge (CPU only; the helper is a file the test writes).
class CacheDropRecordTests(unittest.TestCase):
    """The manifest records the cache-drop helper the command names last, its SHA-256 and operations."""

    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir)

    def test_the_installed_helper_is_hashed_and_its_operations_listed(self) -> None:
        helper = self.dir / "drop-caches"
        helper.write_text("#!/bin/sh\n# Drops the caches.\nset -eu\nsync\n\necho 3 > /proc/sys/vm/drop_caches\n")
        record = run.cache_drop_record(argparse.Namespace(cache_drop=f"sudo -n {helper}"))
        self.assertEqual(record, {"command": ["sudo", "-n", str(helper)], "helper": str(helper),
                                  "helper_sha256": hashlib.sha256(helper.read_bytes()).hexdigest(),
                                  "operations": ["set -eu", "sync", "echo 3 > /proc/sys/vm/drop_caches"]})
        helper.write_bytes(helper.read_bytes().replace(b"\n", b"\r\n"))
        record = run.cache_drop_record(argparse.Namespace(cache_drop=f"sudo -n {helper}"))
        self.assertEqual(record["helper_sha256"], hashlib.sha256(helper.read_bytes()).hexdigest(),
                         "the hash is of the bytes")

    def test_a_missing_helper_or_command_is_refused(self) -> None:
        with self.assertRaises(run.BenchRefusal) as refused:
            run.cache_drop_record(argparse.Namespace(cache_drop=f"sudo -n {self.dir / 'absent'}"))
        self.assertTrue(str(refused.exception).startswith(f"REFUSE cache-drop: the cache-drop helper "
                                                          f"{self.dir / 'absent'} cannot be read"))
        with self.assertRaises(run.BenchRefusal) as refused:
            run.cache_drop_record(argparse.Namespace(cache_drop=""))
        self.assertTrue(str(refused.exception).startswith("REFUSE config: "))


# Tier: every merge (CPU only; the host's /proc/meminfo is a stand-in).
class HostSampleTests(unittest.TestCase):
    """A run's memory sample is MemAvailable, MemFree and the page cache (Buffers plus Cached) in bytes."""

    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        (self.root / "proc").mkdir()
        patcher = mock.patch.object(run, "ROOTFS", self.root)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_the_page_cache_is_buffers_plus_cached_and_a_missing_line_is_none(self) -> None:
        meminfo = self.root / "proc/meminfo"
        meminfo.write_text("MemTotal: 1000 kB\nMemFree: 600 kB\nMemAvailable: 900 kB\nBuffers: 10 kB\n"
                           "Cached: 200 kB\nSwapCached: 0 kB\n")
        self.assertEqual(run.host_sample()["memory"],
                         {"mem_available": 900 * 1024, "mem_free": 600 * 1024, "buff_cache": 210 * 1024})
        meminfo.write_text("MemTotal: 1000 kB\nMemFree: 600 kB\nMemAvailable: 900 kB\nCached: 200 kB\n")
        self.assertIsNone(run.host_sample()["memory"]["buff_cache"])



# Tier: every merge (CPU only; profile lines are written by the test, and the engine's sources are read as text).
class ProfileAttributionTests(unittest.TestCase):
    """attribute_profile sums each stage's time into its PROFILE_SPANS bucket, leaves the rest of end_to_end in
    other_ms, and refuses a stage the table does not name; the table names exactly the stages the engine emits."""

    def test_each_stage_adds_to_its_bucket_and_other_is_the_rest_of_end_to_end(self) -> None:
        self.assertEqual(run.attribute_profile(PROFILE), PROFILE_ATTRIBUTION)

    def test_an_unknown_stage_refuses_instead_of_landing_in_other(self) -> None:
        for stage in ("mystery", "end_to_end_v2", "Parquet_read"):
            with self.subTest(stage=stage):
                with self.assertRaisesRegex(run.BenchRefusal, rf"REFUSE profile: the profile has a stage '{stage}'"):
                    run.attribute_profile(PROFILE + profile_line(stage, elapsed_ms=1.0))

    def test_a_span_without_its_time_or_a_profile_without_end_to_end_refuses(self) -> None:
        for broken in (PROFILE.replace('"elapsed_ms": 50.0, ', ""), PROFILE.replace('"elapsed_ms": 100.0', '"elapsed_ms": -1'),
                       PROFILE.replace(profile_line("end_to_end", elapsed_ms=250.0), "")):
            with self.subTest(broken=broken[-120:]):
                with self.assertRaises(run.BenchRefusal):
                    run.attribute_profile(broken)

    def test_the_span_table_names_exactly_the_stages_the_engine_emits(self) -> None:
        patterns = (re.compile(r'\\"stage\\":\\"([a-z_]+)\\"'), re.compile(r'"stage":\s*"([a-z_]+)"'))
        emitted = {}
        for directory in ("crates/execution/src", "backends/cudf/src"):
            for path in sorted((ROOT / directory).rglob("*")):
                if path.suffix in (".rs", ".cpp", ".cu", ".hpp", ".h"):
                    text = path.read_text(errors="replace")
                    for pattern in patterns:
                        for stage in pattern.findall(text):
                            emitted.setdefault(stage, path.relative_to(ROOT).as_posix())
        self.assertGreater(len(emitted), 30, "the scan found the engine's stages")
        self.assertEqual(sorted(set(emitted) - set(run.PROFILE_SPANS)), [], "stages the engine emits")
        self.assertEqual(sorted(set(run.PROFILE_SPANS) - set(emitted)), [], "stages the engine no longer emits")
        for stage, span in run.PROFILE_SPANS.items():
            with self.subTest(stage=stage):
                self.assertTrue(any(emitted[stage].endswith(source.strip().split("/")[-1])
                                    for source in span.source.split(",")), (emitted[stage], span.source))


# Tier: every merge (CPU only; the host's /proc/diskstats and a /dev/mapper link are stand-ins).
class DeviceReadTests(unittest.TestCase):
    """The data device's bytes read are /proc/diskstats' sectors read times 512, for the device that holds the
    data, with a device-mapper link resolved to its dm-N name."""

    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        (self.root / "proc").mkdir()
        (self.root / "proc/diskstats").write_text(
            " 259       0 nvme0n1 900 0 70000 10 0 0 0 0 0 0 0\n"
            " 259       2 nvme0n1p2 812 3 65536 17 41 9 880 5 0 30 22\n"
            " 252       3 dm-3 12 0 2048 1 0 0 0 0 0 1 1\n")
        patcher = mock.patch.object(run, "ROOTFS", self.root)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_bytes_read_are_sectors_read_times_512_for_the_named_device(self) -> None:
        self.assertEqual(run.device_read_bytes("nvme0n1p2"), 65536 * 512)
        self.assertEqual(run.device_read_bytes("dm-3"), 2048 * 512)
        self.assertIsNone(run.device_read_bytes("sda1"), "a device diskstats does not list")

    def test_the_data_device_resolves_a_mapper_link_to_its_diskstats_name(self) -> None:
        (self.root / "dev/mapper").mkdir(parents=True)
        (self.root / "dev/dm-3").write_text("")
        (self.root / "dev/mapper/vg-data").symlink_to("../dm-3")
        for device, name in ((str(self.root / "dev/mapper/vg-data"), "dm-3"), ("/dev/nvme0n1p2", "nvme0n1p2")):
            with self.subTest(device=device), mock.patch.object(
                    run, "storage", return_value={"device": device, "filesystem": "ext4", "model": "x"}):
                self.assertEqual(run.data_device(Path("/data/sf1")), name)
        with mock.patch.object(run, "storage", return_value=None):
            self.assertIsNone(run.data_device(Path("/data/sf1")))

if __name__ == "__main__":
    unittest.main()
