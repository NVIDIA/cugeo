#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Time each pilot workflow, step by step and end to end, in cuGeo, SedonaDB, DuckDB Spatial and
GeoPandas beside PostGIS, timing only steps whose results match PostGIS's.

Evidence writer. Run from `cugeo-geometry` on a release build:

    tools/gpu_run --exclusive --timeout 1800 -- uv run python tools/pilot_workflow_timing.py \\
        --inputs DIR --work DIR --out FILE [--scale N]... [--workflow W]... [--engine E]... \\
        [--postgis-rows FILE]... [--postgis-answers DIR]
    uv run python tools/pilot_workflow_timing.py coverage FILE... [--scale N]... [--workflow W]... \\
        [--engine E]...

`--inputs` holds the seven seeded GeoParquet layers per scale at `<inputs>/<scale>/<layer>.parquet`,
each with the row count `pilot_workflow_input_scale.counts` gives that scale; a root that lacks a
layer or holds another count is refused (`check_inputs`). `uv run python
tools/pilot_workflow_input_scale.py materialize --root DIR` writes that tree. Every pilot workflow runs at
its first case not declared empty, in two forms: complete (end to end) and staged, without the
`wrong_` negative-control stages. Each workflow table is a seeded layer (`LAYERS`) in the schema of
the tiny input the workflow's Session test reads: a field takes the layer's column of that name,
else a value `DERIVED` computes from the row, else (first field) the layer's key, else the layer's
payload. A table that differs from its layer is written to `<work>/<scale>/<workflow>/`. A
workflow with a table no seeded layer supplies is `unavailable` in every engine, form and step.

PostGIS is the reference, and no part of this tool runs it. Its answers come as stored files,
produced outside the repository by the pinned PostGIS on the same SQL and inputs:
`--postgis-rows` holds JSON lines, one per workflow, scale and form, with `engine` `postgis` and
its `stages` (each step's `status`, and for `timed` its `rows`, its median `seconds` and its
`samples_s`); `--postgis-answers` holds, at `<dir>/<scale>/<workflow>/`, each staged answer as
`answers/<binding>.parquet` and the complete form's as `complete.parquet`, geometry as `geom`
geoarrow.wkb. The stored records are copied to `--out`; only the answers gate.

Each engine (`ENGINES`, in that order; `--engine` selects) runs each workflow and scale in fresh
processes: cuGeo in this interpreter, after waiting up to `--quiet-wait` seconds for no foreign GPU
compute process; SedonaDB in the `--sedona-project` uv project; DuckDB and GeoPandas in this
project's `pilot-engines` dependency group, locked, in an isolated environment. cuGeo's session takes `--cugeo-memory-limit` bytes as its
`device_memory_limit`. A process that cannot import its engine makes every step
`unavailable`. The SQL engines (`SQL_ENGINES`) run both forms and read the input Parquet files
directly at each query, with no load or index; a stage reads the engine's own results of the
stages before it, held in the engine's memory (cuGeo: the device Result registered in the
session; SedonaDB: a memtable view; DuckDB: a temporary table). GeoPandas runs the complete form
only, as `pilot_workflow_dataframes` implements it, reading the input files inside the step. A form's last result is copied to
host Arrow, and that copy is part of its last stage. A form runs once cold (its first execution
in the process) and `--repeat` times warm when the cold run took under `LONG_SECONDS`.

SedonaDB and DuckDB run the PostGIS SQL through their `DIALECTS` rules, each a named rewrite of
one function the dialects spell differently; a step lists the rules it used. A step whose SQL
needs a feature the dialect lists as missing is `unsupported`, unless the dialect holds a rewrite
of that step. DuckDB runs with `integer_division`, PostgreSQL's integer `/`.

Every engine is gated on PostGIS's full answers. First an untimed process runs each form once and
keeps each step's result. A step passes when its full result matches its stored answer
(`references`: a stage's own; the complete form's, or without one the staged answer of the stage
the Session tests compare the complete form with) by the pilot comparator's value rules for a
run that computes every stage itself (`compare`). A step that differs is `incorrect` with the
difference, one with no stored answer `unverified`, whatever its row count; a failure keeps its class
(`unsupported`, `resource-limit`, `error`), a killed process `timeout`; a stage reading a
held-back stage with no PostGIS answer is `not run`. Only steps that passed are timed, in a second
process; the others have no time and are not run there. In a staged form, a stage that fails or
is held back is replaced by its PostGIS answer when there is one, and each later stage lists the
answers it read, directly or through earlier stages. The timed process's row counts are gated
on the answers'. cuGeo profiles each staged run's retained state outside its time: the
`RESIDENCY` counts of the results the form registered (`residency_delta`) and, per step,
`eviction_rebuild` when a run decoded or indexed again after an eviction. A process over `--engine-timeout` seconds is killed: its unfinished stage is
`timeout` and the stages after it `not run`.

`--out` (refused when it exists) gets one JSON record per workflow, scale, form and engine: the
stored `postgis` records it read, then each engine's, holding its `stages`: each step's status
(`STATUSES`), rows and seconds (cold, warm runs and warm median), cuGeo's residency counts, the
answer's row count, the PostGIS answers it read and, for the dialect
engines, the rules used. A record also holds the GPU, the commit, `postgis_source` (`stored`, or
`none` without a stored record), host load, the CPUs the process may use, the engine's versions
and settings and, for cuGeo, whether a foreign GPU compute process was seen and the native build
type. An unknown `--workflow` or `--engine` is refused. `coverage` reads records and fails, naming
each, on the problems `coverage` finds against the corpus's cases and stages (`corpus_cells`). Exit 1 when a cuGeo step is incorrect or unverified, an engine process
fails, a planned cell of the run has no record or no record is written; the records are written
first.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import signal
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

LAYERS = {"flood_zones": "zones", "vegetation": "zones", "habitat": "zones", "lines": "network",
          "waterways": "network", "protected_areas": "exclusion_zones", "pois": "transit",
          "poles": "transit", "stops": "transit", "incidents": "transit", "zips": "parcels",
          "states": "admin_boundary"}


def _ring_centre(blob: bytes, axis: int) -> float:
    """Mean of the first ring's vertices, without the closing one, of little-endian 2D Polygon WKB."""
    count = struct.unpack_from("<I", blob, 9)[0] - 1
    return sum(struct.unpack_from("<d", blob, 13 + 16 * index + 8 * axis)[0]
               for index in range(count)) / count


DERIVED = {
    "occupants": lambda key, blob, case: key % 7,
    "policy_class": lambda key, blob, case: key % 3,
    "poi_type": lambda key, blob, case: key % 3,
    "pole_type": lambda key, blob, case: key % 3,
    "intptlon10": lambda key, blob, case: _ring_centre(blob, 0),
    "intptlat10": lambda key, blob, case: _ring_centre(blob, 1),
    "stusps": lambda key, blob, case: case["name"],
}
LONG_SECONDS = 60.0
ENGINES = ("sedona", "duckdb", "geopandas", "cugeo")
SQL_ENGINES = ("cugeo", "sedona", "duckdb")
STATUSES = ("timed", "incorrect", "unverified", "unsupported", "resource-limit", "timeout", "error",
            "not run", "unavailable")


def _envelope(args):
    xmin, ymin, xmax, ymax, srid = args
    return (f"ST_SetSRID(ST_Envelope(ST_GeomFromWKT(concat('LINESTRING (', {xmin}, ' ', {ymin}, "
            f"', ', {xmax}, ' ', {ymax}, ')'))), {srid})")


# Each rule: (name, function, rewrite of its argument list or None to keep the call). SedonaDB
# decodes a GeoParquet WKB column on read, so the PostGIS decode of that column is a SRID label.
# SedonaDB prints a float in its shortest round-trip form, so the envelope's WKT is exact.
SEDONA_RULES = (
    ("ST_GeomFromWKB(column, srid) -> ST_SetSRID(column, srid)", "ST_GeomFromWKB",
     lambda args: f"ST_SetSRID({args[0]}, {args[1]})" if len(args) == 2 else None),
    ("aggregate ST_Union(g) -> ST_Union_Agg(g)", "ST_Union",
     lambda args: f"ST_Union_Agg({args[0]})" if len(args) == 1 else None),
    ("aggregate ST_Collect(g) -> ST_Collect_Agg(g)", "ST_Collect",
     lambda args: f"ST_Collect_Agg({args[0]})" if len(args) == 1 else None),
    ("ST_MakePoint(x, y) -> ST_Point(x, y)", "ST_MakePoint",
     lambda args: f"ST_Point({args[0]}, {args[1]})" if len(args) == 2 else None),
    ("ST_MakeEnvelope(xmin, ymin, xmax, ymax, srid) -> envelope of a WKT LINESTRING with that SRID",
     "ST_MakeEnvelope", lambda args: _envelope(args) if len(args) == 5 else None),
    ("GeometryType(g) -> upper(ST_GeometryType(g) without its ST_ prefix)", "GeometryType",
     lambda args: f"upper(replace(ST_GeometryType({args[0]}), 'ST_', ''))"),
)
SEDONA_MISSING = {
    r"\bST_CollectionExtract\s*\(": "no ST_CollectionExtract in SedonaDB",
    r"\bLATERAL\b": "no correlated LATERAL in SedonaDB's physical planner",
}
SEDONA_REWRITES = {
    ("insurance", "clipped"): ("LATERAL (SELECT expression) -> derived table", """
SELECT parcel_id, policy_class, ST_Area(geom) AS parcel_area, geom
FROM (
    SELECT p.parcel_id, p.policy_class,
           ST_Intersection(ST_GeomFromWKB(p.geometry, 0), a.geom) AS geom
    FROM parcels p CROSS JOIN (
        SELECT ST_Union(ST_GeomFromWKB(geometry, 0)) AS geom FROM admin_boundary
    ) a
) g
WHERE ST_GeometryType(geom) IN ('ST_Polygon', 'ST_MultiPolygon')
  AND ST_Area(geom) > 0
"""),
}


_POSTGIS_TYPES = {name.upper(): f"ST_{name}" for name in (
    "Point", "LineString", "Polygon", "MultiPoint", "MultiLineString", "MultiPolygon", "GeometryCollection")}


def _duckdb_type(args):
    cases = " ".join(f"WHEN '{duck}' THEN '{postgis}'" for duck, postgis in _POSTGIS_TYPES.items())
    return f"(CASE ST_GeometryType({args[0]})::VARCHAR {cases} END)"


# DuckDB reads the WKB column as BLOB (enable_geoparquet_conversion off), so the PostGIS decode
# stays in the query; its GEOMETRY carries no SRID.
DUCKDB_RULES = (
    ("ST_GeomFromWKB(column, srid) -> ST_GeomFromWKB(column)", "ST_GeomFromWKB",
     lambda args: f"ST_GeomFromWKB({args[0]})" if len(args) == 2 else None),
    ("ST_SetSRID(g, srid) -> g", "ST_SetSRID", lambda args: args[0] if len(args) == 2 else None),
    ("aggregate ST_Union(g) -> ST_Union_Agg(g)", "ST_Union",
     lambda args: f"ST_Union_Agg({args[0]})" if len(args) == 1 else None),
    ("aggregate ST_Collect(g) -> ST_Collect(list(g))", "ST_Collect",
     lambda args: f"ST_Collect(list({args[0]}))" if len(args) == 1 else None),
    ("ST_MakePoint(x, y) -> ST_Point(x, y)", "ST_MakePoint",
     lambda args: f"ST_Point({args[0]}, {args[1]})" if len(args) == 2 else None),
    ("ST_UnaryUnion(g) -> ST_Union_Agg of ST_Dump(g)", "ST_UnaryUnion",
     lambda args: f"(SELECT ST_Union_Agg(part.geom) FROM (SELECT unnest(ST_Dump({args[0]})) AS part))"),
    ("ST_MakeEnvelope(xmin, ymin, xmax, ymax, srid) -> ST_MakeEnvelope(xmin, ymin, xmax, ymax)",
     "ST_MakeEnvelope", lambda args: f"ST_MakeEnvelope({', '.join(args[:4])})" if len(args) == 5 else None),
    ("ST_Buffer(g, r, 'quad_segs=N') -> ST_Buffer(g, r, N)", "ST_Buffer",
     lambda args: (f"ST_Buffer({args[0]}, {args[1]}, {match[1]})" if len(args) == 3 and
                   (match := re.fullmatch(r"'quad_segs=(\d+)'", args[2])) else None)),
    ("ST_GeometryType(g) -> PostGIS's ST_ type name", "ST_GeometryType", _duckdb_type),
    ("GeometryType(g) -> ST_GeometryType(g)::VARCHAR", "GeometryType",
     lambda args: f"ST_GeometryType({args[0]})::VARCHAR"),
)
DUCKDB_MISSING = {r"\bST_DistanceSphere\s*\(": "no ST_DistanceSphere with a radius in DuckDB Spatial"}
DIALECTS = {"sedona": (SEDONA_RULES, SEDONA_MISSING, SEDONA_REWRITES),
            "duckdb": (DUCKDB_RULES, DUCKDB_MISSING, {})}


def _close(sql: str, start: int) -> int:
    """The index of the parenthesis closing the one at `start`, skipping string literals."""
    depth, index = 0, start
    while index < len(sql):
        char = sql[index]
        if char == "'":
            index = sql.index("'", index + 1)
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return index
        index += 1
    raise ValueError("unbalanced parentheses")


def _arguments(text: str) -> list[str]:
    """`text` split at its top-level commas, each part stripped."""
    parts, depth, start, index = [], 0, 0, 0
    while index < len(text):
        char = text[index]
        if char == "'":
            index = text.index("'", index + 1)
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == "," and depth == 0:
            parts.append(text[start:index].strip())
            start = index + 1
        index += 1
    return parts + [text[start:].strip()]


def _rewrite_calls(sql: str, function: str, rewrite) -> tuple[str, bool]:
    """`sql` with each call of `function` (inner calls first) replaced by `rewrite(arguments)`
    when that is not None; and whether any call was replaced."""
    out, used, index = [], False, 0
    pattern = re.compile(rf"\b{function}\s*\(", re.I)
    while match := pattern.search(sql, index):
        end = _close(sql, match.end() - 1)
        inner, inner_used = _rewrite_calls(sql[match.end():end], function, rewrite)
        replaced = rewrite(_arguments(inner))
        out.append(sql[index:match.start()])
        out.append(f"{sql[match.start():match.end()]}{inner})" if replaced is None else replaced)
        used |= inner_used or replaced is not None
        index = end + 1
    return "".join(out) + sql[index:], used


def engine_sql(engine: str, workflow: str, step: str, sql: str) -> dict:
    """`engine`'s form of one PostGIS step: `{"sql", "rules"}` naming each rewrite used, or
    `{"cannot": reason}`. cuGeo runs the PostGIS SQL as written."""
    if engine not in DIALECTS:
        return {"sql": sql, "rules": []}
    dialect_rules, missing, rewrites = DIALECTS[engine]
    sql = re.sub(r"--[^\n]*", "", sql)
    rules = []
    if (workflow, step) in rewrites:
        name, sql = rewrites[workflow, step]
        rules.append(name)
    for pattern, reason in missing.items():
        if re.search(pattern, sql, re.I):
            return {"cannot": reason}
    for name, function, rewrite in dialect_rules:
        sql, used = _rewrite_calls(sql, function, rewrite)
        if used:
            rules.append(name)
    return {"sql": sql, "rules": rules}


def derive(layer: pa.Table, target: pa.Schema, case: dict) -> pa.Table:
    """`layer` in `target`'s fields, keeping the layer's schema metadata unless `target`'s CRS differs."""
    key, payload = layer.column_names[0], [n for n in layer.column_names[1:] if n != "geometry"]
    columns = []
    for index, field in enumerate(target):
        if field.name in layer.column_names:
            values = layer[field.name]
        elif field.name in DERIVED:
            values = pa.array([DERIVED[field.name](k, g, case) for k, g in
                               zip(layer[key].to_pylist(), layer["geometry"].to_pylist())])
        elif index == 0:
            values = layer[key]
        elif payload:
            values = layer[payload[0]]
        else:
            raise ValueError(f"{field.name}: no seeded source")
        columns.append(values.cast(field.type))
    metadata = layer.schema.metadata
    geo = json.loads(metadata[b"geo"])
    crs = json.loads(target.metadata[b"geo"])["columns"]["geometry"]["crs"]
    if geo["columns"]["geometry"]["crs"] != crs:
        geo["columns"]["geometry"]["crs"] = crs
        metadata = {b"geo": json.dumps(geo).encode()}
    return pa.Table.from_arrays(columns, schema=pa.schema(list(target), metadata=metadata))


def gate(expected: int, observed: int) -> str | None:
    """The refusal of a run whose row count is not the verified count; None when they agree."""
    return None if observed == expected else f"row count {observed} differs from PostGIS {expected}"


def _median(samples):
    return statistics.median(samples) if samples else None


RESIDENCY = ("geometry_evictions", "index_evictions", "decodes_after_eviction", "indexes_after_eviction")


def residency(tables) -> dict:
    """`{(id, column): PreparedGeometryStats}` of every cuGeo RegisteredTable in `tables`: the
    session's retained-state profile of the results a staged form registered."""
    import cugeo.geometry as geometry
    return {(id(table), column): stats for table in tables if isinstance(table, geometry.RegisteredTable)
            for column, stats in (table.stats() or {}).items()}


def residency_delta(before: dict, after: dict) -> dict:
    """One step's `RESIDENCY` counts from the `residency` profiles around it: retained geometries
    and indexes evicted, geometry decodes that followed an eviction (every decode of a column but
    its first), and index preparations that followed an eviction (all of a column's preparations
    after such a decode, else those after an index eviction of the geometry held)."""
    out = dict.fromkeys(RESIDENCY, 0)
    for key, now in after.items():
        was = before.get(key)
        redecodes = max(now.decodes - 1, 0) - (max(was.decodes - 1, 0) if was else 0)
        out["geometry_evictions"] += now.geometry_evictions - (was.geometry_evictions if was else 0)
        out["decodes_after_eviction"] += redecodes
        if redecodes:
            out["index_evictions"] += now.index_evictions
            out["indexes_after_eviction"] += now.index_preparations
        elif was:
            out["index_evictions"] += now.index_evictions - was.index_evictions
            if was.index_evictions:
                out["indexes_after_eviction"] += now.index_preparations - was.index_preparations
    return out


def engine_row(outcome: dict) -> dict:
    """One step of one engine, ungated: `unavailable`, `unsupported`, `timeout`, `not run` or the
    failure's class, each with the reason, else `ran` with the cold run's rows and seconds, the
    warm runs after it and, where the engine profiles it, each run's `RESIDENCY` counts with
    `eviction_rebuild`: whether a run decoded or indexed again after an eviction."""
    runs = outcome.get("runs", [])
    if outcome.get("error") is not None:
        return {"status": outcome["error"].get("disposition", "error"), "reason": outcome["error"]}
    for key, status in (("unavailable", "unavailable"), ("cannot run", "unsupported"),
                        ("timeout", "timeout"), ("not run", "not run")):
        if outcome.get(key) is not None:
            return {"status": status, "reason": outcome[key]}
    if not runs:
        return {"status": "not run", "reason": "no run"}
    warm = [run["seconds"] for run in runs[1:]]
    row = {"status": "ran", "rows": runs[0]["rows"], "cold_s": runs[0]["seconds"], "warm_s": warm,
           "warm_median_s": _median(warm)}
    if all(run.get("residency") is not None for run in runs):
        row["residency"] = [run["residency"] for run in runs]
        row["eviction_rebuild"] = any(r["decodes_after_eviction"] or r["indexes_after_eviction"]
                                      for r in row["residency"])
    return row


def step_row(expected: int | None, outcome: dict, difference: str | None = None) -> dict:
    """One step gated on its stored PostGIS answer, of `expected` rows (None without one):
    `unverified` without an answer, `incorrect` when the value check's `difference` is set or a
    run's row count differs from `expected`, each with its count and the reason and no time; else
    `timed`. A step that did not run keeps its `engine_row` status."""
    row = engine_row(outcome)
    if row["status"] != "ran":
        return row
    if expected is None:
        return {"status": "unverified", "reason": "no stored PostGIS answer", "rows": row["rows"]}
    refusal = difference or next(filter(None, (gate(expected, run["rows"]) for run in outcome["runs"])), None)
    if refusal is not None:
        return {"status": "incorrect", "reason": refusal, "rows": row["rows"]}
    return dict(row, status="timed")


class CugeoEngine:
    def __init__(self, tables: dict, spec: dict):
        import cugeo.geometry as geometry
        self.geometry, self.error = geometry, geometry.QueryError
        self.files = {name: geometry.table_from_file(path) for name, path in tables.items()}
        self.session = geometry.Session(device_memory_limit=spec.get("cugeo_memory_limit"))
        self.reset()

    def reset(self):
        self.bound = dict(self.files)

    def profile(self) -> dict:
        return residency(self.bound.values())

    def cannot(self, query: str) -> str | None:
        return None

    def substitute(self, binding: str, path: str):
        self.files[binding] = self.session.table_from_arrow(pq.read_table(path))
        self.bound[binding] = self.files[binding]

    def stage(self, query: str, binding: str | None, last: bool, keep: bool):
        result = self.session.sql(query, tables=self.bound, geometry_encoding="wkb")
        rows = len(result)
        if binding is not None:
            self.bound[binding] = self.session.table_from_arrow(result)
        table = result.to_arrow() if last or keep else None
        return rows, table if keep else None

    def describe(self, exc) -> dict:
        disposition = {"missing_capability": "unsupported", "unsupported_meaning": "unsupported",
                       "resource_limit": "resource-limit"}.get(exc.refusal_class, "error")
        return {"disposition": disposition, "refusal_class": exc.refusal_class, "stage": exc.stage,
                "layer": exc.layer, "sql_code": exc.sql_code, "native_status": exc.native_status,
                "message": str(exc)}

    def identity(self) -> dict:
        library = Path(self.geometry.build_identity().library)
        cache = (library.parent / "CMakeCache.txt").read_text()
        return {"build_type": re.search(r"^CMAKE_BUILD_TYPE:\w+=(.*)$", cache, re.M)[1],
                "library": str(library)}


class SedonaEngine:
    def __init__(self, tables: dict, spec: dict):
        import sedonadb
        self.sd, self.error = sedonadb.connect(), Exception
        for name, path in tables.items():
            self.sd.read_parquet(path).to_view(name, overwrite=True)

    def reset(self):
        pass

    def cannot(self, query: str) -> str | None:
        return None

    def substitute(self, binding: str, path: str):
        # SedonaDB reads a geoarrow.wkb Parquet column inconsistently; decode it from plain binary.
        table = pq.read_table(path)
        table = table.cast(pa.schema([pa.field(f.name, pa.binary() if f.name == "geom" else f.type)
                                      for f in table.schema]))
        self.sd.create_data_frame(table).to_view("answer", overwrite=True)
        columns = ", ".join("ST_GeomFromWKB(geom) AS geom" if name == "geom" else f'"{name}"'
                            for name in table.schema.names)
        self.sd.sql(f"SELECT {columns} FROM answer").to_memtable().to_view(binding, overwrite=True)
        self.sd.drop_view("answer")

    def stage(self, query: str, binding: str | None, last: bool, keep: bool):
        try:
            frame = self.sd.sql(query)
            if last:
                table = frame.to_arrow_table()
                return table.num_rows, table if keep else None
            table = frame.to_memtable()
            table.to_view(binding, overwrite=True)
            return table.count(), table.to_arrow_table() if keep else None
        except BaseException as exc:
            # A Rust panic surfaces as pyo3_runtime.PanicException, a BaseException that no
            # module exports; it fails this stage, not the process.
            if type(exc).__module__ != "pyo3_runtime":
                raise
            raise RuntimeError(f"SedonaDB panic: {exc}") from None

    def describe(self, exc) -> dict:
        return {"disposition": "error", "message": f"{type(exc).__name__}: {exc}"}

    def identity(self) -> dict:
        import importlib.metadata
        return {"sedonadb": importlib.metadata.version("sedonadb")}


class DuckdbEngine:
    def __init__(self, tables: dict, spec: dict):
        import duckdb
        self.duckdb, self.error = duckdb, duckdb.Error
        self.con = duckdb.connect()
        self.con.sql("INSTALL spatial")
        self.con.sql("LOAD spatial")
        self.con.sql("SET enable_geoparquet_conversion = false")
        self.con.sql("SET integer_division = true")
        # DuckDB spills to `.tmp` under the working directory, the checkout, by default.
        self.spill = tempfile.TemporaryDirectory(prefix="pilot-duckdb-")
        self.con.sql(f"SET temp_directory = '{self.spill.name}'")
        for name, path in tables.items():
            self.con.sql(f"CREATE VIEW \"{name}\" AS SELECT * FROM read_parquet('{path}')")

    def reset(self):
        pass

    def cannot(self, query: str) -> str | None:
        return None

    def _arrow(self, relation):
        columns = ", ".join(f'ST_AsWKB("{name}") AS "{name}"' if str(kind) == "GEOMETRY" else f'"{name}"'
                            for name, kind in zip(relation.columns, relation.types))
        return relation.project(columns).to_arrow_table()

    def substitute(self, binding: str, path: str):
        names = pq.read_schema(path).names
        columns = ", ".join("ST_GeomFromWKB(geom) AS geom" if name == "geom" else f'"{name}"' for name in names)
        self.con.sql(f"CREATE OR REPLACE TEMP TABLE {binding} AS SELECT {columns} FROM read_parquet('{path}')")

    def stage(self, query: str, binding: str | None, last: bool, keep: bool):
        if last:
            table = self._arrow(self.con.sql(query))
            return table.num_rows, table if keep else None
        self.con.sql(f"CREATE OR REPLACE TEMP TABLE {binding} AS {query}")
        rows = self.con.sql(f"SELECT count(*) FROM {binding}").fetchone()[0]
        return rows, self._arrow(self.con.sql(f"SELECT * FROM {binding}")) if keep else None

    def describe(self, exc) -> dict:
        duckdb = self.duckdb
        disposition = ("unsupported" if isinstance(exc, (duckdb.BinderException, duckdb.CatalogException,
                                                         duckdb.NotImplementedException))
                       else "resource-limit" if isinstance(exc, duckdb.OutOfMemoryException) else "error")
        return {"disposition": disposition, "message": f"{type(exc).__name__}: {exc}"}

    def identity(self) -> dict:
        spatial, threads, memory = self.con.sql(
            "SELECT (SELECT extension_version FROM duckdb_extensions() WHERE extension_name = 'spatial'), "
            "current_setting('threads'), current_setting('memory_limit')").fetchone()
        return {"duckdb": self.duckdb.__version__, "duckdb_spatial": spatial, "threads": threads,
                "memory_limit": memory, "python": sys.version.split()[0]}


class GeopandasEngine:
    """A step's query is the workflow name, run by `pilot_workflow_dataframes.GEOPANDAS`."""

    def __init__(self, tables: dict, spec: dict):
        import pilot_workflow_dataframes as frames
        self.functions, self.paths, self.case, self.error = frames.GEOPANDAS, tables, spec["case"], Exception

    def reset(self):
        pass

    def cannot(self, query: str) -> str | None:
        return None if query in self.functions else "no GeoPandas form"

    def stage(self, query: str, binding: str | None, last: bool, keep: bool):
        table = self.functions[query](self.paths, self.case)
        return table.num_rows, table if keep else None

    def describe(self, exc) -> dict:
        return {"disposition": "resource-limit" if isinstance(exc, MemoryError) else "error",
                "message": f"{type(exc).__name__}: {exc}"}

    def identity(self) -> dict:
        import importlib.metadata
        import shapely
        return {**{name: importlib.metadata.version(name) for name in ("geopandas", "pandas", "shapely")},
                "geos": shapely.geos_version_string, "python": sys.version.split()[0]}


ENGINE_CLASSES = {"cugeo": CugeoEngine, "sedona": SedonaEngine, "duckdb": DuckdbEngine, "geopandas": GeopandasEngine}


def child_main(engine_name: str) -> None:
    """Run one workflow's forms from the JSON spec on stdin, printing one JSON line per stage run,
    failure or skip, then the engine's identity; `unavailable` alone when the engine cannot be
    imported. A staged stage that fails or cannot run is replaced by its PostGIS answer in
    `answers` when there is one. With `capture`, each run's result is written after its time is
    taken, to `<capture>/<form>/<index>.parquet`, and its event names the file. An engine with a
    `profile` (cuGeo) adds each run's `residency_delta` over the step, profiled outside its time."""
    spec = json.load(sys.stdin)

    def emit(**event):
        print(json.dumps(event), flush=True)

    try:
        engine = ENGINE_CLASSES[engine_name](spec["tables"], spec)
    except ImportError as exc:  # fail-open-ok: every step of this engine records it as unavailable
        emit(unavailable=f"{type(exc).__name__}: {exc}")
        return
    capture = spec.get("capture")
    for form, queries in spec["forms"].items():
        failed, dropped = set(), set()
        for run in range(spec["repeat"] + 1):
            engine.reset()
            total = 0.0
            for index, (name, binding, query, cannot) in enumerate(queries):
                if index in dropped:
                    continue
                cannot = cannot or engine.cannot(query)
                missing = sorted(b for b in failed if re.search(rf"\b{b}\b", query or ""))
                if cannot is not None or missing:
                    outcome = ({"cannot run": cannot} if cannot is not None else
                               {"not run": f"reads {missing[0]}, which did not run"})
                else:
                    before = engine.profile() if hasattr(engine, "profile") else None
                    start = time.perf_counter()
                    try:
                        rows, table = engine.stage(query, binding, index == len(queries) - 1, capture is not None)
                        outcome = None
                    except engine.error as exc:
                        outcome = {"error": engine.describe(exc)}
                if outcome is not None:
                    dropped.add(index)
                    if form == "staged" and binding in spec["answers"]:
                        engine.substitute(binding, spec["answers"][binding])
                        outcome["substituted"] = binding
                    else:
                        failed.add(binding)
                    emit(form=form, index=index, step=name, **outcome)
                    continue
                seconds = time.perf_counter() - start
                total += seconds
                event = dict(form=form, run=run, index=index, step=name, rows=rows, seconds=seconds)
                if before is not None:
                    event["residency"] = residency_delta(before, engine.profile())
                if table is not None:
                    path = Path(capture) / form / f"{index}.parquet"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    pq.write_table(_plain(table), path)
                    event["captured"] = str(path)
                emit(**event)
            if run == 0 and total >= LONG_SECONDS:
                break
    emit(identity=engine.identity())


def _smi(*query) -> list[str]:
    done = subprocess.run(["nvidia-smi", *query, "--format=csv,noheader,nounits"],
                          capture_output=True, text=True, check=True)
    return [line.strip() for line in done.stdout.splitlines() if line.strip()]


def _foreign(own: set[int]) -> set[int]:
    return {int(line.split(",")[0]) for line in _smi("--query-compute-apps=pid")
            if line.split(",")[0].strip().isdigit()} - own


def run_child(command: list[str], spec: dict, timeout: float, quiet_wait: float = 0.0) -> tuple[list, dict]:
    """Run one timing child; return its events, with `{"failure": text, "kind": "timeout" | "exit"}`
    last when it was killed at `timeout` or exited nonzero, and the GPU sharing and host load seen
    around it. The child runs in a session of its own, and a timeout kills that whole process
    group, so an engine a `uv run` wrapper starts is killed with it."""
    deadline = time.monotonic() + quiet_wait
    while quiet_wait and _foreign({os.getpid()}) and time.monotonic() < deadline:
        time.sleep(5)
    before = sorted(_foreign({os.getpid()}))
    env = {key: value for key, value in os.environ.items() if key != "VIRTUAL_ENV"}
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                               cwd=ROOT, env=env, start_new_session=True)
    seen, done, events = set(before), threading.Event(), []

    def sample():
        while not done.wait(1.0):
            seen.update(_foreign({os.getpid(), process.pid}))

    def read():
        for line in process.stdout:
            events.append(json.loads(line))
    threads = [threading.Thread(target=sample), threading.Thread(target=read)]
    for thread in threads:
        thread.start()
    process.stdin.write(json.dumps(spec))
    process.stdin.close()
    try:
        process.wait(timeout)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        events.append({"failure": f"killed after {timeout:.0f} s", "kind": "timeout"})
    done.set()
    for thread in threads:
        thread.join()
    if process.returncode and not any("failure" in event for event in events):
        events.append({"failure": f"timing process exited {process.returncode}", "kind": "exit"})
    return events, {"gpu_shared": bool(seen), "foreign_gpu_pids": sorted(seen),
                    "foreign_at_start": before, "loadavg": os.getloadavg()}


def outcomes(forms: dict, events: list) -> dict:
    """Each step's outcome from a child's events: `{"runs": [{rows, seconds, captured, residency}]}`
    or one of `unavailable`, `error`, `cannot run`, `not run`, `timeout`. The complete form is one
    step whose run sums its queries' seconds and residency counts and takes its last query's rows
    and captured result."""
    failure = next((event for event in events if "failure" in event), None)
    unavailable = next((event["unavailable"] for event in events if "unavailable" in event), None)
    result = {}
    for form, queries in forms.items():
        steps = (["complete"] * len(queries)) if form == "complete" else [q[0] for q in queries]
        if unavailable is not None:
            result.update({(form, name): {"unavailable": unavailable} for name in steps})
            continue
        mine = [event for event in events if event.get("form") == form]
        for name in dict.fromkeys(steps):
            indexes = [i for i, step in enumerate(steps) if step == name]
            own = [event for event in mine if event["index"] in indexes]
            outcome = next(({key: event[key]} for event in own for key in ("error", "cannot run", "not run")
                            if key in event), None)
            if outcome is None:
                runs = {}
                for event in own:
                    if "run" in event:
                        runs.setdefault(event["run"], []).append(event)
                runs = [{"rows": parts[-1]["rows"], "seconds": sum(p["seconds"] for p in parts),
                         "captured": parts[-1].get("captured"),
                         "residency": None if any("residency" not in p for p in parts) else
                         {k: sum(p["residency"][k] for p in parts) for k in RESIDENCY}}
                        for run, parts in sorted(runs.items()) if len(parts) == len(indexes)]
                outcome = {"runs": runs}
                if not runs and failure is not None:
                    reached = max((e["index"] for e in mine), default=-1)
                    outcome = ({"timeout": failure["failure"]}
                               if min(indexes) == reached + 1 and failure["kind"] == "timeout"
                               else {"not run": failure["failure"]})
            result[(form, name)] = outcome
    return result


def fed_inputs(staged: list, events: list) -> dict:
    """Each staged binding's set of PostGIS answers the engine read in its place, directly or
    through earlier stages: a substituted stage maps to itself."""
    substituted = {event["substituted"] for event in events if "substituted" in event}
    fed = {}
    for _, binding, query in staged:
        fed[binding] = ({binding} if binding in substituted else set().union(
            *(fed[b] for b in list(fed) if re.search(rf"\b{b}\b", query))))
    return fed


def references(plan: dict, stored: Path | None) -> dict:
    """The stored PostGIS answer each `(form, step)` is compared with: a stage's answer, the
    complete form's answer or, without one, the staged answer of the stage the Session tests
    compare the complete form with."""
    if stored is None:
        return {}
    paths = {("staged", name): stored / "answers" / f"{binding}.parquet" for name, binding, _ in plan["staged"]}
    paths["complete", "complete"] = stored / "complete.parquet"
    if not paths["complete", "complete"].exists() and ("staged", plan["complete"][-1][0]) in paths:
        paths["complete", "complete"] = paths["staged", plan["complete"][-1][0]]
    return {key: path for key, path in paths.items() if path.exists()}


def _plain(table: pa.Table) -> pa.Table:
    """`table` with `geom` named `geometry`, extension, large and view types as their plain
    storage types, and no metadata. A binary or string column whose values exceed the plain
    type's 32-bit offsets keeps its large type."""
    fields, columns = [], []
    for field, column in zip(table.schema, table.columns):
        if isinstance(column.type, pa.ExtensionType):
            column = column.combine_chunks().storage
        kind = column.type
        plain, large = kind, kind
        if pa.types.is_large_binary(kind) or pa.types.is_binary_view(kind):
            plain, large = pa.binary(), pa.large_binary()
        elif pa.types.is_large_string(kind) or pa.types.is_string_view(kind):
            plain, large = pa.string(), pa.large_string()
        try:
            column = column.cast(plain)
        except pa.ArrowInvalid:
            column, plain = column.cast(large), large
        fields.append(pa.field("geometry" if field.name == "geom" else field.name, plain))
        columns.append(column)
    return pa.Table.from_arrays(columns, schema=pa.schema(fields))


def _width_free(kind: pa.DataType) -> pa.DataType:
    """`kind` with `large_binary` as `binary` and `large_string` as `string`: offset width is storage,
    not a type difference."""
    if pa.types.is_large_binary(kind):
        return pa.binary()
    return pa.string() if pa.types.is_large_string(kind) else kind


def _match(job) -> str | None:
    """`_pilot_match_rows` with `close` on one partition: None, or its first difference."""
    import unittest
    from tests import test_cugeo as pilot
    workflow, case, stage, actual, expected = job
    try:
        pilot._pilot_match_rows(unittest.TestCase(), actual, expected, pilot._pilot_owners()[workflow],
                                case, stage, close=True)
    except AssertionError as error:
        return str(error).splitlines()[0]
    return None


def compare(workflow: str, case: dict, stage: str, actual: pa.Table, expected: pa.Table,
            parts: int | None = None) -> str | None:
    """None when `actual` holds the PostGIS answer `expected` of `stage` by the pilot comparator's
    value rules for a run that computes every stage itself (`_pilot_match_rows` with `close`):
    the same column names (`geom` as `geometry`) and types, and a full-row bag with integers, text
    and copied geometry exact, floats and computed geometry within `PILOT_CLOSE`. Else the first
    difference found, in partition order. The rows are split into `parts` partitions (default one
    per 10,000 rows, at most one per CPU) by a hash of their non-geometry, non-float columns,
    which the comparator matches exactly, so each of its row groups lies in one partition; the
    partitions are compared in parallel processes."""
    actual, expected = _plain(actual), _plain(expected)
    if actual.column_names != expected.column_names:
        return f"columns {actual.column_names} differ from PostGIS {expected.column_names}"
    if [_width_free(t) for t in actual.schema.types] != [_width_free(t) for t in expected.schema.types]:
        return f"types {actual.schema.types} differ from PostGIS {expected.schema.types}"
    if actual.num_rows != expected.num_rows:
        return f"row count {actual.num_rows} differs from PostGIS {expected.num_rows}"
    keys = [f.name for f in expected.schema if f.name != "geometry" and not pa.types.is_floating(f.type)]
    parts = parts or (min(os.cpu_count(), expected.num_rows // 10_000) if keys else 1)
    if parts <= 1:
        return _match((workflow, case, stage, actual, expected))

    def split(table):
        # take() concatenates a column's chunks: plain binary's 32-bit offsets overflow past 2 GiB.
        table = table.cast(pa.schema([pa.field(f.name, pa.large_binary() if f.type == pa.binary() else f.type)
                                      for f in table.schema]))
        bucket = [hash(row) % parts for row in zip(*(table[k].to_pylist() for k in keys))]
        index = [[] for _ in range(parts)]
        for row, part in enumerate(bucket):
            index[part].append(row)
        return [table.take(pa.array(rows, pa.int64())) for rows in index]
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(workflow, case, stage, a, e) for a, e in zip(split(actual), split(expected))]
    with ProcessPoolExecutor(parts, mp_context=multiprocessing.get_context("fork")) as pool:
        return next(filter(None, pool.map(_match, jobs)), None)


def forms_of(engine: str) -> tuple[str, ...]:
    return ("complete", "staged") if engine in SQL_ENGINES else ("complete",)


def corpus_plan(workflow: str) -> dict:
    """One workflow's timed case, the corpus's first case not declared empty, with its complete
    and staged queries, without the staged `wrong_` negative controls."""
    from tests import test_cugeo as pilot
    owner = pilot._pilot_owners()[workflow]
    case = next(c for c in owner.check_assets()["cases"] if not c.get("declared_empty"))
    return {"case": case["name"], "declaration": case,
            "complete": pilot._pilot_queries(workflow, case, "complete"),
            "staged": [query for query in pilot._pilot_queries(workflow, case, "staged")
                       if not query[0].startswith("wrong_")]}


def corpus_cells(workflows) -> dict:
    """`{workflow: (case, {form: [step, ...]})}` the corpus requires of every engine's record."""
    plans = {workflow: corpus_plan(workflow) for workflow in workflows}
    return {workflow: (plan["case"], {"complete": ["complete"], "staged": [q[0] for q in plan["staged"]]})
            for workflow, plan in plans.items()}


def coverage(records: list, scales, cells: dict, engines) -> list[str]:
    """The problems of `records` against the planned matrix: each (workflow, scale, form, engine)
    cell of `cells` (`corpus_cells`), `scales` and `engines` with no record or more than one; each
    record of a selected scale and engine naming a workflow `cells` lacks, another case, or other
    steps than the corpus's, in its order; and each step without a status of `STATUSES`."""
    planned = {(w, s, f, e) for w in cells for s in scales for e in engines for f in forms_of(e)}
    selected = [r for r in records if r["engine"] != "postgis" and r["scale"] in scales and r["engine"] in engines]
    seen = Counter((r["workflow"], r["scale"], r["form"], r["engine"]) for r in selected)
    problems = [f"no record of {w} at {s}, {f} form, {e}" for w, s, f, e in sorted(planned - set(seen))]
    problems += [f"{n} records of {w} at {s}, {f} form, {e}" for (w, s, f, e), n in sorted(seen.items()) if n > 1]
    for r in selected:
        cell = f"{r['workflow']} at {r['scale']}, {r['form']} form, {r['engine']}"
        if r["workflow"] not in cells:
            problems.append(f"{cell}: workflow not in the corpus")
            continue
        case, steps = cells[r["workflow"]]
        if r.get("case") != case:
            problems.append(f"{cell}: case {r.get('case')!r}, corpus case {case!r}")
        names = [st.get("step") for st in r["stages"]]
        if names != steps.get(r["form"]):
            problems.append(f"{cell}: steps {names}, corpus steps {steps.get(r['form'])}")
        problems += [f"{cell}: step {st.get('step')} has status {st.get('status')!r}"
                     for st in r["stages"] if st.get("status") not in STATUSES]
    return problems


def _stored(path: Path) -> dict:
    """The PostGIS records of this tool's earlier output, by (scale, workflow) and form."""
    stored = {}
    for line in path.read_text().splitlines():
        record = json.loads(line)
        if record["engine"] == "postgis":
            stored.setdefault((record["scale"], record["workflow"]), {})[record["form"]] = record
    return stored


def check_inputs(root: Path, scale: int) -> None:
    """ValueError unless `root` holds each seeded layer at `scale` with its row count."""
    import pilot_workflow_input_scale as seeded
    for name, count in seeded.counts(scale).items():
        path = root / f"{name}.parquet"
        if not path.is_file() or pq.ParquetFile(path).metadata.num_rows != count:
            raise ValueError(f"{path}: not the seeded {name} layer of {count} rows at scale {scale}")


def plans_for(scale: int, inputs: Path, work: Path, workflows) -> dict:
    """Each workflow's case, input files and complete and staged queries at one scale. A workflow
    with a table no seeded layer supplies has, instead of its input files, `unavailable`: why."""
    from tests import test_cugeo as pilot
    import pilot_workflow_input_scale as seeded_layers

    check_inputs(inputs / str(scale), scale)
    seeded = {}
    plans = {}
    for workflow in workflows:
        plan = plans[workflow] = corpus_plan(workflow)
        sources = pilot._pilot_sources(workflow, plan["declaration"])
        missing = sorted(t for t in sources if LAYERS.get(t, t) not in seeded_layers.counts(scale))
        if missing:
            plan["unavailable"] = f"no seeded layer supplies table {missing[0]}"
            continue
        plan["tables"] = {}
        for table, source in sources.items():
            layer_name = LAYERS.get(table, table)
            path = inputs / str(scale) / f"{layer_name}.parquet"
            if layer_name not in seeded:
                seeded[layer_name] = pq.read_table(path)
            layer = seeded[layer_name]
            derived = derive(layer, pq.read_schema(source.path), plan["declaration"])
            if not derived.equals(layer, check_metadata=True):
                path = work / str(scale) / workflow / f"{table}.parquet"
                path.parent.mkdir(parents=True, exist_ok=True)
                pq.write_table(derived, path, row_group_size=8192)
            plan["tables"][table] = str(path)
    return plans


def _coverage_main(argv) -> int:
    from tests import test_cugeo as pilot
    parser = argparse.ArgumentParser(prog="pilot_workflow_timing.py coverage")
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--scale", type=int, action="append")
    parser.add_argument("--workflow", action="append")
    parser.add_argument("--engine", action="append", choices=ENGINES)
    args = parser.parse_args(argv)
    records = [json.loads(line) for path in args.files for line in path.read_text().splitlines()]
    problems = coverage(records, args.scale or [10_000, 100_000, 1_000_000],
                        corpus_cells(args.workflow or list(pilot._pilot_owners())), args.engine or ENGINES)
    for problem in problems:
        print(problem)
    print(f"{len(records)} records, {len(problems)} problems")
    return 1 if problems else 0


def main() -> int:
    if sys.argv[1:2] == ["child"]:
        child_main(sys.argv[2])
        return 0
    if sys.argv[1:2] == ["coverage"]:
        return _coverage_main(sys.argv[2:])
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scale", type=int, action="append")
    parser.add_argument("--workflow", action="append")
    parser.add_argument("--engine", action="append", choices=ENGINES)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--postgis-rows", type=Path, action="append", default=[])
    parser.add_argument("--postgis-answers", type=Path)
    parser.add_argument("--engine-timeout", type=float, default=3600.0)
    parser.add_argument("--sedona-project", type=Path, default=ROOT / "tools/spatialbench_generalization/sedona-env")
    parser.add_argument("--quiet-wait", type=float, default=600.0)
    parser.add_argument("--cugeo-memory-limit", type=int)
    args = parser.parse_args()
    if args.out.exists() or args.repeat < 1:
        parser.error("--out exists or --repeat is below 1")
    args.engine = [e for e in ENGINES if not args.engine or e in args.engine]
    stored = {}
    for path in args.postgis_rows:
        stored.update(_stored(path))
    from tests import test_cugeo as pilot
    known = list(pilot._pilot_owners())
    unknown = sorted(set(args.workflow or ()) - set(known))
    if unknown:
        parser.error(f"unknown --workflow {', '.join(unknown)}; known: {', '.join(known)}")
    workflows = [w for w in known if not args.workflow or w in args.workflow]
    scales = args.scale or [10_000, 100_000, 1_000_000]
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                            cwd=ROOT, check=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True,
                                cwd=ROOT, check=True).stdout.strip())
    gpu = _smi("--query-gpu=name,driver_version")[0]
    failed, written = False, []
    with args.out.open("x") as out:
        for scale in scales:
            plans = plans_for(scale, args.inputs, args.work, workflows)
            for workflow, plan in plans.items():
                postgis = stored.get((scale, workflow), {})
                records = [dict(record) for record in postgis.values()]
                records += time_workflow(scale, workflow, plan, args)
                for record in records:
                    record.update(scale=scale, gpu=gpu, commit=commit, dirty=dirty,
                                  postgis_source="stored" if postgis else "none")
                    failed |= "failure" in record or (record["engine"] == "cugeo" and any(
                        stage["status"] in ("incorrect", "unverified") for stage in record["stages"]))
                    out.write(json.dumps(record) + "\n")
                    out.flush()
                    written.append(record)
                    print(json.dumps({key: record[key] for key in ("workflow", "scale", "form", "engine")}
                                     | {"stages": [(st["step"], st["status"], st.get("rows"),
                                                    st.get("warm_median_s", st.get("seconds")))
                                                   for st in record["stages"]]}), flush=True)
    if not written:
        print("no record written", file=sys.stderr)
        return 1
    problems = coverage(written, scales, corpus_cells(workflows), args.engine)
    for problem in problems:
        print(f"coverage: {problem}", file=sys.stderr)
    return 1 if failed or problems else 0


def engine_command(engine: str, args) -> list[str]:
    if engine == "cugeo":
        return [sys.executable, __file__, "child", "cugeo"]
    if engine == "sedona":
        return ["uv", "run", "--project", str(args.sedona_project), "--no-sync", "python", __file__, "child", "sedona"]
    return ["uv", "run", "--project", str(ROOT), "--locked", "--isolated", "--only-group", "pilot-engines",
            "python", __file__, "child", engine]


def time_workflow(scale: int, workflow: str, plan: dict, args) -> list[dict]:
    """Each selected engine's records of each of its forms of one workflow at one scale
    (`engine_records`), or, for an `unavailable` plan, every step `unavailable`."""
    steps = {"complete": [("complete", None)], "staged": [(n, b) for n, b, _ in plan["staged"]]}
    if "unavailable" in plan:
        return [{"workflow": workflow, "case": plan["case"], "form": form, "engine": engine,
                 "stages": [{"step": name, "status": "unavailable", "reason": plan["unavailable"]}
                            for name, _ in steps[form]]}
                for engine in args.engine for form in forms_of(engine)]
    stored = args.postgis_answers and args.postgis_answers / str(scale) / workflow
    answers = {binding: str(stored / "answers" / f"{binding}.parquet") for _, binding, _ in plan["staged"]
               if stored and (stored / "answers" / f"{binding}.parquet").exists()}
    refs = references(plan, stored)
    expected = {key: pq.read_metadata(path).num_rows for key, path in refs.items()}
    return [record for engine in args.engine
            for record in engine_records(engine, workflow, plan, steps, expected, refs, answers, args)]


def engine_records(engine, workflow, plan, steps, expected, refs, answers, args) -> list[dict]:
    """One engine's records of its forms. An untimed fresh process runs each form once and keeps
    each step's result, gated on its stored PostGIS answer (`compare`, `step_row`); a step without
    one is `unverified`. Only a step that ran and matched PostGIS is timed. Any other step keeps its check
    status and reason with no time, as does a stage reading a held-back stage that has no PostGIS
    answer (`not run`). The timed process, a second fresh one, does not run a held-back step; a
    staged one is replaced by its PostGIS answer as a failed stage is. It starts only when a step
    passes the check, and its counts are gated on the checked counts."""
    forms, rules = {}, {}
    for form in forms_of(engine):
        if engine not in SQL_ENGINES:
            forms[form] = [("complete", None, workflow, None)]
            continue
        forms[form] = []
        for name, binding, sql in plan[form]:
            step = name if form == "staged" else "complete"
            translated = engine_sql(engine, workflow, step, sql)
            forms[form].append((name, binding, translated.get("sql"), translated.get("cannot")))
            rules[form, step] = sorted(set(rules.get((form, step), [])) | set(translated.get("rules", [])))
    command = engine_command(engine, args)
    quiet = args.quiet_wait if engine == "cugeo" else 0.0
    spec = {"tables": plan["tables"], "answers": answers, "case": plan["declaration"],
            "cugeo_memory_limit": args.cugeo_memory_limit}
    args.work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.work) as capture:
        check_events, sharing = run_child(command, dict(spec, repeat=0, capture=capture, forms=forms),
                                          args.engine_timeout, quiet)
        gated = {}
        for key, outcome in outcomes(forms, check_events).items():
            difference = None
            if key in refs and outcome.get("runs"):
                stage = plan["complete"][-1][0] if key[0] == "complete" else key[1]
                difference = compare(workflow, plan["declaration"], stage,
                                     pq.read_table(outcome["runs"][0]["captured"]), pq.read_table(refs[key]))
            row = step_row(expected.get(key), outcome, difference)
            if row["status"] != "timed":
                gated[key] = row
    held = set()
    for name, binding, query in plan["staged"] if "staged" in forms else ():
        reads = sorted(b for b in held if re.search(rf"\b{b}\b", query))
        if reads and ("staged", name) not in gated:
            gated["staged", name] = {"status": "not run", "reason": f"reads {reads[0]}, which is held back"}
        if ("staged", name) in gated and binding not in answers:
            held.add(binding)
    timed_forms = {form: [(n, b, q, c if (form, "complete" if form == "complete" else n) not in gated
                           else "gated before timing") for n, b, q, c in queries]
                   for form, queries in forms.items()}
    events = []
    if any(cannot is None for queries in timed_forms.values() for *_, cannot in queries):
        events, sharing = run_child(command, dict(spec, repeat=args.repeat, forms=timed_forms),
                                    args.engine_timeout, quiet)
    outcome, fed = outcomes(forms, events), fed_inputs(plan["staged"], events)
    ran = check_events + events
    identity = {key: value for event in ran for key, value in event.get("identity", {}).items()}
    failure = next((event["failure"] for event in ran if "failure" in event), None)
    host = sharing if engine == "cugeo" else {"loadavg": sharing["loadavg"]}
    records = []
    for form in forms:
        stages = []
        for name, binding in steps[form]:
            stage = gated.get((form, name)) or step_row(expected.get((form, name)), outcome[form, name])
            stage = {"step": name, "postgis_rows": expected.get((form, name)), **stage,
                     "reads_postgis": sorted(fed.get(binding, set()) - {binding})}
            if engine in DIALECTS:
                stage["rules"] = rules[form, name]
            stages.append(stage)
        record = {"workflow": workflow, "case": plan["case"], "form": form, "engine": engine,
                  **identity, **host, "cpus": len(os.sched_getaffinity(0)), "stages": stages}
        if failure is not None:
            record["failure"] = failure
        records.append(record)
    return records


if __name__ == "__main__":
    raise SystemExit(main())
