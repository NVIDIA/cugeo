#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inputs and independent model of the LATERAL nearest-neighbor fixture.

crates/execution/tests/fixtures/lateral-knn retains pinned SQL
answers checked against planar-distance/scalar models. Distances >= FLT_MAX
are NULL and rank last; queries project only tie-independent values. The
manifest records distance columns and the S used in comparison bands.
ST_KNN is rendered as st_knn_lateral for independent SQL capture.
"""

from __future__ import annotations

import math
import struct
from pathlib import Path

import pyarrow as pa

ROOT = Path(__file__).resolve().parents[1]


FIXTURE = ROOT / "crates/execution/tests/fixtures/lateral-knn"
SCHEMA = "lateral_knn_fixture"
FLT_MAX = 3.4028234663852886e38

# Geometries: None (SQL NULL), "EMPTY_POINT", "EMPTY_POLYGON", ("point", x, y)
# or ("square", x, y) for the unit square [x, x + 1] x [y, y + 1].
QUERIES = [
    (1, ("point", 0.0, 0.0)),
    (2, None),
    (3, "EMPTY_POINT"),
    (4, ("point", 5.0, 5.0)),
    (5, ("point", 1e39, 1e39)),
    (6, ("point", -10.0, 0.0)),
]
TARGETS = [
    (10, ("square", 1.0, 1.0)),
    (11, None),
    (12, "EMPTY_POLYGON"),
    (13, ("square", 1e39, 0.0)),
    (14, ("square", 1.0, 1.0)),
    (15, ("square", 1e200, 0.0)),
    (16, ("square", -3.0, -3.0)),
    (17, ("point", 1.0, 0.0)),
    (18, ("point", 3.5e38, 0.0)),
]
REGIONS = [
    (20, ("square", 1.0, 1.0)),
    (21, None),
    (22, "EMPTY_POLYGON"),
    (23, ("square", 1e39, 0.0)),
    (24, ("square", 3.5e38, 0.0)),
    (25, ("square", -3.0, -3.0)),
    (26, ("square", 4.0, 4.0)),
    (27, ("square", 1.0, 1.0)),
]
# The target rows of the filtered ST_KNN case: one with a present distance to
# every ordinary query, the rest at a NULL distance to every query.
NEAR_AND_NULL = (13, 15, 17, 18)
# Longitude/latitude Points (decoded with SRID 4326), far enough apart that
# the nearest ranking in UTM zone 18N metres is the great-circle ranking.
PLACES = [
    (30, (-74.00, 40.70)),
    (31, (-73.95, 40.76)),
    (32, (-73.80, 40.70)),
    (33, (-74.20, 40.90)),
    (34, (-73.98, 40.71)),
]
# (o_id, q_id): 2 and 4 match no query, so a LEFT JOIN NULL-extends them.
OUTER_ROWS = [(1, 1), (2, 99), (3, 4), (4, None), (5, 6)]
SCALAR_ROWS = [(1, 1), (1, 1), (2, None), (2, None), (3, 4), (4, None)]

Q = "ST_GeomFromWKB(q.q_geom)"
T = "ST_GeomFromWKB(t.t_geom)"
R = "ST_GeomFromWKB(r.r_geom)"
# Computed per-row operands: a target's centroid, a query Point with its axes
# swapped, and a place projected to UTM zone 18N.
C = f"ST_Centroid({T})"
P = f"ST_Point(ST_Y({Q}), ST_X({Q}))"


def _utm(alias: str) -> str:
    return f"ST_Transform(ST_GeomFromWKB({alias}.p_geom, 4326), 32618)"



def st_knn_lateral(query: str, target: str, k: int, select: str, source: str, alias: str = "n") -> str:
    """The PostgreSQL FROM item whose rows a `JOIN source ON ST_KNN(query,
    target, k, FALSE)` forms for each outer row (docs/site/guide/reference/
    spatial-sql-and-query-shape-support.md): the k targets of `source` nearest
    by `<->`, among those whose ST_Distance to the query is not NULL, so a NULL
    or EMPTY operand or a distance not below the binary32 maximum forms no pair."""
    return (
        f"CROSS JOIN LATERAL (SELECT {select} FROM {source}"
        f" WHERE ST_Distance({query}, {target}) IS NOT NULL"
        f" ORDER BY {query} <-> {target} LIMIT {k}) {alias}"
    )


def _lateral(k: int, where: str = "") -> str:
    return (
        f"CROSS JOIN LATERAL (\n  SELECT {T} AS g FROM targets t{where}\n"
        f"  ORDER BY {Q} <-> {T}\n  LIMIT {k}\n) n\n"
    )


KEPT = f"(SELECT t_id, t_geom FROM targets WHERE t_id IN {NEAR_AND_NULL}) t"

# name -> (cuGeo SQL, oracle SQL or None for the same, column types, ordered)
DIVISION = "1.0::double precision / (o.o_id::double precision - 2.0::double precision)"

SQL = {
    "scalar-chained": (
        "SELECT o.o_id, o.q_id, y.v FROM outer_rows o\n"
        "CROSS JOIN LATERAL (SELECT o.q_id AS v) x\n"
        "CROSS JOIN LATERAL (SELECT COALESCE(x.v, o.o_id) AS v) y\n"
        "ORDER BY o.o_id\n", None, "iii", True,
    ),
    "scalar-qualified-star": (
        "SELECT x.* FROM outer_rows o CROSS JOIN LATERAL (SELECT o.*) x ORDER BY x.o_id\n",
        None, "ii", True,
    ),
    "scalar-subquery": (
        "SELECT o.o_id, x.v FROM outer_rows o CROSS JOIN LATERAL "
        "(SELECT (SELECT max(b.o_id) FROM outer_rows b) AS v) x ORDER BY o.o_id\n",
        None, "ii", True,
    ),
    "scalar-unread": (
        f"SELECT o.o_id FROM outer_rows o CROSS JOIN LATERAL (SELECT {DIVISION} AS w) x "
        "ORDER BY o.o_id\n", None, "i", True,
    ),
    "scalar-case": (
        "SELECT o.o_id, CASE WHEN o.o_id <> 2 THEN x.w ELSE NULL END AS v "
        f"FROM outer_rows o CROSS JOIN LATERAL (SELECT {DIVISION} AS w) x "
        "ORDER BY o.o_id\n", None, "if", True,
    ),
    "scalar-case-chained": (
        "SELECT o.o_id, y.v FROM outer_rows o "
        f"CROSS JOIN LATERAL (SELECT {DIVISION} AS w) x "
        "CROSS JOIN LATERAL (SELECT CASE WHEN o.o_id <> 2 THEN x.w ELSE NULL END AS v) y "
        "ORDER BY o.o_id\n", None, "if", True,
    ),
    "scalar-on-outer": (
        f"SELECT o.o_id, x.w FROM outer_rows o INNER JOIN LATERAL (SELECT {DIVISION} AS w) x "
        "ON o.o_id <> 2 ORDER BY o.o_id\n", None, "if", True,
    ),
    "scalar-on-computed": (
        f"SELECT o.o_id, x.w FROM outer_rows o INNER JOIN LATERAL (SELECT {DIVISION} AS w) x "
        "ON x.w > 0 AND o.o_id <> 2 ORDER BY o.o_id\n", None, "if", True,
    ),
    "scalar-where": (
        f"SELECT o.o_id, x.w FROM outer_rows o CROSS JOIN LATERAL (SELECT {DIVISION} AS w) x "
        "WHERE o.o_id <> 2 AND o.o_id <= 3 ORDER BY o.o_id\n", None, "if", True,
    ),
    "scalar-duplicates": (
        "SELECT o.o_id, o.q_id, y.v FROM scalar_rows o\n"
        "CROSS JOIN LATERAL (SELECT o.q_id AS v) x\n"
        "CROSS JOIN LATERAL (SELECT COALESCE(x.v, o.o_id) AS v) y\n"
        "ORDER BY o.o_id, o.q_id\n",
        None, "iii", True,
    ),
    "counts-k5": (
        f"SELECT q.q_id, COUNT(*) AS n, COUNT(ST_Distance({Q}, n.g)) AS present\n"
        f"FROM queries q\n{_lateral(5)}GROUP BY q.q_id\nORDER BY q.q_id\n",
        None, "iii", True,
    ),
    "distances-k3": (
        f"SELECT q.q_id, ST_Distance({Q}, n.g) AS d\nFROM queries q\n{_lateral(3)}",
        None, "if", False,
    ),
    "distances-k20": (
        f"SELECT q.q_id, ST_Distance({Q}, n.g) AS d\nFROM queries q,\n"
        f"LATERAL (\n  SELECT {T} AS g FROM targets t\n  ORDER BY {Q} <-> {T}\n  LIMIT 20\n) n\n",
        None, "if", False,
    ),
    "null-distance-targets-k2": (
        f"SELECT q.q_id, ST_Distance({Q}, n.g) AS d\nFROM queries q\n"
        f"{_lateral(2, ' WHERE t.t_id IN (11, 12, 13, 15, 18)')}",
        None, "if", False,
    ),
    "left-join-k2": (
        f"SELECT o.o_id, ST_Distance({Q}, n.g) AS d\n"
        f"FROM outer_rows o LEFT JOIN queries q ON q.q_id = o.q_id\n{_lateral(2)}",
        None, "if", False,
    ),
    "raising-target-k1": (
        f"SELECT q.q_id, n.v\nFROM queries q\nCROSS JOIN LATERAL (\n"
        f"  SELECT ST_Distance({T}, ST_GeomFromText('POINT(0 0)')) / (t.t_id - 16)::float8 AS v\n"
        f"  FROM targets t\n  ORDER BY {Q} <-> {T}\n  LIMIT 1\n) n\nWHERE q.q_id = 1\n",
        None, "if", False,
    ),
    "st-knn-distances-k20": (
        f"SELECT q.q_id, ST_Distance({Q}, {T}) AS d\n"
        f"FROM queries q JOIN targets t ON ST_KNN({Q}, {T}, 20, FALSE)\n",
        f"SELECT q.q_id, n.d FROM queries q"
        f" {st_knn_lateral(Q, T, 20, f'ST_Distance({Q}, {T}) AS d', 'targets t')}\n",
        "if", False,
    ),
    "st-knn-filtered-k2": (
        f"SELECT q.q_id, ST_Distance({Q}, {T}) AS d\n"
        f"FROM queries q JOIN {KEPT}\n  ON ST_KNN({Q}, {T}, 2, FALSE)\n",
        f"SELECT q.q_id, n.d FROM queries q"
        f" {st_knn_lateral(Q, T, 2, f'ST_Distance({Q}, {T}) AS d', KEPT)}\n",
        "if", False,
    ),
    "st-knn-average-top": (
        f"SELECT q.q_id, AVG(ST_Distance({Q}, {R})) AS a\n"
        f"FROM queries q JOIN regions r ON ST_KNN({Q}, {R}, 3, FALSE)\n"
        "GROUP BY q.q_id\nORDER BY a DESC, q.q_id\nLIMIT 2\n",
        f"SELECT q.q_id, AVG(n.d) AS a FROM queries q"
        f" {st_knn_lateral(Q, R, 3, f'ST_Distance({Q}, {R}) AS d', 'regions r')}"
        " GROUP BY q.q_id ORDER BY a DESC, q.q_id LIMIT 2\n",
        "if", True,
    ),
    "centroid-target-k2": (
        f"SELECT q.q_id, ST_Distance({Q}, n.g) AS d\nFROM queries q\n"
        f"CROSS JOIN LATERAL (\n  SELECT {C} AS g FROM targets t\n"
        f"  ORDER BY {Q} <-> {C}\n  LIMIT 2\n) n\n",
        None, "if", False,
    ),
    "centroid-target-k6": (
        f"SELECT q.q_id, ST_Distance({Q}, n.g) AS d\nFROM queries q\n"
        f"CROSS JOIN LATERAL (\n  SELECT {C} AS g FROM targets t\n"
        f"  ORDER BY {Q} <-> {C}\n  LIMIT 6\n) n\n",
        None, "if", False,
    ),
    "point-query-k2": (
        f"SELECT q.q_id, ST_Distance({P}, n.g) AS d\nFROM queries q\n"
        f"CROSS JOIN LATERAL (\n  SELECT {T} AS g FROM targets t\n"
        f"  ORDER BY {P} <-> {T}\n  LIMIT 2\n) n\n",
        None, "if", False,
    ),
    "st-knn-computed-k3": (
        f"SELECT q.q_id, ST_Distance({P}, {C}) AS d\n"
        f"FROM queries q JOIN targets t ON ST_KNN({P}, {C}, 3, FALSE)\n",
        f"SELECT q.q_id, n.d FROM queries q"
        f" {st_knn_lateral(P, C, 3, f'ST_Distance({P}, {C}) AS d', 'targets t')}\n",
        "if", False,
    ),
    "transform-lateral-k2": (
        "SELECT a.p_id, n.p_id AS near\nFROM places a\nCROSS JOIN LATERAL (\n"
        f"  SELECT b.p_id FROM places b\n  ORDER BY {_utm('a')} <-> {_utm('b')}\n"
        "  LIMIT 2\n) n\n",
        None, "ii", False,
    ),
    "transform-st-knn-k2": (
        "SELECT a.p_id, b.p_id AS near\n"
        f"FROM places a JOIN places b ON ST_KNN({_utm('a')}, {_utm('b')}, 2, FALSE)\n",
        f"SELECT a.p_id, n.near FROM places a"
        f" {st_knn_lateral(_utm('a'), _utm('b'), 2, 'b.p_id AS near', 'places b')}\n",
        "ii", False,
    ),
}

# The cases that need a build with a coordinate transformation executor; on
# a build without one the live test expects their refusal.
TRANSFORM = ("transform-lateral-k2", "transform-st-knn-k2")

# The columns of each case that hold a distance or a value derived from
# distances (an AVG of them, or one divided by an integer), which the live
# test compares within the distance band of
# backends/cuda/contracts/distance-pairs.md; AVERAGES are the AVGs
# among them, whose fold also rounds. Every other column is exact.
DISTANCES = {name: [1] for name in (
    "distances-k3", "distances-k20", "null-distance-targets-k2", "left-join-k2",
    "raising-target-k1", "st-knn-distances-k20", "st-knn-filtered-k2", "st-knn-average-top",
    "centroid-target-k2", "centroid-target-k6", "point-query-k2", "st-knn-computed-k3",
)}
AVERAGES = {"st-knn-average-top": [1]}


# --- independent model: planar distance in binary64 ------------------------


def _distance(a, b):
    """ST_Distance: NULL for a NULL or EMPTY operand, or from FLT_MAX up."""
    if not isinstance(a, tuple) or not isinstance(b, tuple):
        return None
    if a[0] == "square":
        a, b = b, a
    if b[0] == "point":
        value = math.hypot(a[1] - b[1], a[2] - b[2])
    else:
        dx = max(b[1] - a[1], 0.0, a[1] - (b[1] + 1.0))
        dy = max(b[2] - a[2], 0.0, a[2] - (b[2] + 1.0))
        value = math.hypot(dx, dy)
    return value if value < FLT_MAX else None


def _centroid(geometry):
    """ST_Centroid of a fixture geometry: a square's center, a Point itself,
    POINT EMPTY for EMPTY and NULL for NULL."""
    if not isinstance(geometry, tuple):
        return geometry if geometry is None else "EMPTY_POINT"
    kind, x, y = geometry
    return geometry if kind == "point" else ("point", x + 0.5, y + 0.5)


def _swapped(geometry):
    """ST_Point(ST_Y(g), ST_X(g)) of a query Point: NULL for NULL or EMPTY."""
    return ("point", geometry[2], geometry[1]) if isinstance(geometry, tuple) else None


def _great_circle(a, b) -> float:
    """The haversine angle between two longitude/latitude Points."""
    (lon1, lat1), (lon2, lat2) = (map(math.radians, a), map(math.radians, b))
    h = (math.sin((lat2 - lat1) / 2) ** 2
         + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2)
    return 2 * math.asin(math.sqrt(h))


def _coordinates(geometry) -> list[float]:
    if not isinstance(geometry, tuple):
        return []
    kind, x, y = geometry
    return [x, y] if kind == "point" else [x, y, x + 1.0, y + 1.0]


def distance_scale() -> float:
    """S of the distance band for every case: the largest coordinate magnitude
    of a query Point, swapped or not (or raising-target-k1's POINT(0 0)), and a
    target, its centroid or a region whose distance is present. A NULL distance
    compares exactly."""
    queries = [query for _, query in QUERIES] + [("point", 0.0, 0.0)]
    queries += [_swapped(query) for _, query in QUERIES]
    targets = [target for _, target in TARGETS + REGIONS]
    targets += [_centroid(target) for _, target in TARGETS]
    return max(max(abs(c) for c in _coordinates(query) + _coordinates(target))
               for query in queries for target in targets
               if _distance(query, target) is not None)


def _ranked(query, targets, k: int):
    """The distances of `ORDER BY query <-> target LIMIT k`: present ones
    ascending, then NULLs up to min(k, |targets|) rows."""
    present = sorted(d for d in (_distance(query, t) for t in targets) if d is not None)
    rows = min(k, len(targets))
    return (present + [None] * rows)[:rows]


def _nearest(query, targets, k: int):
    """The distances of the ST_KNN join: the k smallest present ones, ascending."""
    return sorted(d for d in (_distance(query, t) for t in targets) if d is not None)[:k]


def _model(name: str):
    if name == "scalar-duplicates":
        return [(o, q, q if q is not None else o) for o, q in SCALAR_ROWS]
    if name == "scalar-chained":
        return [(o, q, q if q is not None else o) for o, q in OUTER_ROWS]
    if name == "scalar-qualified-star":
        return OUTER_ROWS
    if name == "scalar-subquery":
        return [(o, max(key for key, _ in OUTER_ROWS)) for o, _ in OUTER_ROWS]
    if name == "scalar-unread":
        return [(o,) for o, _ in OUTER_ROWS]
    if name in ("scalar-case", "scalar-case-chained"):
        return [(o, 1.0 / (o - 2) if o != 2 else None) for o, _ in OUTER_ROWS]
    if name in ("scalar-on-outer", "scalar-on-computed", "scalar-where"):
        rows = [(o, 1.0 / (o - 2)) for o, _ in OUTER_ROWS if o != 2]
        if name == "scalar-on-computed":
            rows = [(o, w) for o, w in rows if w > 0]
        if name == "scalar-where":
            rows = [(o, w) for o, w in rows if o <= 3]
        return rows
    geometry = dict(QUERIES)
    targets = [t for _, t in TARGETS]
    if name.startswith("transform-"):
        return [
            (key, near)
            for key, place in PLACES
            for near, _ in sorted(PLACES, key=lambda other: _great_circle(place, other[1]))[:2]
        ]
    centroids = [_centroid(t) for t in targets]
    if name in ("centroid-target-k2", "centroid-target-k6"):
        k = 2 if name == "centroid-target-k2" else 6
        return [(key, d) for key, query in QUERIES for d in _ranked(query, centroids, k)]
    if name == "point-query-k2":
        return [(key, d) for key, query in QUERIES for d in _ranked(_swapped(query), targets, 2)]
    if name == "st-knn-computed-k3":
        return [(key, d) for key, query in QUERIES for d in _nearest(_swapped(query), centroids, 3)]
    if name == "st-knn-distances-k20":
        return [(key, d) for key, query in QUERIES for d in _nearest(query, targets, 20)]
    if name == "st-knn-filtered-k2":
        kept = [t for key, t in TARGETS if key in NEAR_AND_NULL]
        return [(key, d) for key, query in QUERIES for d in _nearest(query, kept, 2)]
    if name == "st-knn-average-top":
        regions = [r for _, r in REGIONS]
        groups = [
            (key, sum(found) / len(found))
            for key, query in QUERIES
            if (found := _nearest(query, regions, 3))
        ]
        return sorted(groups, key=lambda row: (-row[1], row[0]))[:2]
    if name == "counts-k5":
        out = []
        for key, query in QUERIES:
            found = _ranked(query, targets, 5)
            out.append((key, len(found), sum(d is not None for d in found)))
        return out
    if name in ("distances-k3", "distances-k20"):
        k = 3 if name == "distances-k3" else 20
        return [(key, d) for key, query in QUERIES for d in _ranked(query, targets, k)]
    if name == "null-distance-targets-k2":
        kept = [t for key, t in TARGETS if key in (11, 12, 13, 15, 18)]
        return [(key, d) for key, query in QUERIES for d in _ranked(query, kept, 2)]
    if name == "left-join-k2":
        return [
            (o_id, d)
            for o_id, q_id in OUTER_ROWS
            for d in _ranked(geometry.get(q_id), targets, 2)
        ]
    nearest = min(
        (t for t in TARGETS if _distance(geometry[1], t[1]) is not None),
        key=lambda t: _distance(geometry[1], t[1]),
    )
    return [(1, _distance(nearest[1], ("point", 0.0, 0.0)) / float(nearest[0] - 16))]


# --- WKB and tables -----------------------------------------------------------


def _wkb(geometry):
    if geometry is None:
        return None
    if isinstance(geometry[0], float):
        return struct.pack("<BIdd", 1, 1, *geometry)
    if geometry == "EMPTY_POINT":
        return struct.pack("<BIdd", 1, 1, math.nan, math.nan)
    if geometry == "EMPTY_POLYGON":
        return struct.pack("<BII", 1, 3, 0)
    kind, x, y = geometry
    if kind == "point":
        return struct.pack("<BIdd", 1, 1, x, y)
    ring = [(x, y), (x + 1.0, y), (x + 1.0, y + 1.0), (x, y + 1.0), (x, y)]
    return struct.pack("<BIII", 1, 3, 1, len(ring)) + b"".join(
        struct.pack("<dd", px, py) for px, py in ring
    )


def _tables():
    def table(rows, names):
        fields = [pa.field(names[0], pa.int64()), pa.field(names[1], pa.binary())]
        return pa.Table.from_pylist(
            [{names[0]: key, names[1]: _wkb(geometry)} for key, geometry in rows],
            schema=pa.schema(fields),
        )

    return {
        "queries.parquet": table(QUERIES, ["q_id", "q_geom"]),
        "targets.parquet": table(TARGETS, ["t_id", "t_geom"]),
        "regions.parquet": table(REGIONS, ["r_id", "r_geom"]),
        "places.parquet": table(PLACES, ["p_id", "p_geom"]),
        "scalar_rows.parquet": pa.Table.from_pylist(
            [{"o_id": o, "q_id": q} for o, q in SCALAR_ROWS],
            schema=pa.schema([pa.field("o_id", pa.int64()), pa.field("q_id", pa.int64())]),
        ),
        "outer_rows.parquet": pa.Table.from_pylist(
            [{"o_id": o, "q_id": q} for o, q in OUTER_ROWS],
            schema=pa.schema([pa.field("o_id", pa.int64()), pa.field("q_id", pa.int64())]),
        ),
    }




def _typed(row, types: str):
    def cell(value, kind):
        if value is None:
            return None
        return float(value) if kind == "f" else int(value)

    return tuple(cell(v, kind) for v, kind in zip(row, types))


def _statement(name: str) -> str:
    sql, postgis, _, _ = SQL[name]
    return f"SET search_path = {SCHEMA}, public;\n{postgis or sql};"


def _agrees(observed, modelled, types: str) -> bool:
    if len(observed) != len(modelled):
        return False
    for got, want in zip(observed, modelled):
        for value, expected, kind in zip(got, want, types):
            if kind != "f" or value is None or expected is None:
                if value != expected:
                    return False
            elif not math.isclose(value, expected, rel_tol=1e-12, abs_tol=1e-12):
                return False
    return True


def _sorted(values):
    return sorted(values, key=lambda row: tuple((v is None, v or 0) for v in row))


def _tsv(values) -> str:
    def cell(value):
        return "\\N" if value is None else repr(value) if isinstance(value, float) else str(value)

    return "".join("\t".join(cell(v) for v in row) + "\n" for row in values)


def _cases() -> list[dict]:
    """The manifest's case records: what the live test reads for each case."""
    return [
        {
            "name": name,
            "sql": f"{name}.sql",
            "types": types,
            "ordered": ordered,
            "expected": f"{name}.tsv",
            "distances": DISTANCES.get(name, []),
            "averages": AVERAGES.get(name, []),
            "transform": name in TRANSFORM,
        }
        for name, (_, _, types, ordered) in SQL.items()
    ]


def _fields() -> dict:
    """The manifest's fields but `reference` and `sha256`, which need no reference."""
    return {"generator": "tools/lateral_knn_file_fixture.py",
            "tables": sorted(file.removesuffix(".parquet") for file in _tables()), "cases": _cases(),
            "distance_scale": distance_scale()}


def manifest_sets() -> dict[Path, dict[str, list[str]]]:
    """Owned fixture directories and their manifest list names, in corpus order."""
    return {FIXTURE: {"tables": sorted(file.removesuffix(".parquet") for file in _tables()),
                      "cases": list(SQL)}}
