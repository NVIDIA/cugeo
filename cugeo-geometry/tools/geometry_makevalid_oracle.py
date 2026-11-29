#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the standalone SDK makevalid captures.

check is offline and validates stored provenance, inventory, hashes and independent WKB decoding.
Ordered EWKB and the SQL dump retain evidence beyond contract equality.
Run: uv run python tools/geometry_makevalid_oracle.py check.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oracle_manifest

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "backends/cuda/tests/geometry/fixtures/makevalid"
SQUARE = "POLYGON((0 0,10 0,10 10,0 10,0 0))"
CASES = [
    ("bowtie", "POLYGON((0 0,10 10,10 0,0 10,0 0))", None),
    ("off_grid", "POLYGON((0.1 0.2,3.7 4.1,3.2 0.3,0.2 3.9,0.1 0.2))", None),
    ("overlapping_parts", "MULTIPOLYGON(((0 0,6 0,6 6,0 6,0 0)),((4 4,10 4,10 10,4 10,4 4)))", None),
    ("outward_spike", "POLYGON((0 0,10 0,10 10,5 10,5 20,5 10,0 10,0 0))", None),
    ("inward_spike", "POLYGON((0 0,10 0,10 10,5 10,5 5,5 10,0 10,0 0))", None),
    ("collapsed_line", "POLYGON((0 0,10 0,5 0,0 0))", None),
    ("collapsed_point", "POLYGON((2 3,2 3,2 3,2 3))", None),
    ("outside_hole", "POLYGON((0 0,10 0,10 10,0 10,0 0),(20 20,30 20,30 30,20 30,20 20))", None),
    ("nested_result", "MULTIPOLYGON(((0 0,10 0,10 10,0 10,0 0)),((20 0,25 0,23 0,20 0)),((30 0,30 0,30 0,30 0)))", None),
    ("valid", SQUARE, None),
    ("valid_hole", "POLYGON((0 0,0 10,10 10,10 0,0 0),(2 2,8 2,8 8,2 8,2 2))", None),
    ("valid_repeated", "POLYGON((0 0,10 0,10 0,10 10,0 10,0 0))", None),
    ("empty_polygon", "POLYGON EMPTY", None),
    ("empty_multi", "MULTIPOLYGON EMPTY", None),
    ("empty_member", "MULTIPOLYGON(EMPTY,((0 0,1 0,1 1,0 0)))", None),
    ("null", None, None),
    ("xyz", "POLYGON Z((0 0 1,10 10 2,10 0 3,0 10 4,0 0 1))", None),
    ("xym", "POLYGON M((0 0 1,10 10 2,10 0 3,0 10 4,0 0 1))", None),
    ("xyzm", "POLYGON ZM((0 0 1 5,10 10 2 6,10 0 3 7,0 10 4 8,0 0 1 5))", None),
    ("point_input", "POINT(1 2)", None),
    ("nested_transport", "GEOMETRYCOLLECTION(GEOMETRYCOLLECTION(POINT(1 2),LINESTRING EMPTY),POLYGON EMPTY)", None),
    ("explicit_linework", SQUARE, "method=linework"),
    ("structure", SQUARE, "method=structure"),
    ("keepcollapsed", SQUARE, "method=structure keepcollapsed=false"),
    ("invalid_method", SQUARE, "method=unknown"),
    ("shared_edge_parts", "MULTIPOLYGON(((0 0,5 0,5 5,0 5,0 0)),((5 0,10 0,10 5,5 5,5 0)))", None),
    ("touching_parts", "MULTIPOLYGON(((0 0,5 0,5 5,0 5,0 0)),((5 5,10 5,10 10,5 10,5 5)))", None),
    ("hole_touch_valid", "POLYGON((0 0,10 0,10 10,0 10,0 0),(5 0,7 3,3 3,5 0))", None),
    ("hole_vertex_touch_valid", "POLYGON((0 0,10 0,10 10,0 10,0 0),(0 0,5 2,2 5,0 0))", None),
    ("holes_touch_once", "POLYGON((0 0,10 0,10 10,0 10,0 0),(2 2,4 2,4 4,2 4,2 2),(4 4,6 4,6 6,4 6,4 4))", None),
    ("hole_chain", "POLYGON((0 0,10 0,10 10,0 10,0 0),(0 5,2 4,2 6,0 5),(2 6,4 6,3 8,2 6))", None),
    ("shell_in_hole", "MULTIPOLYGON(((0 0,10 0,10 10,0 10,0 0),(2 2,8 2,8 8,2 8,2 2)),((3 3,7 3,7 7,3 7,3 3)))", None),
    ("shell_in_hole_touches",
     "MULTIPOLYGON(((0 0,10 0,10 10,0 10,0 0),(2 2,8 2,8 8,2 8,2 2)),((2 5,5 2,8 5,5 8,2 5)))", None),
    ("collinear_vertices", "POLYGON((0 0,5 0,10 0,10 10,0 10,0 0))", None),
    ("three_point_ring", "POLYGON((0 0,10 0,0 10,0 0))", None),
    ("mixed_orientation", "MULTIPOLYGON(((0 0,0 1,1 1,1 0,0 0)),((2 0,3 0,3 1,2 1,2 0)))", None),
    ("hole_double_touch", "POLYGON((0 0,10 0,10 10,0 10,0 0),(5 0,10 5,5 10,0 5,5 0))", None),
    ("hole_two_vertex_touches", "POLYGON((0 0,10 0,10 10,0 10,0 0),(0 0,5 5,10 0,5 2,0 0))", None),
    ("hole_cycle", "POLYGON((0 0,10 0,10 10,0 10,0 0),(0 5,4 3,5 5,4 7,0 5),(5 5,6 3,10 5,6 7,5 5))", None),
    ("holes_touch_twice", "POLYGON((0 0,10 0,10 10,0 10,0 0),(2 2,6 2,6 6,2 2),(2 2,2 6,6 6,2 2))", None),
    ("nested_holes", "POLYGON((0 0,10 0,10 10,0 10,0 0),(1 1,9 1,9 9,1 9,1 1),(2 2,8 2,8 8,2 8,2 2))", None),
    ("nested_shells", "MULTIPOLYGON(((0 0,10 0,10 10,0 10,0 0)),((2 2,8 2,8 8,2 8,2 2)))", None),
    ("nested_shell_touch", "MULTIPOLYGON(((0 0,10 0,10 10,0 10,0 0)),((0 0,5 2,2 5,0 0)))", None),
    ("self_touch_ring", "POLYGON((0 0,10 0,10 10,5 10,7 5,3 5,5 10,0 10,0 0))", None),
    ("hole_outside_touching", "POLYGON((0 0,10 0,10 10,0 10,0 0),(10 5,15 2,15 8,10 5))", None),
    ("hole_crosses_shell", "POLYGON((0 0,10 0,10 10,0 10,0 0),(5 5,15 5,15 6,5 6,5 5))", None),
    ("hole_equals_shell", "POLYGON((0 0,10 0,10 10,0 10,0 0),(0 0,10 0,10 10,0 10,0 0))", None),
    ("bowtie_hole", "POLYGON((0 0,10 0,10 10,0 10,0 0),(2 2,8 8,8 2,2 8,2 2))", None),
    ("bowtie_in_square", "MULTIPOLYGON(((0 0,20 0,20 20,0 20,0 0)),((5 5,15 15,15 5,5 15,5 5)))", None),
    ("dangle_in_hole", "POLYGON((0 0,10 0,10 10,0 10,0 0),(2 2,8 2,8 5,9 5,8 5,8 8,2 8,2 2))", None),
    ("spike_outside", "POLYGON((0 0,10 0,10 10,0 10,0 5,-5 5,0 5,0 0))", None),
    ("three_overlaps",
     "MULTIPOLYGON(((0 0,6 0,6 6,0 6,0 0)),((3 0,9 0,9 6,3 6,3 0)),((1.5 3,7.5 3,7.5 9,1.5 9,1.5 3)))", None),
    ("pentagram", "POLYGON((0 0,2 6,4 0,-1 4,5 4,0 0))", None),
    ("duplicate_parts", "MULTIPOLYGON(((0 0,10 0,10 10,0 10,0 0)),((0 0,10 0,10 10,0 10,0 0)))", None),
    ("empty_member_invalid", "MULTIPOLYGON(EMPTY,((0 0,10 10,10 0,0 10,0 0)))", None),
    ("zero_area", "POLYGON((0 0,10 0,10 0,0 0))", None),
    ("multi_collapsed_line", "MULTIPOLYGON(((0 0,10 0,0 0,0 0)))", None),
    ("multi_collapsed_point", "MULTIPOLYGON(((1 1,1 1,1 1,1 1)))", None),
    ("empty_then_collapsed", "MULTIPOLYGON(EMPTY,((1 1,1 1,1 1,1 1)))", None),
    ("collapsed_later_ring", "POLYGON((0 0,10 0,10 10,0 10,0 0),(5 5,5 5,5 5,5 5))", None),
    ("collapse_on_edge", "POLYGON((0 0,10 0,10 10,0 10,0 0),(5 0,5 0,5 0,5 0))", None),
    ("two_collapsed_points", "MULTIPOLYGON(((1 1,1 1,1 1,1 1)),((2 2,2 2,2 2,2 2)))", None),
    ("first_point_lines", "MULTIPOLYGON(((5 5,5 5,5 5,5 5)),((10 0,20 0,15 0,10 0)))", None),
    ("first_point_nested",
     "MULTIPOLYGON(((5 5,5 5,5 5,5 5)),((10 0,20 0,15 0,10 0)),((30 30,30 30,30 30,30 30)))", None),
    ("first_point_on_line", "MULTIPOLYGON(((12 0,12 0,12 0,12 0)),((10 0,20 0,15 0,10 0)))", None),
    ("first_point_on_area", "MULTIPOLYGON(((15 0,15 0,15 0,15 0)),((10 0,20 0,20 10,10 10,10 0)))", None),
    ("first_point_with_area", "MULTIPOLYGON(((5 5,5 5,5 5,5 5)),((10 0,20 0,20 10,10 10,10 0)))", None),
    # Self-crossing pentagons whose constructed crossings the geometry library 3.14's
    # double-double intersection rounds differently from the geometry library 3.9's formula.
    ("random_crossings_1", "POLYGON((91.99159440519327 69.81463247108903,50.796729565295905 62.545396252101284,"
     "95.89875684768653 12.193649438191212,26.966211642012084 63.83930783848722,"
     "41.70547012762638 19.798544722734167,91.99159440519327 69.81463247108903))", None),
    ("random_crossings_2", "POLYGON((86.61311759708454 27.831323783073703,89.51808450260873 21.18184038163754,"
     "84.88174705215134 24.254608706900825,95.83059911991862 91.10044846956565,"
     "58.847186303707254 39.15822391759794,86.61311759708454 27.831323783073703))", None),
    ("random_crossings_3", "POLYGON((41.39620147021876 22.459087386170772,92.037767664139 90.3408029204721,"
     "20.822741891724426 7.488205261858671,94.89131648867895 90.93588265193053,"
     "16.482031777001115 50.3985553359871,41.39620147021876 22.459087386170772))", None),
    # A face and the face filling its hole whose floating-point envelope areas
    # are equal (2^53 - 0.5 rounds to 2^53), which BuildArea's sort by area
    # may order either way.
    ("equal_envelope_area", "MULTIPOLYGON(((0 0,9007199254740992 0,9007199254740992 9007199254740992,"
     "0 9007199254740992,0 0),(0.5 0.5,9007199254740992 9007199254740992,0.5 1,0.5 0.5)),"
     "((-10 -10,-5 -5,-5 -10,-10 -5,-10 -10)))", None),
    ("snapped_sliver", "POLYGON((2872.2806694103087 142629.32761747442,2874.597938724078 142629.3276174744,"
     "2872.1450840003336 142629.32761747437,2872.4681060585167 142629.32761747442,"
     "2873.368990095339 142629.32761747437,2872.2806694103087 142629.32761747442))", None),
    ("snapped_star", "POLYGON((57967.0832701 -72380559.42172296,56035.3270583585 -72380483.27824111,"
     "57489.91416647406 -72379687.36348096,56512.496161984796 -72381355.33648312,"
     "56500.912607157414 -72379694.26030722,57501.497721298416 -72381348.43965685,"
     "57967.0832701 -72380559.42172296))", None),
]
# Rows the geometry library 3.14.1 repairs only after the validated floating-point noding of
# ST_MakeValid's boundary union throws and the union retries with snapping:
# the device repair never snaps, so they are capability gaps.
SNAPPED = {"snapped_sliver", "snapped_star"}


def decode(wkb):
    """Decode complete ISO/EWKB records to typed, nested trees of ordinate bits."""
    if wkb is None:
        return None
    data, pos = bytes.fromhex(wkb), 0

    def read(fmt):
        nonlocal pos
        size = struct.calcsize(fmt)
        value = struct.unpack_from(fmt, data, pos)
        pos += size
        return value[0] if len(value) == 1 else value

    def geometry(srid=0):
        endian = read("B")
        if endian not in (0, 1):
            raise ValueError("invalid WKB byte order")
        order = "<" if endian else ">"
        code = read(order + "I")
        base = code & 0x0fffffff
        family, axes = base % 1000, base // 1000
        z, m = bool(code & 0x80000000) or axes in (1, 3), bool(code & 0x40000000) or axes in (2, 3)
        if code & 0x20000000:
            srid = read(order + "I")
        if family not in range(1, 8) or axes not in range(4):
            raise ValueError("unsupported WKB type")
        def point():
            return [struct.pack(">d", read(order + "d")).hex() for _ in range(2 + z + m)]
        def line():
            return [point() for _ in range(read(order + "I"))]
        value = (point() if family == 1 else line() if family == 2 else
                 [line() for _ in range(read(order + "I"))] if family == 3 else
                 [geometry(srid) for _ in range(read(order + "I"))])
        return [family, int(z) + 2 * int(m), srid, value]
    tree = geometry()
    if pos != len(data):
        raise ValueError("trailing WKB bytes")
    return tree


def canonical(tree, ordered=False):
    """Exact comparison under makevalid.md: ring rotation and sibling bags only."""
    if tree is None:
        return None
    family, axes, srid, value = tree
    def bag(items):
        return items if ordered else sorted(items, key=repr)
    if family == 3:
        rings = []
        for ring in value:
            body = ring[:-1]
            if ring and ring[0] != ring[-1]:
                raise ValueError("unclosed polygon ring")
            rings.append(ring if ordered or not body else min(
                body[i:] + body[:i] for i in range(len(body))))
        value = rings[:1] + bag(rings[1:])
    elif family >= 4:
        value = bag([canonical(child, ordered) for child in value])
    return [family, axes, srid, value]


CAPTURE_SQL = """CREATE FUNCTION capture(w text, p text) RETURNS jsonb LANGUAGE plpgsql AS $$
        DECLARE a geometry; g geometry; BEGIN
          a := ST_GeomFromText(w,4326);
          g := CASE WHEN p IS NULL THEN ST_MakeValid(a) ELSE ST_MakeValid(a,p) END;
          RETURN jsonb_build_object('sqlstate','00000','input',encode(ST_AsEWKB(a),'hex'),
            'output',encode(ST_AsEWKB(g),'hex'),'ewkt',ST_AsEWKT(g),'empty',ST_IsEmpty(g),
            'valid',ST_IsValid(g),'dump',(SELECT jsonb_agg(jsonb_build_object(
              'path',path,'ewkt',ST_AsEWKT(geom)) ORDER BY path) FROM ST_Dump(g)),
            'controls',(SELECT jsonb_agg(jsonb_build_object('name',name,
              'wkb',encode(ST_AsEWKB(v),'hex'),'topology_equal',ST_Equals(g,v)))
              FROM (VALUES ('reverse',ST_Reverse(g)),('areal',ST_CollectionExtract(g,3)),
                ('xy',ST_Force2D(g)),('collection',ST_ForceCollection(g)),
                ('translated',ST_Translate(g,0.125,0))) AS c(name,v)));
        EXCEPTION WHEN OTHERS THEN RETURN jsonb_build_object(
          'sqlstate',SQLSTATE,'message',SQLERRM); END $$;"""




def _literal(value):
    return "NULL" if value is None else "'" + value.replace("'", "''") + "'"


def _case_sql(wkt, parameters):
    return f"SELECT capture({_literal(wkt)},{_literal(parameters)});"


def capture_sql():
    """The SQL that captured the cases, in order: the capture function, then each case's capture."""
    return "\n".join([CAPTURE_SQL, *(_case_sql(wkt, parameters) for _, wkt, parameters in CASES)]) + "\n"




def check_offline(directory=FIXTURE):
    manifest = json.loads((directory / "manifest.json").read_text())
    rows = json.loads((directory / "cases.json").read_text())
    def require(condition, message):
        if not condition:
            raise ValueError(message)
    oracle_manifest.check(directory, manifest, names={"capture.sql", "cases.json"},
                          rendered={"capture.sql": CAPTURE_SQL.encode()},
                          fields={"generator": "tools/geometry_makevalid_oracle.py"}, capture=capture_sql())
    require([(r["name"], r["wkt"], r["parameters"]) for r in rows] == CASES, "case inventory differs")
    for row in rows:
        require(len(row["sqlstate"]) == 5, "invalid SQLSTATE")
        if row["sqlstate"] == "00000":
            canonical(decode(row["input"]))
            canonical(decode(row["output"]))
            for control in row["controls"] or []:
                canonical(decode(control["wkb"]))
        else:
            require(isinstance(row.get("message"), str) and bool(row["message"].strip()),
                    "missing reference error diagnostic")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["check"])
    args = parser.parse_args()
    rows = check_offline()
    print(f"PASS {len(rows)} MakeValid reference cases ({args.command})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
