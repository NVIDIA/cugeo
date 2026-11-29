#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SRID oracle cases and their recorded corpus identity.

Answers in srid_mismatch_oracle.inc are independent pinned PostgreSQL captures:
geometry(Geometry, declared) casts and ST_Distance of typed operands.

A FlatGeobuf feature is ISO WKB bound to its header's SRID, so its case is
ST_GeomFromWKB(wkb, header SRID), or ST_GeomFromWKB(wkb) under a declared SRID
of 0, where the source reads no header SRID. The SQL oracle reads no GeoJSON
FeatureCollection, so a document "crs" member is evaluated as the same member
on the geometry. The oracle records the corpus hash of CASES and
OPERAND_CASES, which tests/qualification/test_srid_mismatch_oracle.py
checks.
"""
from __future__ import annotations

import hashlib
import json

EWKB_3857 = "0101000020110f0000000000000000f03f0000000000000040"
EWKB_4326 = "0101000020e6100000000000000000f03f0000000000000040"
EWKB_4326_FAR = "0101000020e610000000000000000008400000000000001040"
WKB_FAR = "010100000000000000000008400000000000001040"
FGB_POLYGON = "ST_AsBinary('MULTIPOLYGON(((0 0, 1 0, 1 1, 0 0)))'::geometry)"
GEOJSON_POINT = '{"type":"Point","coordinates":[1,2]}'
GEOJSON_3857 = ('{"type":"Point","coordinates":[1,2],'
                '"crs":{"type":"name","properties":{"name":"EPSG:3857"}}}')

# (name, input as the file holds it, declared SRID, the geometry the SQL oracle builds from the input).
CASES = [
    ("csv_ewkt_row_srid", "SRID=3857;POINT(3 4)", 4326, "'SRID=3857;POINT(3 4)'::geometry"),
    ("csv_ewkt_match", "SRID=4326;POINT(3 4)", 4326, "'SRID=4326;POINT(3 4)'::geometry"),
    ("csv_ewkb_row_srid", EWKB_3857, 4326, f"'{EWKB_3857}'::geometry"),
    ("csv_ewkb_match", EWKB_4326, 4326, f"'{EWKB_4326}'::geometry"),
    ("fgb_header_srid", "4326", 3857, f"ST_GeomFromWKB({FGB_POLYGON}, 4326)"),
    ("fgb_header_match", "4326", 4326, f"ST_GeomFromWKB({FGB_POLYGON}, 4326)"),
    ("geojson_declared_srid", GEOJSON_POINT, 3857, f"ST_GeomFromGeoJSON('{GEOJSON_POINT}')"),
    ("geojson_crs_member", GEOJSON_3857, 4326, f"ST_GeomFromGeoJSON('{GEOJSON_3857}')"),
    ("geojson_match", GEOJSON_POINT, 4326, f"ST_GeomFromGeoJSON('{GEOJSON_POINT}')"),
    ("csv_ewkt_declared_0", "SRID=3857;POINT(3 4)", 0, "'SRID=3857;POINT(3 4)'::geometry"),
    ("csv_ewkt_plain_declared_0", "POINT(3 4)", 0, "'POINT(3 4)'::geometry"),
    ("csv_ewkb_declared_0", EWKB_4326, 0, f"'{EWKB_4326}'::geometry"),
    ("fgb_declared_0", "4326", 0, f"ST_GeomFromWKB({FGB_POLYGON})"),
    ("geojson_declared_0", GEOJSON_POINT, 0, f"ST_GeomFromGeoJSON('{GEOJSON_POINT}')"),
]

# (name, left input, its declared SRID, right input, its declared SRID): WKB or
# EWKB hex measured as ST_Distance(left::geometry(Geometry, left SRID),
# right::geometry(Geometry, right SRID)).
OPERAND_CASES = [
    ("operands_mixed", EWKB_4326, 4326, EWKB_3857, 3857),
    ("operands_mixed_0", EWKB_4326, 4326, WKB_FAR, 0),
    ("operands_match", EWKB_4326, 4326, EWKB_4326_FAR, 4326),
]


def corpus_sha256(cases: list[tuple[str, str, int, str]], operand_cases: list[tuple[str, str, int, str, int]]) -> str:
    """The SHA-256 of both corpora as canonical JSON, recorded in the oracle."""
    corpus = [[list(case) for case in cases], [list(case) for case in operand_cases]]
    text = json.dumps(corpus, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("ascii")).hexdigest()
