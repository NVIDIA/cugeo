#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic FlatGeobuf fixtures and a file-order oracle.

Run from the project root:

    uv run python crates/execution/tests/fixtures/flatgeobuf/generate.py
    uv run python .../generate.py --check
    uv run python .../generate.py --check-gdal

The fixtures use GDAL 3.8.4 (`ogr2ogr` and `ogrinfo`) with FlatGeobuf and
SQLite drivers. `-lco SPATIAL_INDEX=NO` disables the spatial index.
`read_fgb` produces `expected.json` from written bytes in file order; indexed
files may have a different input order. `--check-gdal` compares geometry and
attributes using `ogrinfo` text and `-json` output. The oracle maps `fixtures`
to headers and features and `corrupt` to descriptions; NULL and EMPTY geometry
have no bounding box.
GDAL 3.8.4 writes the JSON field as String; the generator patches its type
byte to JSON, whose value encoding is the same UTF-8 representation.
"""

from __future__ import annotations

import argparse
import filecmp
import json
import math
import os
import random
import re
import shutil
import sqlite3
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAGIC_PREFIX = b"fgb\x03fgb"  # byte 7 is the patch version (GDAL 3.8.4 writes 1)
NODE_ITEM_SIZE = 40

# FlatGeobuf GeometryType
UNKNOWN, POINT, LINESTRING, POLYGON, MULTIPOINT, MULTILINESTRING, MULTIPOLYGON, COLLECTION = range(8)
GEOMETRY_NAMES = {
    POINT: "POINT",
    LINESTRING: "LINESTRING",
    POLYGON: "POLYGON",
    MULTIPOINT: "MULTIPOINT",
    MULTILINESTRING: "MULTILINESTRING",
    MULTIPOLYGON: "MULTIPOLYGON",
    COLLECTION: "GEOMETRYCOLLECTION",
}

# FlatGeobuf ColumnType
(BYTE, UBYTE, BOOL, SHORT, USHORT, INT, UINT, LONG, ULONG, FLOAT, DOUBLE,
 STRING, JSON, DATETIME, BINARY) = range(15)
FIXED_FORMATS = {
    BYTE: "<b", UBYTE: "<B", BOOL: "<B", SHORT: "<h", USHORT: "<H", INT: "<i",
    UINT: "<I", LONG: "<q", ULONG: "<Q", FLOAT: "<f", DOUBLE: "<d",
}
VARIABLE_TYPES = {STRING, JSON, DATETIME, BINARY}

FIXTURE_ORDER = [
    "points.fgb", "points_noindex.fgb", "multipolygons.fgb",
    "multipolygons_noindex.fgb", "polygons_z.fgb", "lines_zm.fgb",
    "multilines_m.fgb", "multipoints_z.fgb", "mixed_regions.fgb",
    "mixed_point_region.fgb", "crs_3857.fgb", "grid_indexed.fgb",
    "all_types.fgb",
]
CORRUPT_ORDER = [
    "corrupt_xy_length.fgb", "corrupt_vtable.fgb", "corrupt_feature_size.fgb",
    "corrupt_header.fgb", "truncated.fgb",
]
# Exclude GDAL-version-dependent files from byte comparisons.
NONDETERMINISTIC: set[str] = set()
# GDAL 3.8.4 aborts reading at a feature holding an empty LineString.
GDAL_READABLE_PREFIX = {"lines_zm.fgb": 7}
# Stored values GDAL 3.8.4 cannot return unchanged (skipped by --check-gdal).
GDAL_UNREPRESENTABLE = {
    ("all_types.fgb", 8, "c_string"): "embedded NUL; GDAL truncates the string at the NUL",
}


# --------------------------------------------------------------------------
# FlatBuffers reading
# --------------------------------------------------------------------------


class FbError(ValueError):
    pass


class Table:
    """A FlatBuffers table inside ``buf``: a FlatBuffer (root uoffset at 0)
    that followed a uint32 size prefix. FlatBuffers alignment is relative to
    the start of that size prefix, i.e. to ``buf`` offset -4."""

    def __init__(self, buf: bytes, pos: int):
        if pos < 0 or pos + 4 > len(buf) or pos % 4:
            raise FbError(f"bad table position {pos}")
        self.buf = buf
        self.pos = pos
        self.vtable = pos - struct.unpack_from("<i", buf, pos)[0]
        if self.vtable < 0 or self.vtable + 4 > len(buf) or self.vtable % 2:
            raise FbError(f"bad vtable position {self.vtable}")
        self.vtable_size, self.inline_size = struct.unpack_from("<HH", buf, self.vtable)
        if self.vtable + self.vtable_size > len(buf) or pos + self.inline_size > len(buf):
            raise FbError("vtable/table out of bounds")

    def field_offset(self, index: int) -> int:
        entry = 4 + 2 * index
        if entry + 2 > self.vtable_size:
            return 0
        return struct.unpack_from("<H", self.buf, self.vtable + entry)[0]

    def has(self, index: int) -> bool:
        return self.field_offset(index) != 0

    def scalar(self, index: int, fmt: str, default):
        off = self.field_offset(index)
        if not off:
            return default
        return struct.unpack_from(fmt, self.buf, self.pos + off)[0]

    def _target(self, index: int) -> int | None:
        off = self.field_offset(index)
        if not off:
            return None
        field = self.pos + off
        target = field + struct.unpack_from("<I", self.buf, field)[0]
        if target + 4 > len(self.buf):
            raise FbError("offset out of bounds")
        return target

    def vector(self, index: int, elem_size: int) -> tuple[int, int] | None:
        """Return (element start, length) of a vector field."""
        target = self._target(index)
        if target is None:
            return None
        length = struct.unpack_from("<I", self.buf, target)[0]
        start = target + 4
        if target % 4 or (start + 4) % min(elem_size, 8):
            raise FbError(f"misaligned vector of {elem_size}-byte elements at {start}")
        if start + length * elem_size > len(self.buf):
            raise FbError("vector out of bounds")
        return start, length

    def bytes_vector(self, index: int) -> bytes | None:
        vec = self.vector(index, 1)
        return None if vec is None else bytes(self.buf[vec[0]:vec[0] + vec[1]])

    def string(self, index: int) -> str | None:
        raw = self.bytes_vector(index)
        return None if raw is None else raw.decode("utf-8")

    def doubles(self, index: int) -> list[float] | None:
        vec = self.vector(index, 8)
        return None if vec is None else list(struct.unpack_from(f"<{vec[1]}d", self.buf, vec[0]))

    def uints(self, index: int) -> list[int] | None:
        vec = self.vector(index, 4)
        return None if vec is None else list(struct.unpack_from(f"<{vec[1]}I", self.buf, vec[0]))

    def table(self, index: int) -> Table | None:
        target = self._target(index)
        return None if target is None else Table(self.buf, target)

    def tables(self, index: int) -> list[Table] | None:
        vec = self.vector(index, 4)
        if vec is None:
            return None
        out = []
        for i in range(vec[1]):
            slot = vec[0] + 4 * i
            out.append(Table(self.buf, slot + struct.unpack_from("<I", self.buf, slot)[0]))
        return out


def root_table(buf: bytes) -> Table:
    return Table(buf, struct.unpack_from("<I", buf, 0)[0])


# --------------------------------------------------------------------------
# FlatGeobuf reading
# --------------------------------------------------------------------------


def packed_rtree_num_nodes(num_items: int, node_size: int) -> int:
    """Node count of the packed Hilbert R-tree (reference do/while loop).

    Note the reference implementation's do/while: one item yields 2 nodes.
    """
    if num_items == 0 or node_size < 2:
        raise FbError("no index for zero items or node size < 2")
    n = num_items
    total = n
    while True:
        n = (n + node_size - 1) // node_size
        total += n
        if n == 1:
            return total


def parse_header(data: bytes) -> dict:
    if data[:7] != MAGIC_PREFIX:
        raise FbError("bad magic")
    header_size = struct.unpack_from("<I", data, 8)[0]
    if 12 + header_size > len(data):
        raise FbError("header size exceeds file")
    buf = data[12:12 + header_size]
    h = root_table(buf)
    columns = []
    for col in h.tables(7) or []:
        columns.append({"name": col.string(0), "type": col.scalar(1, "<B", 0)})
    crs = h.table(10)
    srid = 0
    crs_info = None
    if crs is not None:
        org = crs.string(0)
        code = crs.scalar(1, "<i", 0)
        crs_info = {
            "org": org, "code": code, "name": crs.string(2),
            "description": crs.string(3), "wkt_present": crs.has(4),
            "code_string": crs.string(5),
        }
        if org is None or org.upper() == "EPSG":
            srid = code
    return {
        "header_size": header_size,
        "name": h.string(0),
        "envelope": h.doubles(1),
        "geometry_type": h.scalar(2, "<B", 0),
        "has_z": bool(h.scalar(3, "<B", 0)),
        "has_m": bool(h.scalar(4, "<B", 0)),
        "has_t": bool(h.scalar(5, "<B", 0)),
        "has_tm": bool(h.scalar(6, "<B", 0)),
        "columns": columns,
        "features_count": h.scalar(8, "<Q", 0),
        "index_node_size_present": h.has(9),
        "index_node_size": h.scalar(9, "<H", 16),
        "srid": srid,
        "crs": crs_info,
        "title": h.string(11),
        "description": h.string(12),
        "metadata": h.string(13),
    }


def _fmt(v: float) -> str:
    return repr(float(v))


def decode_geometry(g: Table, geometry_type: int, has_z: bool, has_m: bool, notes: dict,
                    level: str = "feature") -> dict:
    """Decode a Geometry table into a nested python structure.

    ``geometry_type`` is the header type for a feature geometry (the
    Geometry's own ``type`` is used only when that is Unknown) or the implied
    part type for parts. ``notes`` collects writer behaviour for reporting.
    """
    own_type = g.scalar(6, "<B", 0)
    notes.setdefault(f"{level}_type_field", set()).add(own_type)
    gtype = own_type if geometry_type == UNKNOWN else geometry_type
    if gtype == UNKNOWN:
        raise FbError("geometry without a type under an Unknown header")
    parts = g.tables(7)
    xy = g.doubles(1) or []
    z = g.doubles(2) if has_z else None
    m = g.doubles(3) if has_m else None
    ends = g.uints(0)
    if gtype in (POLYGON, MULTILINESTRING) and xy:
        rings = len(split_ends([None] * (len(xy) // 2), ends))
        notes.setdefault("ends", set()).add(
            f"{GEOMETRY_NAMES[gtype]} {rings} ring(s)/line(s): ends {'absent' if ends is None else len(ends)}")
    npts = len(xy) // 2
    if len(xy) % 2 or (npts and ((has_z and z is None) or (has_m and m is None))) or \
            (z is not None and len(z) != npts) or (m is not None and len(m) != npts):
        raise FbError("inconsistent ordinate vector lengths")
    coords = []
    for i in range(npts):
        c = [xy[2 * i], xy[2 * i + 1]]
        if has_z:
            c.append(z[i])
        if has_m:
            c.append(m[i])
        coords.append(c)
    if gtype in (MULTIPOLYGON, COLLECTION) or (parts and gtype in (MULTILINESTRING, MULTIPOINT)):
        if parts is None and coords and gtype == MULTIPOLYGON:
            parts_decoded = [{"type": POLYGON, "rings": split_ends(coords, ends)}]
        else:
            implied = {MULTIPOLYGON: POLYGON, MULTILINESTRING: LINESTRING, MULTIPOINT: POINT}.get(gtype, UNKNOWN)
            parts_decoded = [decode_geometry(p, implied, has_z, has_m, notes, "part") for p in parts or []]
        return {"type": gtype, "parts": parts_decoded}
    if gtype == POINT:
        if npts > 1:
            raise FbError("point with more than one coordinate")
        return {"type": gtype, "coords": coords}
    if gtype in (LINESTRING, MULTIPOINT):
        return {"type": gtype, "coords": coords}
    if gtype in (POLYGON, MULTILINESTRING):
        return {"type": gtype, "rings": split_ends(coords, ends)}
    raise FbError(f"unsupported geometry type {gtype}")


def split_ends(coords: list, ends: list[int] | None) -> list[list]:
    if not coords:
        return []
    if not ends:
        return [coords]
    out, start = [], 0
    for end in ends:
        if end < start or end > len(coords):
            raise FbError("bad ends")
        out.append(coords[start:end])
        start = end
    if start != len(coords):
        raise FbError("ends do not cover xy")
    return out


def geometry_wkt(geom: dict, dim: str) -> str:
    name = GEOMETRY_NAMES[geom["type"]] + dim
    body = _wkt_body(geom)
    return f"{name} EMPTY" if body is None else f"{name} {body}"


def _coord(c) -> str:
    return " ".join(_fmt(v) for v in c)


def _wkt_body(geom: dict) -> str | None:
    t = geom["type"]
    if t == POINT:
        return f"({_coord(geom['coords'][0])})" if geom["coords"] else None
    if t == LINESTRING:
        return "(" + ",".join(_coord(c) for c in geom["coords"]) + ")" if geom["coords"] else None
    if t == MULTIPOINT:
        if "parts" in geom:
            pts = [p["coords"][0] for p in geom["parts"] if p["coords"]]
        else:
            pts = geom["coords"]
        return "(" + ",".join(f"({_coord(c)})" for c in pts) + ")" if pts else None
    if t in (POLYGON, MULTILINESTRING):
        if "parts" in geom:
            rings = [p["coords"] for p in geom["parts"]]
        else:
            rings = geom["rings"]
        if not rings:
            return None
        return "(" + ",".join("(" + ",".join(_coord(c) for c in r) + ")" for r in rings) + ")"
    if t == MULTIPOLYGON:
        bodies = [_wkt_body(p) for p in geom["parts"]]
        bodies = [b for b in bodies if b is not None]
        return "(" + ",".join(bodies) + ")" if bodies else None
    if t == COLLECTION:
        if not geom["parts"]:
            return None
        return "(" + ",".join(geometry_wkt(p, "") for p in geom["parts"]) + ")"
    raise FbError(f"no WKT for type {t}")


def _all_xy(geom: dict):
    for c in geom.get("coords", []):
        yield c[0], c[1]
    for r in geom.get("rings", []):
        for c in r:
            yield c[0], c[1]
    for p in geom.get("parts", []):
        yield from _all_xy(p)


def geometry_bbox(geom: dict) -> list[float] | None:
    pts = list(_all_xy(geom))
    if not pts:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return [min(xs), min(ys), max(xs), max(ys)]


def decode_properties(raw: bytes, columns: list[dict]) -> dict:
    values: dict = {c["name"]: None for c in columns}
    pos = 0
    while pos < len(raw):
        (index,) = struct.unpack_from("<H", raw, pos)
        pos += 2
        if index >= len(columns):
            raise FbError(f"property column {index} out of range")
        col = columns[index]
        ctype = col["type"]
        if ctype in VARIABLE_TYPES:
            (length,) = struct.unpack_from("<I", raw, pos)
            pos += 4
            payload = raw[pos:pos + length]
            if len(payload) != length:
                raise FbError("property out of bounds")
            pos += length
            value = payload.hex() if ctype == BINARY else payload.decode("utf-8")
        else:
            fmt = FIXED_FORMATS[ctype]
            (value,) = struct.unpack_from(fmt, raw, pos)
            pos += struct.calcsize(fmt)
            if ctype == BOOL:
                value = bool(value)
            elif ctype == ULONG:
                value = str(value)
            elif ctype in (FLOAT, DOUBLE):
                value = float(value)
        values[col["name"]] = value
    return values


def read_fgb(data: bytes) -> dict:
    """Read a FlatGeobuf file; returns header facts, oracle features and notes."""
    header = parse_header(data)
    pos = 12 + header["header_size"]
    count = header["features_count"]
    node_size = header["index_node_size"]
    index = None
    if node_size > 0 and count > 0:
        num_nodes = packed_rtree_num_nodes(count, node_size)
        index = (pos, num_nodes)
        pos += num_nodes * NODE_ITEM_SIZE
    data_start = pos
    dim = ("Z" if header["has_z"] else "") + ("M" if header["has_m"] else "")
    dim = f" {dim}" if dim else ""
    notes: dict = {"feature_columns_present": False}
    features, offsets = [], []
    while pos < len(data):
        offsets.append(pos - data_start)
        (size,) = struct.unpack_from("<I", data, pos)
        buf = data[pos + 4:pos + 4 + size]
        if len(buf) != size:
            raise FbError("feature size exceeds file")
        f = root_table(buf)
        if f.has(2):
            notes["feature_columns_present"] = True
        g = f.table(0)
        props_raw = f.bytes_vector(1)
        if g is None:
            wkt, bbox = None, None
        else:
            geom = decode_geometry(g, header["geometry_type"], header["has_z"], header["has_m"], notes)
            wkt, bbox = geometry_wkt(geom, dim), geometry_bbox(geom)
        features.append({
            "wkt": wkt,
            "bbox": bbox,
            "properties": decode_properties(props_raw or b"", header["columns"]),
            "_properties_vector": props_raw is not None,
        })
        pos += 4 + size
    if len(features) != count:
        raise FbError(f"features_count {count} but {len(features)} features")
    if index is not None:
        start, num_nodes = index
        leaves = [struct.unpack_from("<4dQ", data, start + NODE_ITEM_SIZE * i)
                  for i in range(num_nodes - count, num_nodes)]
        for leaf, off, feat in zip(leaves, offsets, features):
            if leaf[4] != off:
                raise FbError("leaf offsets are not the features in file order")
            if feat["bbox"] is not None and list(leaf[:4]) != feat["bbox"]:
                raise FbError("leaf box differs from feature bbox")
    return {"header": header, "features": features, "notes": notes,
            "data_start": data_start, "offsets": offsets}


def oracle_entry(result: dict) -> dict:
    h = result["header"]
    return {
        "header": {
            "geometry_type": h["geometry_type"],
            "has_z": h["has_z"],
            "has_m": h["has_m"],
            "features_count": h["features_count"],
            "index_node_size": h["index_node_size"],
            "srid": h["srid"],
            "columns": h["columns"],
        },
        "features": [{k: f[k] for k in ("wkt", "bbox", "properties")} for f in result["features"]],
    }


# --------------------------------------------------------------------------
# Minimal FlatBuffers / FlatGeobuf writer (for all_types.fgb)
# --------------------------------------------------------------------------


class FbWriter:
    """Front-to-back FlatBuffer writer.

    Layout: uint32 size prefix, root uoffset, then each table as
    [vtable][pad][table], with the children of a table written after it so
    every uoffset points forward. Tables are 8-aligned, scalars are aligned to
    their size and vector elements to their element size, all relative to the
    start of the size prefix (as the FlatBuffers ``FinishSizePrefixed``
    builder that GDAL uses does). ``finish`` returns prefix + FlatBuffer.
    """

    def __init__(self):
        self.buf = bytearray(8)

    def _pad_to(self, align: int, extra: int = 0):
        while (len(self.buf) + extra) % align:
            self.buf.append(0)

    def finish(self, root) -> bytes:
        pos = self.table(root)
        struct.pack_into("<I", self.buf, 4, pos - 4)
        self._pad_to(8)
        struct.pack_into("<I", self.buf, 0, len(self.buf) - 4)
        return bytes(self.buf)

    def table(self, fields: list) -> int:
        """fields: list of (index, kind, value); kind is a struct format for
        scalars or one of 'string', 'bytes', 'doubles', 'uints', 'table', 'tables'."""
        num = max((f[0] for f in fields), default=-1) + 1
        vt_size = 4 + 2 * num
        # Inline layout: soffset then scalars/offsets, biggest first.
        def width(kind):
            return struct.calcsize(kind) if kind.startswith("<") else 4
        ordered = sorted(fields, key=lambda f: (-width(f[1]), f[0]))
        layout, cursor = [], 4
        for f in ordered:
            w = width(f[1])
            cursor = (cursor + w - 1) // w * w
            layout.append((f, cursor))
            cursor += w
        inline_size = (cursor + 3) // 4 * 4
        self._pad_to(2)
        vtable = len(self.buf)
        self.buf += bytes(vt_size)
        self._pad_to(8)
        tpos = len(self.buf)
        self.buf += bytes(inline_size)
        struct.pack_into("<HH", self.buf, vtable, vt_size, inline_size)
        struct.pack_into("<i", self.buf, tpos, tpos - vtable)
        deferred = []
        for (index, kind, value), off in layout:
            struct.pack_into("<H", self.buf, vtable + 4 + 2 * index, off)
            if kind.startswith("<"):
                struct.pack_into(kind, self.buf, tpos + off, value)
            else:
                deferred.append((tpos + off, kind, value))
        for slot, kind, value in deferred:
            target = self._child(kind, value)
            struct.pack_into("<I", self.buf, slot, target - slot)
        return tpos

    def _vector(self, elem_size: int, count: int, payload: bytes) -> int:
        self._pad_to(max(elem_size, 4), extra=4)
        pos = len(self.buf)
        self.buf += struct.pack("<I", count) + payload
        return pos

    def _child(self, kind: str, value) -> int:
        if kind == "string":
            raw = value.encode("utf-8")
            pos = self._vector(1, len(raw), raw + b"\0")
            return pos
        if kind == "bytes":
            return self._vector(1, len(value), bytes(value))
        if kind == "doubles":
            return self._vector(8, len(value), struct.pack(f"<{len(value)}d", *value))
        if kind == "uints":
            return self._vector(4, len(value), struct.pack(f"<{len(value)}I", *value))
        if kind == "table":
            return self.table(value)
        if kind == "tables":
            pos = self._vector(4, len(value), bytes(4 * len(value)))
            for i, sub in enumerate(value):
                slot = pos + 4 + 4 * i
                target = self.table(sub)
                struct.pack_into("<I", self.buf, slot, target - slot)
            return pos
        raise ValueError(kind)


ALL_TYPE_COLUMNS = [
    ("c_byte", BYTE), ("c_ubyte", UBYTE), ("c_bool", BOOL), ("c_short", SHORT),
    ("c_ushort", USHORT), ("c_int", INT), ("c_uint", UINT), ("c_long", LONG),
    ("c_ulong", ULONG), ("c_float", FLOAT), ("c_double", DOUBLE),
    ("c_string", STRING), ("c_json", JSON), ("c_datetime", DATETIME),
    ("c_binary", BINARY),
]

FLT_MAX = struct.unpack("<f", struct.pack("<I", 0x7F7FFFFF))[0]
FLT_TRUE_MIN = struct.unpack("<f", struct.pack("<I", 0x00000001))[0]
DBL_TRUE_MIN = 5e-324

# (x, y) or None, then {column: value}; key order is the property write order.
ALL_TYPE_FEATURES = [
    ((0.0, 0.0), {"c_byte": -128, "c_ubyte": 0, "c_bool": False, "c_short": -32768, "c_ushort": 0,
                  "c_int": -2147483648, "c_uint": 0, "c_long": -9223372036854775808, "c_ulong": 0,
                  "c_float": -FLT_MAX, "c_double": -1.7976931348623157e308, "c_string": "",
                  "c_json": "{}", "c_datetime": "1970-01-01T00:00:00Z", "c_binary": b""}),
    ((1.0, 1.5), {"c_byte": 127, "c_ubyte": 255, "c_bool": True, "c_short": 32767, "c_ushort": 65535,
                  "c_int": 2147483647, "c_uint": 4294967295, "c_long": 9223372036854775807,
                  "c_ulong": 18446744073709551615, "c_float": FLT_MAX, "c_double": 1e308,
                  "c_string": "Zürich 東京 🌍", "c_json": '{"k":[1,2,3],"s":"ü"}',
                  "c_datetime": "2024-02-29T23:59:59.999+05:30", "c_binary": b"\x00\xff\x10\x80"}),
    ((-2.25, 3.0), {"c_ulong": 9223372036854775808, "c_float": FLT_TRUE_MIN, "c_double": DBL_TRUE_MIN,
                    "c_string": "subnormals"}),
    # non-ascending property order
    ((10.5, -7.125), {"c_binary": b"\xde\xad\xbe\xef", "c_string": "reversed", "c_double": -0.0,
                      "c_float": -0.0, "c_int": -1, "c_short": -1, "c_byte": -1, "c_bool": True}),
    ((100.0, 200.0), {"c_uint": 2147483648, "c_long": 4503599627370497, "c_ulong": 9223372036854775809,
                      "c_float": 0.1, "c_double": 0.1}),
    ((-180.0, -90.0), {}),  # properties vector present but empty
    ((180.0, 90.0), {"c_datetime": "2000-01-01", "c_json": "null", "c_bool": False}),
    ((3.141592653589793, 2.718281828459045), {"c_double": math.pi, "c_float": math.pi,
                                              "c_short": 12345, "c_ushort": 54321}),
    # non-ascending, sparse
    ((5.0, 5.0), {"c_json": "[]", "c_ubyte": 128, "c_byte": 0, "c_string": "a\u0000b"}),
    ((6.0, -6.0), {"c_long": -4503599627370497, "c_ulong": 4294967296, "c_binary": b"\x01"}),
    ((7.0, 7.0), None),  # no properties vector at all
    (None, {"c_int": 42, "c_string": "no geometry"}),
]


def encode_property(ctype: int, value) -> bytes:
    if ctype in VARIABLE_TYPES:
        raw = value if ctype == BINARY else value.encode("utf-8")
        return struct.pack("<I", len(raw)) + raw
    return struct.pack(FIXED_FORMATS[ctype], int(value) if ctype == BOOL else value)


def write_all_types() -> bytes:
    col_index = {name: i for i, (name, _) in enumerate(ALL_TYPE_COLUMNS)}
    col_type = dict(ALL_TYPE_COLUMNS)
    xs = [f[0][0] for f in ALL_TYPE_FEATURES if f[0]]
    ys = [f[0][1] for f in ALL_TYPE_FEATURES if f[0]]
    columns = [[(0, "string", name), (1, "<B", ctype)] for name, ctype in ALL_TYPE_COLUMNS]
    header = FbWriter().finish([
        (0, "string", "all_types"),
        (1, "doubles", [min(xs), min(ys), max(xs), max(ys)]),
        (2, "<B", POINT),
        (7, "tables", columns),
        (8, "<Q", len(ALL_TYPE_FEATURES)),
        (9, "<H", 0),
    ])
    out = bytearray(MAGIC_PREFIX + b"\x00")
    out += header  # includes its uint32 size prefix
    for xy, props in ALL_TYPE_FEATURES:
        fields = []
        if xy is not None:
            fields.append((0, "table", [(1, "doubles", list(xy))]))
        if props is not None:
            raw = b"".join(struct.pack("<H", col_index[name]) + encode_property(col_type[name], value)
                           for name, value in props.items())
            fields.append((1, "bytes", raw))
        out += FbWriter().finish(fields)  # size-prefixed Feature
    return bytes(out)


# --------------------------------------------------------------------------
# GDAL-written fixtures
# --------------------------------------------------------------------------


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    env = dict(os.environ, LC_ALL="C", CPL_DEBUG="OFF")
    return subprocess.run(cmd, check=True, capture_output=True, text=True, env=env, **kw)


def write_sqlite_source(path: Path, table: str, columns: list[tuple[str, str]], rows: list[tuple]):
    """OGR-SQLite source: WKT text geometry plus typed columns (decltypes are
    what GDAL maps to OGR field types/subtypes)."""
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE geometry_columns (f_table_name TEXT, f_geometry_column TEXT, "
                "geometry_type INTEGER, coord_dimension INTEGER, srid INTEGER, geometry_format TEXT)")
    con.execute("INSERT INTO geometry_columns VALUES (?, 'geom', 0, 2, NULL, 'WKT')", (table,))
    decl = ", ".join(f'"{n}" {t}' for n, t in columns)
    con.execute(f'CREATE TABLE "{table}" (ogc_fid INTEGER PRIMARY KEY, geom TEXT, {decl})')
    marks = ", ".join("?" for _ in range(len(columns) + 2))
    con.executemany(f'INSERT INTO "{table}" VALUES ({marks})',
                    [(i + 1, *row) for i, row in enumerate(rows)])
    con.commit()
    con.close()


def ogr2ogr_fgb(dst: Path, src: Path, layer: str, nlt: str, *, index: bool, srs: str | None, extra=()):
    cmd = ["ogr2ogr", "-f", "FlatGeobuf", str(dst), str(src), layer, "-nln", dst.stem,
           "-nlt", nlt, "-a_srs", srs or "NULL", "-lco", f"SPATIAL_INDEX={'YES' if index else 'NO'}", *extra]
    run(cmd)


def wkt_num(v: float) -> str:
    return repr(float(v))


def ring_wkt(pts) -> str:
    return "(" + ",".join(" ".join(wkt_num(v) for v in p) for p in pts) + ")"


def box_ring(x0, y0, x1, y1, clockwise=False):
    ring = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    return ring[::-1] if clockwise else ring


def polygon_wkt(rings) -> str:
    return "(" + ",".join(ring_wkt(r) for r in rings) + ")"


def point_rows(rng: random.Random) -> list[tuple]:
    names = ["", "Zürich", "東京", "São Paulo", "Ålesund", "Kraków", "naïve café"]
    rows = []
    for i in range(200):
        cx, cy = i % 20, i // 20
        x = round(cx * 5.0 + 0.25 + rng.random() * 4.5, 4)
        y = round(cy * 10.0 + 0.5 + rng.random() * 9.0, 4)
        vals = {
            "id": i,
            "name": names[i % len(names)] if i % 3 else f"pt-{i:03d}",
            "value": round((rng.random() - 0.5) * 2000.0, 6),
            "big": (1 if i % 2 else -1) * ((1 << 40) + int(rng.random() * (1 << 50))),
            "flag": 1 if rng.random() < 0.5 else 0,
            "small": int(rng.random() * 65536) - 32768,
            "ratio": round(rng.random() * 4 - 2, 3),
            "stamp": "2024-%02d-%02dT%02d:%02d:%02d%s" % (
                1 + i % 12, 1 + i % 28, i % 24, (i * 7) % 60, (i * 13) % 60,
                ["Z", "", ".250Z", "+02:00"][i % 4]),
            "blob": bytes(int(rng.random() * 256) for _ in range(i % 6)),
            "meta": json.dumps({"i": i, "tags": ["a", "ü"][: i % 3]}, ensure_ascii=False,
                               separators=(",", ":")) if i % 5 else "[]",
        }
        # a few explicit extremes
        if i == 3:
            vals["big"] = (1 << 53) + 1
        if i == 4:
            vals["big"] = -(1 << 63)
        if i == 5:
            vals["big"] = (1 << 63) - 1
        if i == 6:
            vals["small"] = -32768
        if i == 7:
            vals["small"] = 32767
        # ~10% nulls per attribute, on rows that vary per attribute
        for k, key in enumerate(vals):
            if (i * 7 + k * 13) % 10 == 3:
                vals[key] = None
        rows.append((f"POINT ({wkt_num(x)} {wkt_num(y)})", *vals.values()))
    return rows


POINT_COLUMNS = [("id", "INTEGER"), ("name", "VARCHAR"), ("value", "FLOAT"), ("big", "BIGINT"),
                 ("flag", "INTEGER_BOOLEAN"), ("small", "INTEGER_INT16"), ("ratio", "FLOAT_FLOAT32"),
                 ("stamp", "TIMESTAMP"), ("blob", "BLOB"), ("meta", "VARCHAR")]


def patch_column_type(path: Path, column: str, old: int, new: int):
    """Rewrite the one ``type`` byte of a header Column table in place."""
    data = bytearray(path.read_bytes())
    header_size = struct.unpack_from("<I", data, 8)[0]
    header = root_table(bytes(data[12:12 + header_size]))
    for col in header.tables(7):
        if col.string(0) == column:
            at = 12 + col.pos + col.field_offset(1)
            if not col.field_offset(1) or data[at] != old:
                raise FbError(f"column {column} type is not {old}")
            data[at] = new
            path.write_bytes(bytes(data))
            return
    raise FbError(f"no column {column}")


MULTIPOLYGON_ROWS = [
    # two polygons, each with one hole
    "MULTIPOLYGON (" + polygon_wkt([box_ring(0, 0, 10, 10), box_ring(2, 2, 4, 4, True)]) + ","
    + polygon_wkt([box_ring(20, 0, 30, 10), box_ring(24, 4, 26, 6, True)]) + ")",
    # first polygon two holes, second none
    "MULTIPOLYGON (" + polygon_wkt([box_ring(40, 40, 60, 50), box_ring(42, 42, 45, 45, True),
                                    box_ring(50, 42, 55, 48, True)]) + ","
    + polygon_wkt([box_ring(62, 40, 70, 50)]) + ")",
    # a single polygon with a hole
    "MULTIPOLYGON (" + polygon_wkt([box_ring(-50, -50, -30, -30), box_ring(-45, -45, -35, -35, True)]) + ")",
    # a plain one-ring multipolygon (triangle)
    "MULTIPOLYGON (((100 100,120 100,110 115,100 100)))",
    # three polygons, holes only in the middle one
    "MULTIPOLYGON (" + polygon_wkt([box_ring(-100, 50, -90, 60)]) + ","
    + polygon_wkt([box_ring(-80, 50, -60, 70), box_ring(-78, 52, -72, 58, True),
                   box_ring(-70, 60, -65, 68, True)]) + ","
    + polygon_wkt([box_ring(-55, 50, -50, 55)]) + ")",
    # irregular shapes with non-integer coordinates, spread for bbox tests
    "MULTIPOLYGON (((150.5 -20.25,170.125 -20.25,165.75 -5.5,150.5 -20.25)),"
    "((172.0 -30.0,179.5 -30.0,179.5 -22.0,172.0 -22.0,172.0 -30.0),(174 -28,176 -28,175 -24,174 -28)))",
    "MULTIPOLYGON (((-170 -80,-150 -80,-150 -70,-170 -70,-170 -80)))",
    "MULTIPOLYGON (" + polygon_wkt([box_ring(10, 60, 30, 80), box_ring(12, 62, 28, 78, True)]) + ")",
    "MULTIPOLYGON (((0.001 0.001,0.002 0.001,0.002 0.002,0.001 0.001)),((85 -10,95 -10,90 -1,85 -10)))",
    "MULTIPOLYGON (" + polygon_wkt([box_ring(-10, -89, 10, -85)]) + ","
    + polygon_wkt([box_ring(-10, 85, 10, 89), box_ring(-5, 86, 5, 88, True)]) + ")",
]


POLYGON_Z_ROWS = [
    "POLYGON Z ((0 0 1,10 0 2,10 10 3,0 10 4,0 0 1),(2 2 5,2 4 5.5,4 4 6,4 2 6.5,2 2 5))",
    "POLYGON Z ((20 20 -1,30 20 -1,25 30 -2,20 20 -1))",
    "POLYGON Z ((-40 -40 0.125,-20 -40 0.25,-20 -20 0.5,-40 -20 1,-40 -40 0.125),"
    "(-38 -38 9,-36 -38 9,-36 -36 9,-38 -36 9,-38 -38 9),(-30 -30 7,-25 -30 7,-25 -25 7,-30 -30 7))",
    "POLYGON Z ((100.5 0.5 1000,101.5 0.5 1001,101.5 1.5 1002,100.5 1.5 1003,100.5 0.5 1000))",
    "POLYGON Z ((50 -60 0,70 -60 0,70 -50 0,50 -50 0,50 -60 0),(55 -58 3,65 -58 3,60 -52 3,55 -58 3))",
    "POLYGON Z ((-120 45 12.5,-110 45 13.5,-115 52 14.5,-120 45 12.5))",
]

LINE_ZM_ROWS = [
    "LINESTRING ZM (0 0 0 0,1 1 1 10,2 0 2 20)",
    "LINESTRING ZM (10.5 -3.25 100 0.5,11.5 -2.25 101 1.5)",
    "LINESTRING ZM (-50 -50 -5 -1,-40 -45 -4 -2,-30 -50 -3 -3,-20 -45 -2 -4,-10 -50 -1 -5)",
    "LINESTRING ZM (100 100 0 0,100 100 1 1)",
    "LINESTRING ZM (5 5 0.1 1000000,6 7 0.2 2000000,8 9 0.3 3000000)",
    "LINESTRING ZM (-179.5 -89.5 1 2,179.5 89.5 3 4)",
    "LINESTRING ZM (0.125 0.25 0.375 0.5,0.625 0.75 0.875 1)",
    "LINESTRING ZM EMPTY",
]

MULTILINE_M_ROWS = [
    "MULTILINESTRING M ((0 0 1,1 1 2),(2 2 3,3 3 4,4 2 5))",
    "MULTILINESTRING M ((10 10 0,20 10 0.5))",
    "MULTILINESTRING M ((-5 -5 10,-4 -6 11),(-3 -5 12,-2 -6 13),(-1 -5 14,0 -6 15))",
    "MULTILINESTRING M ((50 50 -1,60 55 -2,70 50 -3))",
    "MULTILINESTRING M ((-100 20 0,-90 30 1),(-80 20 2,-70 30 3))",
    "MULTILINESTRING M ((33.25 -12.5 7,34.75 -11 8,36 -12.5 9),(40 -10 10,41 -9 11))",
]

MULTIPOINT_Z_ROWS = [
    "MULTIPOINT Z ((0 0 0),(1 1 1),(2 2 2))",
    "MULTIPOINT Z ((10 -10 5.5))",
    "MULTIPOINT Z ((-20 30 1),(-25 35 2))",
    "MULTIPOINT Z ((100 100 -100),(101 99 -101),(102 98 -102),(103 97 -103))",
    "MULTIPOINT Z ((45.5 -45.5 0.001),(46.5 -44.5 0.002))",
    "MULTIPOINT Z ((-150 -60 1000),(150 60 2000))",
]

MIXED_REGION_ROWS = [
    "LINESTRING (0 0,10 5,20 0)",
    "POLYGON " + polygon_wkt([box_ring(30, 30, 50, 50), box_ring(35, 35, 40, 40, True)]),
    "MULTIPOLYGON (" + polygon_wkt([box_ring(-60, -60, -40, -40), box_ring(-55, -55, -50, -50, True)]) + ","
    + polygon_wkt([box_ring(-30, -60, -20, -50)]) + ")",
    "MULTILINESTRING ((100 0,110 10),(120 0,130 10,140 0))",
    "POLYGON ((-10 60,0 60,-5 70,-10 60))",
    "LINESTRING (-100 -100,-90 -80)",
    "MULTIPOLYGON (" + polygon_wkt([box_ring(60, -30, 80, -10), box_ring(62, -28, 66, -24, True),
                                    box_ring(70, -20, 75, -12, True)]) + ")",
    "MULTILINESTRING ((5 80,15 85))",
]

MIXED_POINT_REGION_ROWS = [
    "POINT (1 2)",
    "POLYGON " + polygon_wkt([box_ring(0, 0, 10, 10), box_ring(2, 2, 3, 3, True)]),
    "POINT (-5.5 7.25)",
    "POLYGON ((20 20,30 20,25 28,20 20))",
]


def generate_gdal_files(out: Path, work: Path):
    src = work / "points_src.sqlite"
    write_sqlite_source(src, "pts", POINT_COLUMNS, point_rows(random.Random(20260930)))
    for name, index in (("points.fgb", True), ("points_noindex.fgb", False)):
        ogr2ogr_fgb(out / name, src, "pts", "POINT", index=index, srs=None)
        patch_column_type(out / name, "meta", STRING, JSON)

    def simple(name, rows, nlt, *, index, srs=None):
        src = work / f"{Path(name).stem}_src.sqlite"
        write_sqlite_source(src, "src", [("id", "INTEGER")],
                            [(wkt, i + 1) for i, wkt in enumerate(rows)])
        ogr2ogr_fgb(out / name, src, "src", nlt, index=index, srs=srs)

    simple("multipolygons.fgb", MULTIPOLYGON_ROWS, "MULTIPOLYGON", index=True, srs="EPSG:4326")
    simple("multipolygons_noindex.fgb", MULTIPOLYGON_ROWS + [None, "MULTIPOLYGON EMPTY"],
           "MULTIPOLYGON", index=False, srs="EPSG:4326")
    simple("polygons_z.fgb", POLYGON_Z_ROWS, "POLYGONZ", index=True)
    simple("lines_zm.fgb", LINE_ZM_ROWS, "LINESTRINGZM", index=False)
    simple("multilines_m.fgb", MULTILINE_M_ROWS, "MULTILINESTRINGM", index=True)
    simple("multipoints_z.fgb", MULTIPOINT_Z_ROWS, "MULTIPOINTZ", index=True)
    simple("mixed_regions.fgb", MIXED_REGION_ROWS, "GEOMETRY", index=True)
    simple("mixed_point_region.fgb", MIXED_POINT_REGION_ROWS, "GEOMETRY", index=False)
    simple("crs_3857.fgb", ["POINT (0 0)", "POINT (-20037508.342789244 20037508.342789244)",
                            "POINT (1113194.9079327357 6446275.841017158)",
                            "POINT (-8238310.235647004 4970071.579142427)", "POINT (15.5 -2.25)"],
           "POINT", index=True, srs="EPSG:3857")

    rng = random.Random(50 * 50)
    grid = []
    for j in range(50):
        for i in range(50):
            x = round(10.0 + i * 20.0 + (rng.random() - 0.5) * 4.0, 5)
            y = round(10.0 + j * 20.0 + (rng.random() - 0.5) * 4.0, 5)
            grid.append(f"POINT ({wkt_num(x)} {wkt_num(y)})")
    src = work / "grid_src.sqlite"
    write_sqlite_source(src, "src", [("id", "INTEGER")], [(w, i) for i, w in enumerate(grid)])
    ogr2ogr_fgb(out / "grid_indexed.fgb", src, "src", "POINT", index=True, srs=None)


# --------------------------------------------------------------------------
# Corrupt fixtures
# --------------------------------------------------------------------------


def generate_corrupt(out: Path) -> dict:
    base = (out / "points_noindex.fgb").read_bytes()
    parsed = read_fgb(base)
    data_start, offsets = parsed["data_start"], parsed["offsets"]
    descriptions = {}

    def feature_root(k):
        start = data_start + offsets[k]
        size = struct.unpack_from("<I", base, start)[0]
        buf = base[start + 4:start + 4 + size]
        return start + 4, size, buf, root_table(buf)

    # xy length
    k = 5
    fstart, _, buf, root = feature_root(k)
    g = root.table(0)
    xy_start, _ = g.vector(1, 8)
    at = fstart + xy_start - 4
    mutated = bytearray(base)
    struct.pack_into("<I", mutated, at, 0x7FFFFFFF)
    (out / "corrupt_xy_length.fgb").write_bytes(mutated)
    descriptions["corrupt_xy_length.fgb"] = (
        f"copy of points_noindex.fgb; feature {k} (file offset {fstart - 4}) Geometry.xy vector "
        f"length uint32 at file offset {at} set to 0x7fffffff")

    # vtable soffset
    k = 7
    fstart, size, buf, root = feature_root(k)
    at = fstart + root.pos
    soffset = root.pos - (size + 64)  # vtable = table - soffset = size + 64, past the buffer end
    mutated = bytearray(base)
    struct.pack_into("<i", mutated, at, soffset)
    (out / "corrupt_vtable.fgb").write_bytes(mutated)
    descriptions["corrupt_vtable.fgb"] = (
        f"copy of points_noindex.fgb; feature {k} (size {size}, FlatBuffer at file offset {fstart}) "
        f"root table soffset int32 at file offset {at} set to {soffset}, placing the vtable at "
        f"offset {size + 64} of the {size}-byte FlatBuffer (offsets counted from the byte after "
        f"the size prefix), beyond the feature")

    # last feature size prefix
    at = data_start + offsets[-1]
    remaining = len(base) - at - 4
    mutated = bytearray(base)
    struct.pack_into("<I", mutated, at, remaining + 1000)
    (out / "corrupt_feature_size.fgb").write_bytes(mutated)
    descriptions["corrupt_feature_size.fgb"] = (
        f"copy of points_noindex.fgb; last feature's size prefix uint32 at file offset {at} set to "
        f"{remaining + 1000} (only {remaining} bytes follow)")

    # header size
    mutated = bytearray(base)
    struct.pack_into("<I", mutated, 8, len(base) + 1)
    (out / "corrupt_header.fgb").write_bytes(mutated)
    descriptions["corrupt_header.fgb"] = (
        f"copy of points_noindex.fgb; header size uint32 at file offset 8 set to {len(base) + 1} "
        f"(file is {len(base)} bytes)")

    # truncated index
    indexed = (out / "points.fgb").read_bytes()
    header = parse_header(indexed)
    index_start = 12 + header["header_size"]
    index_bytes = packed_rtree_num_nodes(header["features_count"], header["index_node_size"]) * NODE_ITEM_SIZE
    cut = index_start + index_bytes // 2
    (out / "truncated.fgb").write_bytes(indexed[:cut])
    descriptions["truncated.fgb"] = (
        f"points.fgb truncated to {cut} bytes: the packed R-tree spans file bytes "
        f"[{index_start}, {index_start + index_bytes}) and the file ends in its middle")
    return descriptions


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------


def generate(out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    for name in FIXTURE_ORDER + CORRUPT_ORDER:
        (out / name).unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(prefix="fgb-fixtures-") as tmp:
        generate_gdal_files(out, Path(tmp))
    (out / "all_types.fgb").write_bytes(write_all_types())
    fixtures, notes = {}, {}
    for name in FIXTURE_ORDER:
        result = read_fgb((out / name).read_bytes())
        fixtures[name] = oracle_entry(result)
        notes[name] = result
    corrupt = generate_corrupt(out)
    expected = {
        "format": "flatgeobuf fixture oracle; generated by generate.py",
        "fixtures": fixtures,
        "corrupt": {name: corrupt[name] for name in CORRUPT_ORDER},
    }
    (out / "expected.json").write_text(dump_expected(expected), encoding="utf-8")
    return notes


def dump_expected(expected: dict) -> str:
    """Stable JSON with one feature per line (keeps the file small and diffable)."""
    def enc(obj):
        return json.dumps(obj, ensure_ascii=False, allow_nan=False)
    lines = ["{", f' "format": {enc(expected["format"])},', ' "fixtures": {']
    names = list(expected["fixtures"])
    for n, name in enumerate(names):
        entry = expected["fixtures"][name]
        lines.append(f"  {enc(name)}: {{")
        lines.append(f'   "header": {enc(entry["header"])},')
        lines.append('   "features": [')
        feats = entry["features"]
        lines += [f"    {enc(f)}{',' if i + 1 < len(feats) else ''}" for i, f in enumerate(feats)]
        lines.append("   ]")
        lines.append("  }" + ("," if n + 1 < len(names) else ""))
    lines.append(" },")
    lines.append(f' "corrupt": {json.dumps(expected["corrupt"], indent=2, ensure_ascii=False)}')
    lines.append("}")
    text = "\n".join(lines) + "\n"
    assert json.loads(text) == expected
    return text


def check(argv_out: Path) -> int:
    with tempfile.TemporaryDirectory(prefix="fgb-check-") as tmp:
        tmp_out = Path(tmp)
        generate(tmp_out)
        failures = 0
        for name in FIXTURE_ORDER + CORRUPT_ORDER + ["expected.json"]:
            same = filecmp.cmp(tmp_out / name, argv_out / name, shallow=False)
            if name in NONDETERMINISTIC:
                print(f"skip  {name} (GDAL output not deterministic)")
            elif same:
                print(f"ok    {name}")
            else:
                print(f"DIFF  {name}")
                failures += 1
    return 1 if failures else 0


# --------------------------------------------------------------------------
# GDAL cross-check
# --------------------------------------------------------------------------

GEOM_WORDS = tuple(GEOMETRY_NAMES.values())
DATETIME_RE = re.compile(
    r"^(\d{4})[-/](\d\d)[-/](\d\d)(?:[T ](\d\d):(\d\d)(?::(\d\d(?:\.\d+)?))?)?(Z|[+-]\d\d(?::?\d\d)?)?$")


def normalize_datetime(s: str):
    m = DATETIME_RE.match(s)
    if not m:
        raise ValueError(f"unparsed datetime {s!r}")
    y, mo, d, hh, mm, ss, tz = m.groups()
    tzmin = None
    if tz == "Z":
        tzmin = 0
    elif tz:
        sign = -1 if tz[0] == "-" else 1
        digits = tz[1:].replace(":", "")
        tzmin = sign * (int(digits[:2]) * 60 + int(digits[2:] or 0))
    return (int(y), int(mo), int(d), int(hh or 0), int(mm or 0), round(float(ss or 0), 3), tzmin)


def wkt_numbers(wkt: str) -> list[float]:
    return [float(t) for t in re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|nan|inf", wkt)]


def wkt_shape(wkt: str) -> str:
    return re.sub(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", "#", wkt).replace(" ", "")


def close(a: float, b: float) -> bool:
    return a == b or abs(a - b) <= 1e-12 * max(abs(a), abs(b))


def gdal_text_features(path: Path, columns: list[dict]) -> list[dict]:
    """Parse ``ogrinfo -al`` text output: geometry WKT and binary fields."""
    proc = subprocess.run(["ogrinfo", "-al", "-nomd", "-noextent", str(path)], capture_output=True,
                          text=True, env=dict(os.environ, LC_ALL="C"))
    feats, cur = [], None
    names = [c["name"] for c in columns]
    for line in proc.stdout.splitlines():
        if line.startswith("OGRFeature("):
            cur = {"wkt": None, "fields": {}}
            feats.append(cur)
            continue
        if cur is None or not line.startswith("  "):
            continue
        body = line[2:]
        for name in names:
            if body.startswith(f"{name} (") and ") = " in body:
                cur["fields"][name] = body.split(") = ", 1)[1]
                break
        else:
            if body.startswith(GEOM_WORDS):
                cur["wkt"] = body
    return feats


def gdal_json_features(path: Path) -> list[dict]:
    proc = subprocess.run(["ogrinfo", "-json", "-features", str(path)], capture_output=True,
                          text=True, env=dict(os.environ, LC_ALL="C"))
    doc = json.loads(proc.stdout)
    return doc["layers"][0]["features"]


def compare_value(ctype: int, mine, gdal_json, gdal_text) -> str | None:
    """Return an error string, or None when GDAL agrees (or cannot represent)."""
    if mine is None:
        return None if gdal_json is None and gdal_text is None else f"expected null, GDAL {gdal_json!r}"
    if ctype == BINARY:
        return None if gdal_text is not None and gdal_text.lower() == mine else f"{mine} vs {gdal_text!r}"
    if gdal_json is None:
        return f"GDAL null for {mine!r}"
    if ctype == BOOL:
        return None if bool(gdal_json) == mine else f"{mine} vs {gdal_json}"
    if ctype == ULONG:
        return None if float(int(mine)) == float(gdal_json) else f"{mine} vs {gdal_json}"
    if ctype in (FLOAT, DOUBLE):
        return None if float(gdal_json) == mine else f"{mine!r} vs {gdal_json!r}"
    if ctype == DATETIME:
        return None if normalize_datetime(mine) == normalize_datetime(gdal_json) else f"{mine} vs {gdal_json}"
    if ctype in (STRING, JSON):
        return None if gdal_json == mine else f"{mine!r} vs {gdal_json!r}"
    return None if int(gdal_json) == mine else f"{mine} vs {gdal_json}"


def check_gdal(out: Path) -> int:
    expected = json.loads((out / "expected.json").read_text(encoding="utf-8"))
    failures = 0
    for name in FIXTURE_ORDER:
        entry = expected["fixtures"][name]
        columns = entry["header"]["columns"]
        ctypes = {c["name"]: c["type"] for c in columns}
        text = gdal_text_features(out / name, columns)
        js = gdal_json_features(out / name)
        mine = entry["features"]
        readable = GDAL_READABLE_PREFIX.get(name, len(mine))
        errors = []
        if len(text) != readable or len(js) != readable:
            errors.append(f"GDAL returned {len(text)}/{len(js)} features, expected {readable}")
        lossy = []
        for i, (m, t, j) in enumerate(zip(mine, text, js)):
            if m["wkt"] is None:
                if t["wkt"] is not None:
                    errors.append(f"feature {i}: expected null geometry, GDAL {t['wkt']}")
            elif t["wkt"] is None:
                errors.append(f"feature {i}: GDAL null geometry, expected {m['wkt']}")
            else:
                a, b = wkt_numbers(m["wkt"]), wkt_numbers(t["wkt"])
                if wkt_shape(m["wkt"]) != wkt_shape(t["wkt"]) or len(a) != len(b) or \
                        not all(close(x, y) for x, y in zip(a, b)):
                    errors.append(f"feature {i}: WKT {m['wkt']} vs GDAL {t['wkt']}")
            props = j.get("properties") or {}
            for col, value in m["properties"].items():
                err = compare_value(ctypes[col], value, props.get(col), t["fields"].get(col))
                known = GDAL_UNREPRESENTABLE.get((name, i, col))
                if ctypes[col] == ULONG and value is not None and int(float(int(value))) != int(value):
                    # compared as doubles above; flag the precision GDAL loses
                    known = f"ulong read as Real {props.get(col)!r}"
                if known is not None:
                    lossy.append(f"feature {i} {col}={value!r}: {known}")
                    if err is not None and (name, i, col) in GDAL_UNREPRESENTABLE:
                        continue
                if err is not None:
                    errors.append(f"feature {i} {col}: {err}")
        status = "ok  " if not errors else "FAIL"
        suffix = f" (GDAL stops after {readable} of {len(mine)} features)" if readable != len(mine) else ""
        print(f"{status} {name}: {min(len(mine), readable)} features compared{suffix}")
        for msg in lossy:
            print(f"     not representable by GDAL: {msg}")
        for msg in errors[:20]:
            print(f"     {msg}")
        failures += bool(errors)
    return 1 if failures else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--check", action="store_true", help="regenerate into a temp dir and compare bytes")
    parser.add_argument("--check-gdal", action="store_true", help="cross-check the oracle against GDAL")
    parser.add_argument("--out", type=Path, default=HERE, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if shutil.which("ogr2ogr") is None or shutil.which("ogrinfo") is None:
        print("ogr2ogr/ogrinfo not found", file=sys.stderr)
        return 2
    if args.check or args.check_gdal:
        rc = 0
        if args.check:
            rc |= check(args.out)
        if args.check_gdal:
            rc |= check_gdal(args.out)
        return rc
    generate(args.out)
    return 0



if __name__ == "__main__":
    sys.exit(main())
