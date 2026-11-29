#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check collection binary geometry and reference facts offline.

Consumes wkb_emptiness_file_fixture's integrity-checked inputs and reference
records. Expected ordered trees come from source bytes through the independent
MakeValid decoder; reference serialization projections do not alter raw inputs.
EWKT and error-message text are retained, hash-checked diagnostics without semantic
text validation.
Owns no capture, decoder, source inventory or product capability.
"""
from __future__ import annotations

import json
import math
import struct

import wkb_emptiness_file_fixture as capture
from geometry_makevalid_oracle import decode

NAMES = ('Point', 'LineString', 'Polygon', 'MultiPoint', 'MultiLineString',
         'MultiPolygon', 'GeometryCollection')


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def empty(tree):
    family, _, _, value = tree
    if family == 1:
        return all(math.isnan(struct.unpack('>d', bytes.fromhex(v))[0]) for v in value[:2])
    return all(empty(child) for child in value) if family >= 4 else not value


def reference_tree(tree, srid, iso=False):
    family, axes, _, value = tree
    if family == 1 and empty(tree):
        value = ['7ff8000000000000'] * len(value)
    elif family >= 4:
        value = ([] if iso and empty(tree) else
                 [reference_tree(child, srid, iso) for child in value])
    return [family, axes, 0 if iso else srid, value]


def expected_bytes(tree, little=True, ewkb=True, root=True):
    """Render a model tree through the capture owner's source encoders."""
    family, axes, srid, value = tree
    dim = tuple(capture.DIMS)[axes]
    def coordinates(values):
        return [struct.unpack('>d', bytes.fromhex(v))[0] for v in values]
    if family == 1:
        data = capture.point(coordinates(value), dim, little, rest=[])
    elif family == 2:
        data = capture.line([coordinates(v) for v in value], dim, little)
    elif family == 3:
        data = capture.polygon([[coordinates(v) for v in ring] for ring in value], dim, little)
    else:
        data = capture.multi(family, [expected_bytes(child, little, ewkb, False)
                                      for child in value], dim, little)
    if not ewkb:
        return data
    order = '<' if little else '>'
    has_srid = root and srid != 0
    code = family | ((axes & 1) << 31) | ((axes >> 1) << 30) | (int(has_srid) << 29)
    return (struct.pack(order + 'BI', int(little), code)
            + (struct.pack(order + 'I', srid) if has_srid else b'') + data[5:])


def leaves(tree, path=()):
    if tree[0] < 4:
        return [{'path': list(path), 'ewkb': expected_bytes(tree).hex()}]
    return [leaf for index, child in enumerate(tree[3], 1)
            for leaf in leaves(child, (*path, index))]


def check():
    """Return every retained record after integrity and source-derived semantics agree."""
    records = json.loads((capture.FIXTURE / 'transport-records.json').read_bytes())
    for record in records:
        require(record.get('outcome') in ('rows', 'reference_error'), 'outcome tag missing or unknown')
    capture.check_capture()
    inputs = capture.transport_inputs()
    models = {}
    for name, (i, raw) in inputs.items():
        if name in capture.TRANSPORT_ERRORS or raw is None:
            continue
        if name == 'trailing-byte':
            require(raw[-1:] == b'\x00', 'source trailing suffix')
            raw = raw[:-1]
        models[i] = decode(raw.hex())
    for record in records:
        if record['name'] in capture.TRANSPORT_ERRORS:
            require(record['sqlstate'] == 'XX000', 'reference error SQLSTATE')
            continue
        for row in record['rows']:
            i = int(row[1])
            if row[3] == 't':
                require(all(value is None for value in row[4:]), 'NULL geometry semantics')
                continue
            tree = models[i]
            family, axes, srid, _ = tree
            for column, (ewkb, little) in enumerate(((True, True), (True, False),
                                                     (False, True), (False, False)), 9):
                wanted = reference_tree(tree, srid, iso=not ewkb)
                require(decode(row[column]) == wanted, f'{record["name"]}: column {column} semantic tree')
                require(row[column] == expected_bytes(wanted, little, ewkb).hex(),
                        f'{record["name"]}: column {column} reference encoding')
            is_empty = empty(tree)
            count = 0 if is_empty else len(tree[3]) if family >= 4 else 1
            facts = ['t' if is_empty else 'f', 'ST_' + NAMES[family - 1],
                     str(2 * (axes & 1) + (axes >> 1)), str(srid)]
            require(row[4:8] == facts and row[13] == str(count), 'source reference facts')
            wanted_dump = None if is_empty else leaves(reference_tree(tree, srid))
            require((None if row[14] is None else json.loads(row[14])) == wanted_dump, 'source dump leaves')
    return records


if __name__ == '__main__':
    print(f'PASS {len(check())} collection binary/fact records (offline; EWKT/error text hash-checked only)')
