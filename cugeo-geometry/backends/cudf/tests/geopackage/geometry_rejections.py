# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded geometry corruptions of an independently captured valid GeoPackage."""
import shutil
import sqlite3
import struct


def inputs(directory, source, expected):
    """Yield corruption files, complete oracle rows, rejected signed rowids and fatal codes."""
    baseline = directory / "rejected-baseline.gpkg"
    shutil.copyfile(source, baseline)
    with sqlite3.connect(baseline) as db:
        db.execute("delete from features where fid not in (1,4,7,10,13,19,37)")
        db.execute("update features set fid=-fid")
        db.commit()
        db.execute("vacuum")
        original = dict(db.execute("select fid,shape from features order by fid"))
    captured = expected(baseline)
    present = [fid for fid, shape in original.items() if shape and not shape[3] & 16]
    assert len(present) >= 2 and any(shape is None for shape in original.values())
    header = b"GP\0\x01" + struct.pack("<i", 4326)
    point = struct.pack("<BIdd", 1, 1, 1.25, -2.5)
    malformed = {
        "blob-empty": b"", "header-short": b"GP", "magic": b"XX" + header[2:] + point,
        "version": b"GP\x01" + header[3:] + point,
        "inner-short-line": header + struct.pack("<BIIdd", 1, 2, 1, 1.0, 2.0),
        "empty-flag": header[:3] + b"\x11" + header[4:] + point,
    }
    for name, shape in malformed.items():
        path = directory / ("rejected-" + name + ".gpkg")
        shutil.copyfile(baseline, path)
        with sqlite3.connect(path) as db:
            db.execute("update features set shape=? where fid=?", (shape, present[0]))
        rows = [list(row) for row in captured[0]]
        for row in rows:
            if int(row[0]) == present[0]: row[2] = "-"
        yield name, path, (rows, *captured[1:]), {present[0]}, None
    unsupported = {
        "collection": header + struct.pack("<BII", 1, 7, 0),
        "axes": header + struct.pack("<BIddd", 1, 1001, 1.0, 2.0, 3.0),
        "extended": header[:3] + b"\x21" + header[4:] + b"\x00" * 4,
    }
    for name, shape in unsupported.items():
        for reverse in (False, True):
            path = directory / f"rejected-{name}-{int(reverse)}.gpkg"
            shutil.copyfile(baseline, path)
            ids = present[:2][::-1] if reverse else present[:2]
            with sqlite3.connect(path) as db:
                db.execute("update features set shape=? where fid=?", (malformed["header-short"], ids[0]))
                db.execute("update features set shape=? where fid=?", (shape, ids[1]))
            yield name, path, captured, {ids[0]}, 25
    path = directory / "rejected-srid.gpkg"
    shutil.copyfile(baseline, path)
    with sqlite3.connect(path) as db:
        db.execute("update features set shape=? where fid=?", (header[:4] + struct.pack("<i", 9999) + point, present[0]))
    yield "source-srid", path, captured, set(), 23
