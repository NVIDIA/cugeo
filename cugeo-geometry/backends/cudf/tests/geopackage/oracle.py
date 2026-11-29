# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GDAL-written GeoPackage fixtures and independent complete-row expectations.

Generation writes only to the caller's scratch directory. GDAL is oracle
infrastructure; production readers do not link it.
"""
import json
import math
import random
import sqlite3
import struct
import time
from pathlib import Path
from osgeo import gdal, ogr, osr

gdal.UseExceptions()
ogr.UseExceptions()

def generate(directory, count):
    directory.mkdir(parents=True, exist_ok=False)
    manifest = []
    for page in (512, 4096, 65536):
        for workload in ("mixed", "polygons"):
            path = directory / f"{workload}-{page}.gpkg"
            gdal.SetConfigOption("OGR_SQLITE_PRAGMA", f"page_size={page}")
            dataset = ogr.GetDriverByName("GPKG").CreateDataSource(str(path))
            srs = osr.SpatialReference()
            srs.ImportFromEPSG(4326 if workload == "mixed" else 3857)
            layer = dataset.CreateLayer("features", srs, ogr.wkbUnknown,
                                       ["GEOMETRY_NAME=shape", "SPATIAL_INDEX=NO"])
            for name, kind in (("integer", ogr.OFTInteger64), ("real", ogr.OFTReal),
                               ("text", ogr.OFTString), ("blob", ogr.OFTBinary)):
                layer.CreateField(ogr.FieldDefn(name, kind))
            rng = random.Random(173 if workload == "mixed" else 911)
            shapes = ["POINT (1.25 -2.5)", "LINESTRING (0 1, 2 3, 5 -7)",
                      "POLYGON ((0 0, 6 0, 6 6, 0 6, 0 0), (1 1, 1 2, 2 2, 2 1, 1 1))", "MULTIPOINT ((1 2), (3 4))",
                      "MULTILINESTRING ((0 1, 2 3), (4 5, 6 7))",
                      "MULTIPOLYGON (((0 0, 3 0, 3 4, 0 0)))",
                      "POINT EMPTY", "LINESTRING EMPTY", "POLYGON EMPTY",
                      "MULTIPOINT EMPTY", "MULTILINESTRING EMPTY", "MULTIPOLYGON EMPTY", None]
            layer.StartTransaction()
            for i in range(count):
                feature = ogr.Feature(layer.GetLayerDefn())
                feature.SetFID(1 + i * 3)
                if i % 7:
                    feature.SetField("integer", (-1 if i % 2 else 1) * (2 ** 40 + i))
                    feature.SetField("real", (i % 5) * 0.25)
                    feature.SetField("text", "" if i % 9 == 0 else "duplicate" if i % 3 else "é中" * (40000 if i % 17 == 0 else 2))
                    feature.SetFieldBinaryFromHexString("blob", (b"" if i % 9 == 0 else b"\x00\xff\x20" * (30000 if i % 19 == 0 else 1)).hex())
                wkt = shapes[i % len(shapes)]
                if workload == "polygons":
                    x, y = rng.uniform(-1000, 1000), rng.uniform(-1000, 1000)
                    wkt = f"POLYGON (({x} {y}, {x+1.25} {y}, {x+1.25} {y+3.5}, {x} {y}))"
                    if i % 11 == 0:
                        wkt = "POLYGON EMPTY"
                if i % 23 == 0:
                    coordinates = ",".join(f"{j / 8} {math.sin(j / 17)}" for j in range(10000))
                    wkt = f"LINESTRING ({coordinates})"
                if wkt is not None:
                    feature.SetGeometry(ogr.CreateGeometryFromWkt(wkt))
                if workload == "mixed" and i == 26:
                    feature.SetField("integer", -(2 ** 40 + 13))
                    feature.SetField("real", 0.75)
                    feature.SetField("text", "duplicate")
                    feature.SetFieldBinaryFromHexString("blob", "00ff20")
                layer.CreateFeature(feature)
                feature = None
            layer.CommitTransaction()
            dataset = None
            gdal.SetConfigOption("OGR_SQLITE_PRAGMA", None)
            with sqlite3.connect(path) as connection:
                actual = connection.execute("pragma page_size").fetchone()[0]
                assert actual == page, (actual, page)
                pages = connection.execute("select pageno,pagetype from dbstat where name='features' order by pageno").fetchall()
                leaves = [n for n, kind in pages if kind == "leaf"]
                overflow = [n for n, kind in pages if kind == "overflow"]
                assert leaves and overflow
                assert len(leaves) < 2 or any(b != a + 1 for a, b in zip(leaves, leaves[1:])), leaves
            manifest.append({"path": path.name, "rows": count, "page_size": page,
                             "leaf_pages": len(leaves), "overflow_pages": len(overflow)})
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"generated": manifest, "gdal": gdal.VersionInfo("--version"), "sqlite": sqlite3.sqlite_version}))

def expected(path, layer_name="features"):
    start = time.perf_counter()
    dataset = ogr.Open(str(path), 0)
    if dataset is None:
        raise RuntimeError(f"GDAL cannot open {path}")
    layer = dataset.GetLayerByName(layer_name)
    definition = layer.GetLayerDefn()
    with sqlite3.connect(path) as metadata:
        escaped = layer_name.replace('"', '""')
        columns = [row[1] for row in metadata.execute(f'pragma table_info("{escaped}")')]
    bindings = []
    fid_column, geometry_column = layer.GetFIDColumn(), layer.GetGeometryColumn()
    for name in columns:
        if name == fid_column:
            bindings.append(("fid", -1))
        elif name == geometry_column:
            bindings.append(("geometry", -1))
        else:
            index = definition.GetFieldIndex(name)
            bindings.append((definition.GetFieldDefn(index).GetType(), index))
    raw_rows = []
    for feature in layer:
        fid = feature.GetFID()
        values = []
        for kind, index in bindings:
            if kind == "fid":
                values.append(("i", fid))
            elif kind == "geometry":
                geometry = feature.GetGeometryRef()
                values.append(("g", None if geometry is None else bytes(geometry.ExportToIsoWkb(ogr.wkbNDR))))
            elif not feature.IsFieldSetAndNotNull(index):
                values.append(("-", None))
            elif kind in (ogr.OFTInteger, ogr.OFTInteger64):
                values.append(("i", feature.GetFieldAsInteger64(index)))
            elif kind == ogr.OFTReal:
                values.append(("r", feature.GetFieldAsDouble(index)))
            elif kind == ogr.OFTString:
                values.append(("t", feature.GetFieldAsString(index)))
            elif kind == ogr.OFTBinary:
                values.append(("b", bytes(feature.GetFieldAsBinary(index))))
            else:
                raise AssertionError(f"unhandled GDAL oracle field type {kind}")
        raw_rows.append((fid, values))
    reference = layer.GetSpatialRef()
    srid = int(reference.GetAuthorityCode(None) or 0) if reference else 0
    with sqlite3.connect(path) as metadata:
        local = metadata.execute("select srs_id from gpkg_geometry_columns where table_name=?", (layer_name,)).fetchone()[0]
        source_wkt = metadata.execute("select definition from gpkg_spatial_ref_sys where srs_id=?", (local,)).fetchone()[0]
    read_ms = (time.perf_counter() - start) * 1000
    formatting = time.perf_counter()
    rows = []
    for fid, values in raw_rows:
        row = [str(fid)]
        for kind, value in values:
            if value is None:
                row.append("-")
            elif kind == "i":
                row.append("i" + str(value))
            elif kind == "r":
                row.append("r" + struct.pack("<d", value).hex())
            elif kind == "t":
                row.append("t" + value.encode().hex())
            else:
                row.append(kind + value.hex())
        rows.append(row)
    materialized = "\n".join("R " + " ".join(row) for row in rows)
    assert materialized and rows, "GDAL compared no rows"
    format_ms = (time.perf_counter() - formatting) * 1000
    metrics = {"read_ms": read_ms, "format_ms": format_ms, "total_ms": (time.perf_counter() - start) * 1000}
    return rows, srid, source_wkt, metrics

def geometry_equal(actual, wanted):
    if actual == wanted:
        return True
    if not actual.startswith("g") or not wanted.startswith("g"):
        return False
    a = ogr.CreateGeometryFromWkb(bytes.fromhex(actual[1:]))
    b = ogr.CreateGeometryFromWkb(bytes.fromhex(wanted[1:]))
    # EMPTY NaN encodings need not share a payload or sign bit. Every copied
    # nonempty coordinate, part order and geometry family stays exact.
    return (a.GetGeometryType() == b.GetGeometryType() and a.IsEmpty() and b.IsEmpty())

def compare(actual, wanted):
    assert len(actual) == len(wanted) and wanted, (len(actual), len(wanted))
    for a, b in zip(actual, wanted):
        assert len(a) == len(b), (a[0], len(a), len(b))
        for column, (got, target) in enumerate(zip(a, b)):
            if column == 2:
                assert geometry_equal(got, target), (a[0], column, got[:100], target[:100])
            else:
                assert got == target, (a[0], column, got[:100], target[:100])

def varint(raw, at):
    value = 0
    for i in range(9):
        byte = raw[at]
        at += 1
        if i == 8:
            return (value << 8) | byte, at
        value = (value << 7) | (byte & 127)
        if byte < 128:
            return value, at
    raise AssertionError("invalid fixture varint")

def shared_overflow(path):
    gdal.SetConfigOption("OGR_SQLITE_PRAGMA", "page_size=512")
    try:
        dataset = ogr.GetDriverByName("GPKG").CreateDataSource(str(path))
        srs = osr.SpatialReference()
        srs.ImportFromEPSG(4326)
        layer = dataset.CreateLayer("features", srs, ogr.wkbUnknown, ["GEOMETRY_NAME=shape", "SPATIAL_INDEX=NO"])
        layer.CreateField(ogr.FieldDefn("text", ogr.OFTString))
        for fid in (1, 2):
            feature = ogr.Feature(layer.GetLayerDefn())
            feature.SetFID(fid)
            feature.SetField("text", "shared overflow" * 200)
            feature.SetGeometry(ogr.CreateGeometryFromWkt("POINT (1 2)"))
            layer.CreateFeature(feature)
        feature = None
        dataset = None
    finally:
        gdal.SetConfigOption("OGR_SQLITE_PRAGMA", None)
    with sqlite3.connect(path) as source:
        pages = source.execute("select path,pageno,pagetype from dbstat where name='features'").fetchall()
        payloads = source.execute("select shape,text from features order by fid").fetchall()
        assert len(payloads) == 2 and payloads[0] == payloads[1]
    chains = sorted((name, page) for name, page, kind in pages if kind == "overflow" and name.endswith("+000000"))
    assert len(chains) == 2
    parent = chains[1][0].rsplit("/", 1)[0] + "/"
    leaf, = [page for name, page, kind in pages if name == parent and kind == "leaf"]
    raw = bytearray(path.read_bytes())
    start = (leaf - 1) * 512
    pointer = chains[1][1].to_bytes(4, "big")
    assert raw[start:start+512].count(pointer) == 1
    at = raw.index(pointer, start, start + 512)
    raw[at:at+4] = chains[0][1].to_bytes(4, "big")
    return raw

def overlapping_cells(path):
    """Write a leaf whose rowid 2 cell lies inside rowid 1's blob: rowids ordered, each cell in bounds and valid."""
    dataset = ogr.GetDriverByName("GPKG").CreateDataSource(str(path))
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(4326)
    layer = dataset.CreateLayer("features", srs, ogr.wkbUnknown, ["GEOMETRY_NAME=shape", "SPATIAL_INDEX=NO"])
    layer.CreateField(ogr.FieldDefn("text", ogr.OFTString))
    layer.CreateField(ogr.FieldDefn("blob", ogr.OFTBinary))
    for fid in (1, 2):
        feature = ogr.Feature(layer.GetLayerDefn())
        feature.SetFID(fid)
        feature.SetField("text", f"row {fid}")
        feature.SetFieldBinaryFromHexString("blob", "00ff20")
        feature.SetGeometry(ogr.CreateGeometryFromWkt("POINT (1 2)"))
        layer.CreateFeature(feature)
    feature = None
    dataset = None
    with sqlite3.connect(path) as connection:
        root = connection.execute("select rootpage from sqlite_master where name='features'").fetchone()[0]
        size = connection.execute("pragma page_size").fetchone()[0]
    def cells(raw):
        start = (root - 1) * size
        assert raw[start] == 13 and int.from_bytes(raw[start+3:start+5], "big") == 2
        extents = []
        for i in range(2):
            at = start + int.from_bytes(raw[start+8+2*i:start+10+2*i], "big")
            payload, end = varint(raw, at)
            _, end = varint(raw, end)
            extents.append((at, end + payload))
        return start, extents
    raw = path.read_bytes()
    _, (_, (at, end)) = cells(raw)
    inner = raw[at:end]
    with sqlite3.connect(path) as connection:
        connection.execute("update features set blob=? where fid=1", (inner,))
    raw = bytearray(path.read_bytes())
    start, ((first, first_end), _) = cells(raw)
    raw[start+10:start+12] = (raw.index(inner, first, first_end) - start).to_bytes(2, "big")
    path.write_bytes(raw)
    with sqlite3.connect(path) as connection:
        assert connection.execute("pragma integrity_check").fetchone()[0] != "ok"

def invalid_files(directory):
    source = directory / "mixed-512.gpkg"
    with sqlite3.connect(source) as connection:
        leaves = [row[0] for row in connection.execute("select pageno from dbstat where name='features' and pagetype='leaf' order by pageno")]
        overflows = [row[0] for row in connection.execute("select pageno from dbstat where name='features' and pagetype='overflow'")]
        blob = connection.execute("select shape from features where length(shape)=29 and hex(substr(shape,4,1))='01' limit 1").fetchone()[0]
        enveloped = connection.execute("select shape from features where length(shape) between 45 and 200 and hex(substr(shape,4,1))='03' limit 1").fetchone()[0]
        assert connection.execute("select integer from features order by fid limit 1").fetchone()[0] is None
    raw = source.read_bytes()
    geometry = raw.index(blob)
    envelope_geometry = raw.index(enveloped)
    first_overflow = next(page for page in overflows if int.from_bytes(raw[(page-1)*512:(page-1)*512+4], "big"))
    last_overflow = next(page for page in overflows if not int.from_bytes(raw[(page-1)*512:(page-1)*512+4], "big"))
    at = (leaves[0]-1)*512 + int.from_bytes(raw[(leaves[0]-1)*512+8:(leaves[0]-1)*512+10], "big")
    _, at = varint(raw, at)
    _, record_at = varint(raw, at)
    header_bytes, at = varint(raw, record_at)
    tags = []
    while at < record_at + header_bytes:
        tag, end = varint(raw, at)
        tags.append((tag, at, end - at))
        at = end
    assert tags[0][0] == 0 and tags[0][2] == 1
    null_tag, null_at, width = tags[2]
    assert null_tag == 0 and width == 1
    # SQLite file format reserves serial 10/11 even when an engine tolerates them as NULL.
    mutations = {
        "record-header-bounds": (record_at, b"\xff" * 9, 2),
        "record-primary-key": (tags[0][1], b"\x08", 2),
        "record-reserved-serial-10": (null_at, b"\x0a", 2),
        "record-reserved-serial-11": (null_at, b"\x0b", 2),
        "sqlite-signature": (0, b"bad", 2),
        "sqlite-page-size": (16, b"\x00\x03", 2),
        "wal-header": (18, b"\x02", 3),
        "cell-bounds": ((leaves[0]-1)*512+8, b"\xff\xff", 2),
        "overflow-cycle-length": ((first_overflow-1)*512, first_overflow.to_bytes(4,"big"), 2),
        "overflow-range": ((first_overflow-1)*512, (len(raw)//512+1).to_bytes(4,"big"), 2),
        "overflow-length": ((last_overflow-1)*512, first_overflow.to_bytes(4,"big"), 2),
        "gpkg-signature": (geometry, b"XX", 2),
        "gpkg-empty": (geometry+3, b"\x11", 2),
        "gpkg-version": (geometry+2, b"\x01", 2),
        "gpkg-envelope-truncated": (geometry+3, b"\x03", 2),
        "gpkg-envelope": (envelope_geometry+3, b"\x0b", 2),
        "gpkg-reserved-6": (geometry+3, b"\x41", 2),
        "wkb-unknown-family": (geometry+9, b"\x12\x00\x00\x00", 2),
        "gpkg-reserved": (geometry+3, b"\x81", 2),
        "gpkg-srid": (geometry+4, b"\xff\xff\xff\x7f", 2),
        "wkb-truncated-count": (geometry+9, b"\x02\x00\x00\x00\xff\xff\xff\x7f", 2),
    }
    result = []
    for name, (offset, value, code) in mutations.items():
        target = directory / (name + ".gpkg")
        changed = bytearray(raw); changed[offset:offset + len(value)] = value
        target.write_bytes(changed)
        result.append((name, target, 25 if code == 3 else 23))
    text_at = raw.index("é中".encode())
    for name, byte in (("text-invalid-utf8", 255), ("text-nul", 0)):
        target = directory / (name + ".gpkg")
        changed = bytearray(raw); changed[text_at] = byte; target.write_bytes(changed)
        result.append((name, target, 23))
    empty = empty_envelope_file(directory)
    with sqlite3.connect(empty) as connection:
        blob = connection.execute("select shape from features order by fid limit 1").fetchone()[0]
        connection.execute("update features set shape=? where fid=(select min(fid) from features)",
                           (blob[:8] + struct.pack(">d", 0.0) + blob[16:],))
    result.append(("empty-envelope-finite", empty, 23))
    shared = directory / "shared.gpkg"
    changed = shared_overflow(shared)
    shared.write_bytes(changed)
    result.append(("overflow-shared-page", shared, 23))
    overlap = directory / "cell-overlap.gpkg"
    overlapping_cells(overlap)
    result.append(("cell-overlap", overlap, 23))
    truncated = directory / "truncated.gpkg"; truncated.write_bytes(raw[:-1])
    result.append(("truncated-file", truncated, 23))
    return result


def rejected_geometry_files(directory):
    """Bounded corruption of GDAL-valid rows; scalar and valid-geometry answers stay frozen."""
    from geopackage.geometry_rejections import inputs
    yield from inputs(directory, directory / "mixed-512.gpkg", expected)


def capability_files(directory):
    result = []
    for label, wkt in (("collection", "GEOMETRYCOLLECTION (POINT (1 2))"),
                       ("circularstring", "CIRCULARSTRING (0 0,1 1,2 0)"),
                       ("compoundcurve", "COMPOUNDCURVE ((0 0,1 1),CIRCULARSTRING (1 1,2 2,3 1))"),
                       ("curvepolygon", "CURVEPOLYGON (CIRCULARSTRING (0 0,1 1,2 0,1 -1,0 0))"),
                       ("multicurve", "MULTICURVE (CIRCULARSTRING (0 0,1 1,2 0))"),
                       ("multisurface", "MULTISURFACE (((0 0,1 0,0 1,0 0)))"),
                       ("polyhedralsurface", "POLYHEDRALSURFACE (((0 0,1 0,0 1,0 0)))"),
                       ("tin", "TIN (((0 0,1 0,0 1,0 0)))"),
                       ("triangle", "TRIANGLE ((0 0,1 0,0 1,0 0))"),
                       ("trailing-field", "POINT (1 2)")):
        path = directory / (label + ".gpkg")
        dataset = ogr.GetDriverByName("GPKG").CreateDataSource(str(path))
        srs = osr.SpatialReference(); srs.ImportFromEPSG(4326)
        layer = dataset.CreateLayer("features", srs, ogr.wkbUnknown,
                                   ["GEOMETRY_NAME=shape", "SPATIAL_INDEX=NO"])
        feature = ogr.Feature(layer.GetLayerDefn())
        feature.SetGeometry(ogr.CreateGeometryFromWkt(wkt)); layer.CreateFeature(feature)
        feature = None; dataset = None
        if label == "trailing-field":
            with sqlite3.connect(path) as connection:
                connection.execute("alter table features add column added TEXT default 'value'")
        assert expected(path)[0]
        result.append((label, path))
    path = directory / "extended-gpb.gpkg"
    import shutil
    shutil.copyfile(directory / "circularstring.gpkg", path)
    with sqlite3.connect(path) as connection:
        blob = connection.execute("select shape from features").fetchone()[0]
        # Extended GPB has a vendor code and extension-specific bytes, without a WKB requirement.
        connection.execute("update features set shape=?", (blob[:3] + b"\x21" + blob[4:8] + b"TEST\x01",))
    result.append(("extended-gpb", path))
    return result


def empty_envelope_file(directory):
    """Legacy GeoPackage permits EMPTY envelopes containing only NaN ordinates."""
    path = directory / "empty-envelopes.gpkg"
    dataset = ogr.GetDriverByName("GPKG").CreateDataSource(str(path), ["VERSION=1.2"])
    srs = osr.SpatialReference(); srs.ImportFromEPSG(4326)
    layer = dataset.CreateLayer("features", srs, ogr.wkbUnknown,
                               ["GEOMETRY_NAME=shape", "SPATIAL_INDEX=NO"])
    layer.CreateField(ogr.FieldDefn("text", ogr.OFTString))
    for family in ("POINT", "LINESTRING", "POLYGON", "MULTIPOINT", "MULTILINESTRING", "MULTIPOLYGON"):
        for order in (">", "<"):
            feature = ogr.Feature(layer.GetLayerDefn()); feature.SetField("text", "empty")
            feature.SetGeometry(ogr.CreateGeometryFromWkt(family + " EMPTY")); layer.CreateFeature(feature)
    feature = None; dataset = None
    with sqlite3.connect(path) as connection:
        for fid, blob in connection.execute("select fid,shape from features").fetchall():
            order = ">" if fid % 2 else "<"
            assert blob[3] == 0x11
            header = b"GP\x00" + bytes([0x12 | (order == "<")])
            envelope = struct.pack(order + "i4d", 4326, *[math.nan] * 4)
            connection.execute("update features set shape=? where fid=?", (header + envelope + blob[8:], fid))
    assert all(row[2].startswith("g") for row in expected(path)[0])
    return path


def npoints(value):
    if value is None: return None
    geometry = ogr.CreateGeometryFromWkb(value)
    def count(g):
        if g.IsEmpty(): return 0
        if g.GetGeometryCount(): return sum(count(g.GetGeometryRef(i)) for i in range(g.GetGeometryCount()))
        return g.GetPointCount()
    return count(geometry)


def wide_file(directory, count=13, groups=3):
    """GDAL feature rows with fixed/text/blob columns and three independent validity patterns."""
    path = directory / "wide.gpkg"
    if path.exists(): path.unlink()
    dataset = ogr.GetDriverByName("GPKG").CreateDataSource(str(path))
    srs = osr.SpatialReference(); srs.ImportFromEPSG(4326)
    layer = dataset.CreateLayer("features", srs, ogr.wkbUnknown,
                               ["GEOMETRY_NAME=shape", "SPATIAL_INDEX=NO"])
    types = (("integer", ogr.OFTInteger64), ("real", ogr.OFTReal), ("text", ogr.OFTString), ("blob", ogr.OFTBinary))
    fields = [(name, kind, "mixed", 0) for name, kind in types]
    fields += [(f"{name}_{mask}_{group}", kind, mask, group) for group in range(groups)
               for mask in ("valid", "null", "mixed") for name, kind in types]
    for name, kind, _, _ in fields: layer.CreateField(ogr.FieldDefn(name, kind))
    layer.StartTransaction()
    for row in range(count):
        feature = ogr.Feature(layer.GetLayerDefn()); feature.SetFID(row * 3 + 1)
        for i, (name, kind, mask, group) in enumerate(fields):
            if mask == "null" or (mask == "mixed" and (row + group) % 3 == 0): continue
            if kind == ogr.OFTInteger64: feature.SetField(name, (-1 if row % 2 else 1) * (2**40 + row + i))
            elif kind == ogr.OFTReal: feature.SetField(name, (row + i) * 0.125)
            elif kind == ogr.OFTString: feature.SetField(name, "" if row % 4 == 0 else "ø東京" * (1000 if (row + i) % 37 == 0 else 1 + i % 5))
            else: feature.SetFieldBinaryFromHexString(name, (b"\x00\xff\x20" * (700 if (row + i) % 43 == 0 else row % 5)).hex())
        if row % 7:
            feature.SetGeometry(ogr.CreateGeometryFromWkt("POINT EMPTY" if row % 5 == 0 else
                f"LINESTRING (0 0,{row} 1,2 {row})" if row % 2 else f"POINT ({row} {row / 8})"))
        layer.CreateFeature(feature)
    feature = None; layer.CommitTransaction(); dataset = None
    with sqlite3.connect(path) as db:
        db.execute("update gpkg_contents set last_change='2000-01-01T00:00:00.000Z'")
    return path


def gdal_identity():
    """The `reference` record of the GDAL that runs (tools/oracle_manifest.py): its version, the GPKG
    driver and the sha256 of its library and of the Python binding modules, by file name."""
    import hashlib
    import os
    import osgeo
    import osgeo._gdal
    modules = sorted(Path(osgeo.__file__).parent.glob("_*.so"))
    with open("/proc/self/maps") as maps:
        libraries = {Path(line.split()[-1]) for line in maps if "libgdal.so" in line.split()[-1]}
    if len(libraries) != 1 or not modules:
        raise RuntimeError("the running GDAL library or its bindings cannot be identified")
    files = [os.path.realpath(path) for path in (*libraries, *modules)]
    return {"gdal": gdal.VersionInfo("--version"), "driver": "GPKG",
            "artifacts": {Path(path).name: hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in files}}


def freeze(directory):
    """Capture small public Python/CLI inputs and their independent GDAL rows, and record them in the
    manifest (tools/oracle_manifest.py): the generator, the GDAL identity and each file's sha256."""
    import hashlib
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {"generator": "backends/cudf/tests/geopackage/oracle.py", "reference": gdal_identity(),
                "files": {}}
    for label, srs_code in (("epsg", 4326), ("undefined", None), ("local", 4326)):
        path = directory / (label + ".gpkg")
        if path.exists(): path.unlink()
        dataset = ogr.GetDriverByName("GPKG").CreateDataSource(str(path))
        srs = osr.SpatialReference() if srs_code else None
        if srs: srs.ImportFromEPSG(srs_code)
        layer = dataset.CreateLayer("features", srs, ogr.wkbUnknown,
                                   ["GEOMETRY_NAME=shape", "SPATIAL_INDEX=NO"])
        for name, kind in (("integer", ogr.OFTInteger64), ("real", ogr.OFTReal),
                           ("text", ogr.OFTString), ("blob", ogr.OFTBinary)):
            layer.CreateField(ogr.FieldDefn(name, kind))
        shapes = ["POINT (1.25 -2.5)", "LINESTRING (0 0, 2 3)",
                  "POLYGON ((0 0, 6 0, 6 6, 0 6, 0 0), (1 1, 1 2, 2 2, 2 1, 1 1))",
                  "MULTIPOINT ((1 2), (3 4))", "MULTILINESTRING ((0 0, 2 3), (4 5, 6 7))",
                  "MULTIPOLYGON (((0 0, 2 0, 2 3, 0 0)), ((5 5, 6 5, 6 6, 5 5)))",
                  *[family + " EMPTY" for family in ("POINT", "LINESTRING", "POLYGON", "MULTIPOINT", "MULTILINESTRING", "MULTIPOLYGON")], None]
        for row, wkt in enumerate(shapes):
            feature = ogr.Feature(layer.GetLayerDefn()); feature.SetFID(3 * row + 1)
            if row % 7:
                feature.SetField("integer", (-1 if row % 2 else 1) * (2 ** 40 + row))
                feature.SetField("real", row * 0.25)
                feature.SetField("text", "é中" * (2000 if row == 1 else row % 3))
                feature.SetFieldBinaryFromHexString("blob", (b"\x00\xff" * (1000 if row == 2 else row % 3)).hex())
            if wkt: feature.SetGeometry(ogr.CreateGeometryFromWkt(wkt))
            layer.CreateFeature(feature)
        feature = None; dataset = None
        with sqlite3.connect(path) as db:
            db.execute("update gpkg_contents set last_change='2000-01-01T00:00:00.000Z'")
            if label == "local":
                local = 1004326
                db.execute("insert into gpkg_spatial_ref_sys select srs_name,?,organization,organization_coordsys_id,definition,description from gpkg_spatial_ref_sys where srs_id=4326", (local,))
                db.execute("update gpkg_geometry_columns set srs_id=? where table_name='features'", (local,))
                db.execute("update gpkg_contents set srs_id=? where table_name='features'", (local,))
                db.execute("update features set shape=cast(substr(shape,1,4)||?||substr(shape,9) as BLOB) where shape is not null", (struct.pack("<i", local),))
    wide_file(directory)
    for path in [directory / (label + ".gpkg") for label in ("epsg", "undefined", "local", "wide")]:
        rows, srid, crs, _ = expected(path)
        with sqlite3.connect(path) as db:
            columns = [row[1] for row in db.execute('pragma table_info("features")')]
        manifest["files"][path.name] = {"srid": srid, "crs": crs, "columns": columns, "rows": rows,
                                        "npoints": [npoints(None if row[2] == "-" else bytes.fromhex(row[2][1:]))
                                                    for row in rows]}
    manifest["sha256"] = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in manifest["files"]}
    (directory / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("generate", "freeze"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--rows", type=int, default=128)
    args = parser.parse_args()
    if args.command == "freeze": freeze(args.directory)
    else: generate(args.directory, args.rows)
