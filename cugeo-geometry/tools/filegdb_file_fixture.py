# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate/check tests/fixtures/filegdb using the locked pyogrio OpenFileGDB oracle.

`generate` republishes retained test-owned .gdb bytes after independent re-decode;
`--capture-root` adopts the bounded, completed independent capture bundles.
`check` checks their complete membership, hashes, producer identity and original input model
without importing pyogrio or loading GDAL. `verify` additionally decodes with the pinned
qualified x86 oracle. Other architectures run offline checks against the same captures;
live generation/verification refuses incompatible compiled references.
No cuGeo reader, reference database or GPU is used. Regeneration requires the
project's locked geopandas extra. All generated output belongs to this tool.

NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import math
import platform
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import tomllib
import urllib.request
import warnings
import zipfile

import manifest_cases
import oracle_manifest

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/filegdb"
RETAINED = FIXTURE
GENERATOR = "tools/filegdb_file_fixture.py"
GRID = {"XORIGIN": "-1000", "YORIGIN": "-1000", "XYSCALE": "1000",
        "ZORIGIN": "-1000", "ZSCALE": "1000", "MORIGIN": "-1000", "MSCALE": "1000"}
PIN = {"pyogrio": "0.13.0", "gdal": "3.12.4", "driver": "OpenFileGDB"}
WHEEL_INVENTORIES_SHA256 = "c7d5485d1365a466c58a776b63c3a1b3a57cac7ebbe738f829d5578b4199db5a"
MANIFEST_FIELDS = {"captures", "comparison", "databases", "generator", "grid", "negatives", "reference", "sha256"}
CAPTURE_INPUTS_SHA256 = "161ea70b9c74758ec7ab406c51d92c257975378ba6b652f344e3401a2a69ca02"
COORDINATE_ABS_TOLERANCE = 8 * math.ulp(1000.0)
RINGS = [[(2, 2), (4, 2), (4, 4), (2, 4), (2, 2)],
         [(0, 0), (0, 12), (12, 12), (12, 0), (0, 0)],
         [(30, 0), (30, 5), (35, 5), (35, 0), (30, 0)]]
OBSERVED_INVALID_UTF8 = "c3a920e6b0b420eda0bdedbbb0"
DATE_INPUTS = {1: "1969-12-31T23:59:59.125", 2: "2000-02-29T12:34:56.999"}
RING_WKT = ("MULTIPOLYGON (((0 0,12 0,12 12,0 12,0 0),(2 2,2 4,4 4,4 2,2 2)),"
            "((30 0,30 5,35 5,35 0,30 0)))")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _retained_bytes(path: Path, digest: str) -> bytes:
    content = path.read_bytes()
    if sha(content) != digest:
        raise ValueError(f"{path}: retained independent raw/source bytes differ")
    return content


def render(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"


def row(fid: int, wkt: str | None, **attributes: object) -> dict:
    return {"fid": fid, "wkt": wkt, "attributes": attributes}


def corpus() -> dict[str, dict]:
    """Original test-owned inputs and post-quantization geometry, independent of file bytes."""
    points = [row(1, "POINT (1.234 -2.346)", label="quantized", value=11),
              row(2, "POINT EMPTY", label="typed empty", value=None),
              row(1024, None, label="NULL", value=-7),
              row(2049, "POINT (-3 4)", label="é 水 🛰", value=11)]
    return {
        "ordinary": {"layers": [
            {"name": "Points", "geometry_type": "Point", "crs": "EPSG:4326", "rows": points,
             "input_wkt": {"1": "POINT (1.2344 -2.3456)"}, "feature_dataset": "Survey"},
            {"name": "Multipoints", "geometry_type": "MultiPoint", "crs": None,
             "rows": [row(1, "MULTIPOINT ((1 2),(1 2),(-7 8))", label="duplicates"),
                      row(2, "MULTIPOINT EMPTY", label="empty"), row(3, None, label="null")]},
            {"name": "Lines", "geometry_type": "MultiLineString", "crs": "EPSG:3857",
             "rows": [row(1, "MULTILINESTRING ((1 2,4 6),(20 -8,21 -9),(0 0,-2 -3))", label="carry"),
                      row(2, "MULTILINESTRING EMPTY", label="empty"), row(3, None, label="null"),
                      row(4, "MULTILINESTRING (EMPTY,(1 2,3 4),EMPTY)", label="empty members")]},
            {"name": "Polygons", "geometry_type": "MultiPolygon", "crs": "EPSG:3857",
             "rows": [row(1, "MULTIPOLYGON (((0 0,12 0,12 12,0 12,0 0),(2 2,2 4,4 4,4 2,2 2)),"
                                      "((30 0,30 5,35 5,35 0,30 0)))", label="hole and separate shell"),
                      row(2, "MULTIPOLYGON EMPTY", label="empty"), row(3, None, label="null")]},
            {"name": "Elevation", "geometry_type": "Point Z", "crs": "EPSG:4979",
             "rows": [row(1, "POINT Z (1 2 -3)", label="xyz"),
                      row(2, "POINT Z EMPTY", label="empty"), row(3, None, label="null")]},
            {"name": "Measures", "geometry_type": "Point", "crs": "EPSG:3857",
             "rows": [row(1, "POINT M (5 6 7)", label="xym"),
                      row(2, "POINT ZM (-1 2 3 4)", label="xyzm"),
                      row(3, "POINT M EMPTY", label="empty xym"),
                      row(4, "POINT ZM EMPTY", label="empty xyzm"), row(5, None, label="null")]},
            {"name": "Attributes", "geometry_type": None, "crs": None,
             "rows": [row(1, None, text="é 水 🛰", small=-32768, integer=-2147483648,
                          single=1.25, double=-1.125, payload={"hex": "00ff0080"},
                          observed="1969-12-31T23:59:59.000", guid="{12345678-1234-5678-9ABC-DEF012345678}"),
                      row(2, None, text=None, small=None, integer=None, single=None, double=None,
                          payload=None, observed=None, guid=None),
                      row(3, None, text="", small=32767, integer=2147483647, single=-2.5,
                          double=2.0**40 + 0.5, payload={"hex": ""},
                          observed="2000-02-29T12:34:56.000", guid="{FFFFFFFF-FFFF-FFFF-FFFF-FFFFFFFFFFFF}"),
                      row(4, None, text="signed zero", small=0, integer=0, single=-0.0,
                          double=-0.0, payload={"hex": "00"}, observed=None,
                          guid="{00000000-0000-0000-0000-000000000000}")]},
        ]},
        "dates": {"layers": [
            {"name": "Dates", "geometry_type": None, "crs": None,
             "rows": [row(1, None, observed="1969-12-31T23:59:59.000"),
                      row(2, None, observed="2000-02-29T12:34:57.000"), row(3, None, observed=None)]},
        ]},
        "ring-order": {"layers": [
            {"name": "Rings", "geometry_type": "MultiPolygon", "crs": "EPSG:3857",
             "rows": [row(1, RING_WKT)]},
        ]},
        "ring-reversed": {"layers": [
            {"name": "Rings", "geometry_type": "MultiPolygon", "crs": "EPSG:3857",
             "rows": [row(1, RING_WKT)]},
        ]},
        "mutated": {"layers": [
            {"name": "Records", "geometry_type": None, "crs": None,
             "rows": [row(1, None, text="survivor"), row(3, None, text="relocated " + "水" * 30)]},
        ]},
        "utf8": {"layers": [
            {"name": "Text", "geometry_type": None, "crs": None,
             "rows": [row(1, None, text="é 水 🛰")]},
        ]},
        "utf16-bmp": {"layers": [
            {"name": "Text", "geometry_type": None, "crs": None,
             "rows": [row(1, None, text="é 水")]},
        ]},
        "utf16": {"layers": [
            {"name": "Text", "geometry_type": None, "crs": None,
             "rows": [row(1, None, text="é 水 🛰")]},
        ]},
    }


NEGATIVES = {
    "unsupported-table-v4": {"category": "unsupported", "operation": "table-version-4",
                             "status": "CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE", "class": "MissingCapability"},
    "unsupported-version": {"category": "unsupported", "operation": "table-version-5",
                            "status": "CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE", "class": "MissingCapability"},
    "table-index-version-mismatch": {"category": "corrupt", "operation": "index-version-4",
                                     "status": "CUGEO_GEOMETRY_CUDF_IO_ERROR", "class": None},
    "truncated-table": {"category": "corrupt", "operation": "truncate-table",
                        "status": "CUGEO_GEOMETRY_CUDF_IO_ERROR", "class": None},
    "truncated-index": {"category": "corrupt", "operation": "truncate-index",
                        "status": "CUGEO_GEOMETRY_CUDF_IO_ERROR", "class": None},
    "record-outside-file": {"category": "corrupt", "operation": "record-offset",
                            "status": "CUGEO_GEOMETRY_CUDF_IO_ERROR", "class": None},
}


def manifest_sets() -> dict[Path, dict[str, list[str]]]:
    return {FIXTURE: {"databases": list(corpus()), "negatives": list(NEGATIVES),
                      "captures": [case["name"] for case in _capture_inputs()["captures"]]}}


def _oracle():
    import pyogrio
    actual = {"pyogrio": pyogrio.__version__, "gdal": ".".join(map(str, pyogrio.__gdal_version__)),
              "driver": "OpenFileGDB"}
    if actual != PIN or not {"r", "w"}.issubset(pyogrio.list_drivers().get("OpenFileGDB", "")):
        raise ValueError(f"oracle identity/capability differs: {actual}")
    return pyogrio


def _identity() -> dict:
    oracle = _oracle()
    package = Path(oracle.__file__).parent
    artifacts = sorted(package.glob("*.so")) + sorted((package.parent / "pyogrio.libs").glob("*"))
    artifacts += [p for directory in ("gdal_data", "proj_data")
                  for p in sorted((package / directory).rglob("*")) if p.is_file()]
    if not artifacts or not any("libgdal" in p.name for p in artifacts):
        raise ValueError("the approved wheel's bundled GDAL identity is missing")
    import pyarrow
    import shapely
    return {**PIN, "pyarrow": pyarrow.__version__, "shapely": shapely.__version__, "gdal_release": oracle.__gdal_version_string__,
            "geos": list(oracle.__gdal_geos_version__),
            "artifacts": {str(p.relative_to(package.parent)): sha(p.read_bytes()) for p in artifacts}}


def _locked_package(name: str) -> dict:
    packages = tomllib.loads((ROOT / "uv.lock").read_text())["package"]
    return next(package for package in packages if package["name"] == name)


def _locked_wheels() -> dict:
    package = _locked_package("pyogrio")
    if package["version"] != PIN["pyogrio"]:
        raise ValueError("oracle lock version differs")
    return {wheel["url"].rsplit("/", 1)[1]: wheel for wheel in package["wheels"]
            if "manylinux" in wheel["url"]}


def _wheel_artifact(name: str) -> bool:
    return (not name.endswith("/") and (name.startswith("pyogrio.libs/")
            or name.startswith(("pyogrio/gdal_data/", "pyogrio/proj_data/"))
            or name.startswith("pyogrio/") and name.count("/") == 1 and name.endswith(".so")))


def _capture_wheels() -> dict:
    """Hash required artifacts from SHA256-verified, already-locked Linux wheels."""
    result = {}
    for name, wheel in _locked_wheels().items():
        with urllib.request.urlopen(wheel["url"], timeout=60) as response:
            data = response.read()
        if "sha256:" + sha(data) != wheel["hash"]:
            raise ValueError(f"oracle wheel hash differs: {name}")
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            artifacts = {member: sha(archive.read(member)) for member in sorted(archive.namelist())
                         if _wheel_artifact(member)}
        result[name] = {"wheel": wheel, "artifacts": artifacts}
    return result


def _wheel_inventories(evidence: dict | None = None) -> dict:
    evidence = json.loads((FIXTURE / "producer-wheels.json").read_text()) if evidence is None else evidence
    if (sha(render(evidence).encode()) != WHEEL_INVENTORIES_SHA256
            or {name: entry["wheel"] for name, entry in evidence.items()} != _locked_wheels()):
        raise ValueError("oracle locked-wheel inventory evidence differs")
    return evidence


def live_reference_host() -> bool:
    """Whether this host can execute the qualified x86 FileGDB reference."""
    return platform.machine().lower() in ("x86_64", "amd64")


class IncompatibleReference(ValueError):
    """The installed locked producer is not the qualified live FileGDB reference."""


class InputModelMismatch(ValueError):
    """The stored input model differs from the generator input model."""


def _check_reference(reference: dict, inventories: dict | None = None, *, live: bool = False) -> None:
    """Validate immutable capture identity, or a locked live producer with approved x86 artifacts."""
    inventories = _wheel_inventories() if inventories is None else inventories
    packages = ({name: _locked_package(name)["version"] for name in ("pyarrow", "shapely")} if live
                else _capture_inputs(RETAINED)["reference"])
    versions = {**PIN, "gdal_release": PIN["gdal"], "geos": [3, 14, 1],
                **{name: packages[name] for name in ("pyarrow", "shapely")}}
    if (set(reference) != {*versions, "artifacts"}
            or any(reference[name] != value for name, value in versions.items())
            or not any(reference["artifacts"] == entry["artifacts"] for entry in inventories.values())):
        raise ValueError("independent oracle artifact/version evidence differs from every approved locked producer")
    if live and not any(name.endswith("_x86_64.whl") and reference["artifacts"] == entry["artifacts"]
                        for name, entry in inventories.items()):
        raise IncompatibleReference("live FileGDB oracle requires an approved locked x86_64 producer; "
                                    "incompatible compiled reference: use offline check on this architecture")


def _catalog(path: Path) -> dict:
    oracle = _oracle()
    system_meta, system = oracle.read_arrow(path, layer="GDB_SystemCatalog", columns=["Name", "FileFormat"],
                                            read_geometry=False, return_fids=True, LIST_ALL_TABLES="YES")
    item_meta, items = oracle.read_arrow(path, layer="GDB_Items", columns=["Name", "Path", "Type"],
                                        read_geometry=False, return_fids=True, LIST_ALL_TABLES="YES")
    return {"system": [{"id": r[system_meta["fid_column"]], "name": r["Name"], "format": r["FileFormat"]}
                       for r in system.to_pylist()],
            "items": [{"id": r[item_meta["fid_column"]], "name": r["Name"], "path": r["Path"], "type": r["Type"]}
                      for r in items.to_pylist()]}


def _check_catalog(model: dict, catalog: dict) -> None:
    for layer in _layer_manifest(model):
        tables = [row for row in catalog["system"] if row["name"] == layer["name"]]
        items = [row for row in catalog["items"] if row["name"] == layer["name"]]
        parent = layer["feature_dataset"]
        expected_path = "\\" + (parent + "\\" if parent else "") + layer["name"]
        expected_type = ("{70737809-852C-4A03-9E22-2CECEA5B9BFA}" if layer["geometry_type"]
                         else "{CD06BC3B-789D-4C51-AAFA-A467912B8965}")
        if (len(tables) != 1 or tables[0]["format"] != 0
                or f"a{tables[0]['id']:08x}.gdbtable" != layer["table"]
                or len(items) != 1 or items[0]["path"] != expected_path or items[0]["type"] != expected_type):
            raise ValueError(f"{layer['name']}: catalog layer/table/path association differs")
        if parent:
            containers = [row for row in catalog["items"] if row["name"] == parent]
            if (len(containers) != 1 or containers[0]["path"] != "\\" + parent
                    or containers[0]["type"] != "{74737149-DCB5-4257-8904-B9724E32A530}"):
                raise ValueError(f"{parent}: catalog feature-dataset container differs")


def _varuint(value: int) -> bytes:
    output = bytearray()
    while value >= 128:
        output.append((value & 127) | 128)
        value >>= 7
    return bytes(output) + bytes([value])


def _varint(value: int) -> bytes:
    magnitude = abs(value)
    first = (magnitude & 63) | (64 if value < 0 else 0)
    return bytes([first | (128 if magnitude >> 6 else 0)]) + (_varuint(magnitude >> 6) if magnitude >> 6 else b"")


def _ring_payload(reversed_rings: bool) -> bytes:
    """A polygon input encoder, never an oracle: GDAL independently checks its topology.

    The hole precedes its exterior. Every ring can have its orientation reversed.
    Integer deltas carry across all rings, including each closing vertex.
    """
    rings = [list(reversed(r)) for r in RINGS] if reversed_rings else RINGS
    points = [point for ring in rings for point in ring]
    blob = b"\x05" + _varuint(len(points)) + _varuint(len(rings))
    blob += b"".join(_varuint(v) for v in (1000000, 1000000, 35000, 12000))
    blob += b"".join(_varuint(len(ring)) for ring in rings[:-1])
    last_x = last_y = 0
    for x, y in points:
        x, y = (x + 1000) * 1000, (y + 1000) * 1000
        blob += _varint(x - last_x) + _varint(y - last_y)
        last_x, last_y = x, y
    return b"\xfe" + _varuint(len(blob)) + blob


def _dense_record(table: bytes, index: bytes, fid: int) -> tuple[int, bytes]:
    if struct.unpack_from("<I", index, 12)[0] != 5:
        raise ValueError("mutation requires the oracle's five-byte offset width")
    start = int.from_bytes(index[16 + (fid - 1) * 5:21 + (fid - 1) * 5], "little")
    size = struct.unpack_from("<i", table, start)[0]
    if start < 40 or size <= 0 or start + 4 + size > len(table):
        raise ValueError("mutation target is not a live bounded oracle record")
    return start, table[start + 4:start + 4 + size]


def rejected_geometry_inputs(root: Path, output: Path):
    """Private bounded geometry corruptions; retained GDAL bytes and answers stay unchanged."""
    sys.path.insert(0, str(ROOT / "backends/cuda/tests/io"))
    from filegdb_oracle import checked_manifest, definitions, geometry_field, record_at
    manifest, _ = checked_manifest(root)
    database, = [entry for entry in manifest["databases"] if entry["name"] == "ordinary"]
    layer, = [entry for entry in database["layers"] if entry["name"] == "Points"]
    baseline = root / database["path"]
    definition = definitions(baseline)["Points"]
    fields = definition.findall("GPFieldInfoExs/GPFieldInfoEx")
    mask_bytes = (sum(field.findtext("IsNullable") == "true" for field in fields) + 7) // 8
    variants = {
        "malformed-first": ({1: b"\x01"}, {1}, None),
        "malformed-second": ({2: b"\x01"}, {2}, None),
        "malformed-unsupported": ({1: b"\x01", 2: b"\x36"}, {1}, 25),
        "unsupported-malformed": ({1: b"\x36", 2: b"\x01"}, {2}, 25),
    }
    for name, (changes, rejected, fatal) in variants.items():
        directory = output / (name + ".gdb")
        shutil.copytree(baseline, directory)
        table, index = directory / layer["table"], directory / layer["index"]
        raw, offsets = bytearray(table.read_bytes()), bytearray(index.read_bytes())
        width, = struct.unpack_from("<I", offsets, 12)
        assert width == 5
        for fid, replacement in changes.items():
            _, payload = record_at(raw, offsets, fid)
            present, geometry = geometry_field(payload, definition)
            prefix = _varuint(len(geometry))
            end = mask_bytes + len(prefix) + len(geometry)
            assert present and payload[mask_bytes:end] == prefix + geometry
            changed = payload[:mask_bytes] + _varuint(len(replacement)) + replacement + payload[end:]
            slot = 16 + (fid - 1) * width
            offsets[slot:slot + width] = len(raw).to_bytes(width, "little")
            raw.extend(struct.pack("<I", len(changed)) + changed)
            struct.pack_into("<I", raw, 8, max(struct.unpack_from("<I", raw, 8)[0], len(changed)))
        struct.pack_into("<Q", raw, 24, len(raw))
        table.write_bytes(raw)
        index.write_bytes(offsets)
        yield name, directory, rejected, fatal


def _date_payload(fid: int) -> bytes:
    source = dt.datetime.fromisoformat(DATE_INPUTS[fid])
    days = (source - dt.datetime(1899, 12, 30)).total_seconds() / 86400
    return b"\xfe" + struct.pack("<d", days)


def _geometry_values(geometry, encoded: bytes | None = None) -> dict:
    import shapely
    if geometry is None:
        return {"wkb": None, "wkt": None, "coordinates": [], "dimensions": None}
    return {"wkb": (shapely.to_wkb(geometry, flavor="iso") if encoded is None else encoded).hex(),
            "wkt": shapely.to_wkt(geometry, rounding_precision=-1),
            "coordinates": [[None if math.isnan(v) else v for v in point]
                            for point in shapely.get_coordinates(geometry, include_z=True, include_m=True)],
            "dimensions": [bool(shapely.has_z(geometry)), bool(shapely.has_m(geometry))]}


def _decode(path: Path, layer: dict) -> dict:
    import shapely
    oracle = _oracle()
    info = oracle.read_info(path, layer=layer["name"])
    metadata, data = oracle.read_arrow(path, layer=layer["name"], return_fids=True)
    rows = []
    for source in data.to_pylist():
        fid = source.pop(metadata["fid_column"])
        encoded = source.pop(metadata["geometry_name"], None) if layer["geometry_type"] else None
        geometry = None if encoded is None else shapely.from_wkb(encoded)
        attributes = {}
        for key, value in source.items():
            if isinstance(value, bytes):
                value = {"hex": value.hex()}
            elif isinstance(value, dt.datetime):
                value = value.isoformat(timespec="milliseconds")
            attributes[key] = value
        values = _geometry_values(geometry, encoded)
        if (geometry is not None and geometry.is_empty
                and geometry.geom_type in ("MultiLineString", "MultiPolygon")):
            observed = values
            axes = " ZM" if shapely.has_z(geometry) and shapely.has_m(geometry) else (
                " Z" if shapely.has_z(geometry) else " M" if shapely.has_m(geometry) else "")
            semantic = shapely.from_wkt(geometry.geom_type.upper() + axes + " EMPTY")
            values = {**_geometry_values(semantic), "geometry_oracle": "zero-part-format-model",
                      "gdal_geometry": observed}
        rows.append({"fid": fid, "attributes": attributes, **values})
    return {"name": layer["name"], "oracle": {"kind": "gdal", "status": "passed"},
            "rows": sorted(rows, key=lambda r: r["fid"]),
            "schema": {"arrow": str(data.schema),
                       "arrow_metadata": {field.name: {k.decode(): v.decode() for k, v in (field.metadata or {}).items()}
                                          for field in data.schema},
                       "crs": info["crs"], "encoding": info["encoding"],
                       "geometry_type": info["geometry_type"], "fid_column": info["fid_column"],
                       "layer_metadata": info["layer_metadata"],
                       "fields": list(info["fields"]), "ogr_types": info["ogr_types"],
                       "ogr_subtypes": info["ogr_subtypes"]}}


def _unicode_capture(path: Path, layer: dict) -> dict:
    oracle = _oracle()
    info = oracle.read_info(path, layer=layer["name"])
    metadata, data = oracle.read_arrow(path, layer=layer["name"], return_fids=True)
    invalid = [v.hex() for v in data["text"].cast("binary").to_pylist()]
    try:
        data.to_pylist()
    except UnicodeDecodeError as error:
        failure = {"status": "unavailable", "exception": type(error).__name__,
                   "encoding": error.encoding, "start": error.start, "end": error.end,
                   "reason": error.reason, "exported_text_hex": invalid,
                   "objectids": data[metadata["fid_column"]].to_pylist()}
    else:
        raise ValueError("supplementary UTF-16 export succeeded; revise the oracle evidence")
    return {"name": layer["name"], "oracle": {"kind": "original-input/python-unicode-codec", "status": "passed"},
            "gdal_export": failure, "schema": {"crs": info["crs"]},
            "rows": [{**r, "wkb": None, "coordinates": [], "dimensions": None} for r in layer["rows"]]}


def _scalar_bits(values: dict) -> dict:
    return {k: {"float64": v.hex()} if isinstance(v, float) else v for k, v in values.items()}


def _compare(layer: dict, decoded: dict) -> None:
    import shapely
    if decoded["name"] != layer["name"] or len(decoded["rows"]) != len(layer["rows"]):
        raise ValueError(f"{layer['name']}: row/layer membership differs")
    expected_oracle = {"kind": "gdal", "status": "passed"}
    if "gdal_export" in decoded:
        expected_oracle["kind"] = "original-input/python-unicode-codec"
    if decoded["oracle"] != expected_oracle:
        raise ValueError("row oracle classification differs")
    if "gdal_export" not in decoded:
        if (decoded["schema"]["geometry_type"] != layer["geometry_type"]
                or decoded["schema"]["fid_column"] != "OBJECTID"
                or decoded["schema"]["layer_metadata"] != {"ALIAS_NAME": "display alias"}):
            raise ValueError("declared geometry/ObjectID/alias schema differs")
        expected_fields = list(layer["rows"][0]["attributes"])
        if decoded["schema"]["fields"] != expected_fields:
            raise ValueError("attribute schema field membership differs")
        expected_types = {"small": ("OFTInteger", "OFSTInt16"), "integer": ("OFTInteger", "OFSTNone"),
                          "value": ("OFTInteger", "OFSTNone"), "single": ("OFTReal", "OFSTFloat32"),
                          "double": ("OFTReal", "OFSTNone"), "payload": ("OFTBinary", "OFSTNone"),
                          "observed": ("OFTDateTime", "OFSTNone")}
        fields = [expected_types.get(name, ("OFTString", "OFSTNone")) for name in expected_fields]
        if list(zip(decoded["schema"]["ogr_types"], decoded["schema"]["ogr_subtypes"], strict=True)) != fields:
            raise ValueError("attribute schema scalar types differ")
    if decoded["schema"]["crs"] != layer["crs"]:
        raise ValueError(f"{layer['name']}: CRS differs")
    for expected, actual in zip(layer["rows"], decoded["rows"], strict=True):
        if actual["fid"] != expected["fid"] or _scalar_bits(actual["attributes"]) != _scalar_bits(expected["attributes"]):
            raise ValueError(f"{layer['name']}: expected row {expected['fid']} differs")
        wkt, wkb = expected["wkt"], actual["wkb"]
        if (wkt is None) != (wkb is None):
            raise ValueError(f"{layer['name']}: NULL geometry differs")
        if wkt is None:
            if actual["wkt"] is not None or actual["coordinates"] or actual["dimensions"] is not None:
                raise ValueError("NULL capture has geometry payload")
            continue
        model, geometry = shapely.from_wkt(wkt), shapely.from_wkb(bytes.fromhex(wkb))
        if model.is_empty and model.geom_type in ("MultiLineString", "MultiPolygon"):
            observed = actual.get("gdal_geometry", {})
            if actual.get("geometry_oracle") != "zero-part-format-model" or "wkb" not in observed:
                raise ValueError("whole-EMPTY semantic/model and decoder evidence differ")
            observed_bytes = bytes.fromhex(observed["wkb"])
            wrapper = shapely.from_wkb(observed_bytes)
            if (shapely.get_num_geometries(geometry) != 0 or not wrapper.is_empty
                    or wrapper.geom_type != model.geom_type or shapely.get_num_geometries(wrapper) != 1
                    or observed != _geometry_values(wrapper, observed_bytes)
                    or observed["dimensions"] != actual["dimensions"]):
                raise ValueError("zero-member EMPTY semantics or separate GDAL wrapper differs")
        elif "gdal_geometry" in actual or "geometry_oracle" in actual:
            raise ValueError("unaccounted GDAL geometry observation")
        expected_dims = [bool(shapely.has_z(model)), bool(shapely.has_m(model))]
        if actual["dimensions"] != expected_dims or [bool(shapely.has_z(geometry)), bool(shapely.has_m(geometry))] != expected_dims:
            raise ValueError(f"{layer['name']}: dimensions differ")
        tolerance = COORDINATE_ABS_TOLERANCE
        polygon = model.geom_type in ("Polygon", "MultiPolygon")
        model_order = shapely.normalize(model) if polygon else model
        actual_order = shapely.normalize(geometry) if polygon else geometry
        if not shapely.equals_exact(model_order, actual_order, tolerance):
            raise ValueError(f"{layer['name']}: geometry topology/XY differs")
        expected_coords = shapely.get_coordinates(model_order, include_z=True, include_m=True)
        coords = shapely.get_coordinates(actual_order, include_z=True, include_m=True)
        for a, b in zip(expected_coords.flat, coords.flat, strict=True):
            if not ((math.isnan(a) and math.isnan(b)) or abs(a - b) <= tolerance):
                raise ValueError(f"{layer['name']}: ordinate differs")
        captured_coords = [[None if math.isnan(v) else v for v in p]
                           for p in shapely.get_coordinates(geometry, include_z=True, include_m=True)]
        if actual["coordinates"] != captured_coords or actual["wkt"] != shapely.to_wkt(geometry, rounding_precision=-1):
            raise ValueError(f"{layer['name']}: decoded representations disagree")


def _negative_bytes(files: dict[str, bytes], operation: str) -> dict[str, bytes]:
    files = dict(files)
    table, index = "a00000009.gdbtable", "a00000009.gdbtablx"
    data, offsets = bytearray(files[table]), bytearray(files[index])
    if operation in ("table-version-4", "table-version-5"):
        struct.pack_into("<I", data, 0, int(operation[-1]))
    elif operation == "index-version-4":
        struct.pack_into("<I", offsets, 0, 4)
    elif operation == "truncate-table":
        data = data[:39]
    elif operation == "truncate-index":
        offsets = offsets[:15]
    elif operation == "record-offset":
        offsets[16:21] = (len(data) + 4096).to_bytes(5, "little")
    else:
        raise ValueError(f"unknown negative mutation: {operation}")
    return files | {table: bytes(data), index: bytes(offsets)}


def _directory_bytes(path: Path) -> dict[str, bytes]:
    return {p.relative_to(path).as_posix(): p.read_bytes() for p in path.rglob("*") if p.is_file()}


def _check_mutations(path: Path, name: str, mutations: dict) -> None:
    if name == "ordinary":
        for stem, shape_type in (("a0000000b", 3), ("a0000000c", 5)):
            table = (path / f"{stem}.gdbtable").read_bytes()
            index = (path / f"{stem}.gdbtablx").read_bytes()
            _, payload = _dense_record(table, index, 2)
            if payload != b"\xfc\x02" + bytes([shape_type, 0]) + b"\x05empty":
                raise ValueError("whole-EMPTY zero-part raw input differs")
        if mutations != {"sparse_index": _sparse_evidence(path)}:
            raise ValueError("sparse index evidence differs")
        return
    if name == "utf8":
        if mutations:
            raise ValueError("UTF-8 control has unaccounted mutations")
        return
    table = (path / "a00000009.gdbtable").read_bytes()
    index = (path / "a00000009.gdbtablx").read_bytes()
    if struct.unpack_from("<I", table)[0] != 3 or struct.unpack_from("<Q", table, 24)[0] != len(table):
        raise ValueError("mutated ordinary table header differs")
    if name == "dates":
        if set(mutations) != {str(fid) for fid in DATE_INPUTS}:
            raise ValueError("temporal mutation membership differs")
        for fid, value in DATE_INPUTS.items():
            moved = mutations[str(fid)]
            offset, payload = _dense_record(table, index, fid)
            expected = _date_payload(fid)
            old = moved["old_offset"]
            size = -struct.unpack_from("<i", table, old)[0]
            if (moved["fid"] != fid or offset != moved["new_offset"] or payload != expected
                    or moved["input_datetime"] != value
                    or moved["stored_days_float64"] != struct.unpack("<d", expected[1:])[0].hex()
                    or moved["replacement_payload_sha256"] != sha(expected) or size <= 0
                    or moved["original_payload_sha256"] != sha(table[old + 4:old + 4 + size])):
                raise ValueError("temporal scalar/input/ID association differs")
        return
    if name == "mutated":
        if mutations["deleted_fid"] != 2 or index[21:26] != bytes(5):
            raise ValueError("deleted ObjectID association differs")
        if struct.unpack_from("<I", table, 4)[0] != 2:
            raise ValueError("live row count differs")
        if struct.unpack_from("<i", table, mutations["deleted_offset"])[0] != -len(b"\xfe\x07deleted"):
            raise ValueError("deleted payload span differs")
        moved = mutations["relocated"]
        text = corpus()[name]["layers"][0]["rows"][1]["attributes"]["text"].encode()
        expected_payload = b"\xfe" + bytes([len(text)]) + text
        expected_fid = 3
    elif name.startswith("ring-"):
        moved = mutations
        expected_payload = _ring_payload(name == "ring-reversed")
        expected_fid = 1
    else:
        moved = mutations
        text = corpus()[name]["layers"][0]["rows"][0]["attributes"]["text"]
        encoded = text.encode("utf-16-le")
        if (mutations["text"] != text or mutations["utf16le"] != encoded.hex()
                or bytes.fromhex(mutations["utf16le"]).decode("utf-16-le", errors="strict") != text
                or mutations["oracle"] != "original-input/python-unicode-codec"):
            raise ValueError("Unicode input/codec model differs")
        fields = struct.unpack_from("<Q", table, 32)[0]
        if struct.unpack_from("<I", table, fields + 8)[0] & 256:
            raise ValueError("UTF-16 fixture has the UTF-8 flag")
        expected_payload = b"\xfe" + bytes([len(encoded)]) + encoded
        expected_fid = 1
    offset, payload = _dense_record(table, index, expected_fid)
    if moved["fid"] != expected_fid or offset != moved["new_offset"] or payload != expected_payload:
        raise ValueError("mutated row/ObjectID/input association differs")
    old = moved["old_offset"]
    size = -struct.unpack_from("<i", table, old)[0]
    if size <= 0 or sha(table[old + 4:old + 4 + size]) != moved["original_payload_sha256"]:
        raise ValueError("relocated original span differs")
    if sha(payload) != moved["replacement_payload_sha256"]:
        raise ValueError("relocated replacement span differs")


def _check_unicode_failure(captured: dict) -> None:
    failure = captured["gdal_export"]
    if (failure["status"] != "unavailable" or failure["exception"] != "UnicodeDecodeError"
            or failure["objectids"] != [1] or failure["encoding"] != "utf-8"):
        raise ValueError("supplementary Unicode export evidence differs")
    if failure["exported_text_hex"] != [OBSERVED_INVALID_UTF8]:
        raise ValueError("pinned invalid Unicode export bytes differ")
    encoded = bytes.fromhex(failure["exported_text_hex"][0])
    try:
        encoded.decode("utf-8", errors="strict")
    except UnicodeDecodeError as error:
        if (error.start, error.end, error.reason) != (failure["start"], failure["end"], failure["reason"]):
            raise ValueError("Unicode export failure span differs")
    else:
        raise ValueError("recorded failed Unicode export is valid UTF-8")


def _layer_manifest(model: dict) -> list[dict]:
    return [{"name": layer["name"], "table": f"a{number:08x}.gdbtable",
             "index": f"a{number:08x}.gdbtablx", "crs": layer["crs"],
             "geometry_type": layer["geometry_type"], "feature_dataset": layer.get("feature_dataset")}
            for number, layer in enumerate(model["layers"], 9)]


def _sparse_evidence(path: Path) -> dict:
    data = (path / "a00000009.gdbtablx").read_bytes()
    version, present, max_id, width = struct.unpack_from("<4I", data)
    trailer = 16 + present * 1024 * width
    words, total, repeated_present, useful_words = struct.unpack_from("<4I", data, trailer)
    bitmap = data[trailer + 16:trailer + 16 + words * 4]
    if (version, present, max_id, width, total, repeated_present, useful_words) != (3, 2, 2049, 5, 3, 2, 1):
        raise ValueError("oracle did not produce the requested sparse version-3 blocks")
    if bitmap != b"\x05" + bytes(words * 4 - 1):
        raise ValueError("sparse block map differs from original ObjectID groups")
    return {"version": version, "offset_width": width, "maximum_objectid": max_id,
            "logical_blocks": total, "present_blocks": [0, 2], "bitmap_hex": bitmap.hex()}


def _raw_members(model: dict) -> set[str]:
    """File membership of the pinned writer for these small input models."""
    names = {"gdb", "timestamps"}
    for number in range(1, 8):
        names.update(f"a{number:08x}.{suffix}" for suffix in ("gdbtable", "gdbtablx"))
    for number, layer in enumerate(model["layers"], 9):
        names.update(f"a{number:08x}.{suffix}" for suffix in ("gdbtable", "gdbtablx", "gdbindexes"))
        if layer["geometry_type"] not in (None, "Point Z"):
            names.add(f"a{number:08x}.spx")
    return names


def _capture_inputs(directory: Path | None = None) -> dict:
    encoded = ((FIXTURE if directory is None else directory) / "capture-inputs.json").read_bytes()
    if sha(encoded) != CAPTURE_INPUTS_SHA256:
        raise ValueError("independent capture input provenance differs")
    return json.loads(encoded)


def _captured_geometry(encoded: str | None) -> dict:
    import shapely
    if encoded is None:
        return {"wkb": None, "wkt": None, "coordinates": [], "dimensions": None, "state": "NULL", "topology": None}
    data = bytes.fromhex(encoded)
    geometry = shapely.from_wkb(data)
    code = struct.unpack_from("<I" if data[0] else ">I", data, 1)[0]
    modifier = code // 1000
    if modifier not in (0, 1, 2, 3):
        raise ValueError("captured geometry must use ISO WKB dimension types")
    dimensions = [modifier in (1, 3), modifier in (2, 3)]

    def topology(value):
        result = {"family": value.geom_type}
        if value.geom_type.startswith("Multi") or value.geom_type == "GeometryCollection":
            result["parts"] = [topology(part) for part in value.geoms]
        elif value.geom_type == "Polygon":
            result["rings"] = ([] if value.is_empty else
                               [list(map(list, value.exterior.coords)),
                                *[list(map(list, ring.coords)) for ring in value.interiors]])
        else:
            result["coordinates"] = list(map(list, value.coords))
        return result

    values = _geometry_values(geometry, data)
    return {"wkb": encoded, "wkt": values["wkt"], "coordinates": values["coordinates"],
            "dimensions": dimensions, "state": "EMPTY" if geometry.is_empty else "NONEMPTY",
            "topology": topology(geometry)}


def _captured_layer(source: dict, columns: list[str] | None = None) -> dict:
    schema = source["schema"]
    rows = []
    for row in source["rows"]:
        observed = _captured_geometry(row["wkb"])
        if row["dimensions"] != observed["dimensions"]:
            raise ValueError("captured public axes and ISO WKB disagree")
        if "coordinates" in row and [[v for v in point if v is not None] for point in row["coordinates"]] != [
                [v for v in point if v is not None] for point in observed["coordinates"]]:
            raise ValueError("captured coordinate observations and WKB disagree")
        if "coordinate_hex" in row and row["coordinate_hex"] != [
                [v.hex() for v in point if v is not None] for point in observed["coordinates"]]:
            raise ValueError("captured exact coordinate bits and WKB disagree")
        rows.append({"fid": row["fid"], "attributes": row.get("attributes", {}), **observed})
    return {"name": source.get("name", "Measured"), "columns": columns,
            "schema": {"arrow": schema["arrow"], "crs": schema["crs"],
                       "geometry_type": schema.get("geometry_type", schema.get("pyogrio_geometry_type_label"))},
            "rows": rows}


def _read_captured_layer(path: Path, expected: dict) -> dict:
    oracle = _oracle()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        info = oracle.read_info(path, layer=expected["name"])
        metadata, data = oracle.read_arrow(path, layer=expected["name"], columns=expected["columns"],
                                           read_geometry=expected["columns"] is None, return_fids=True,
                                           LIST_ALL_TABLES="YES")
    rows = []
    for original in data.to_pylist():
        fid = original.pop(metadata["fid_column"])
        encoded = original.pop(metadata["geometry_name"], None) if metadata.get("geometry_name") else None
        rows.append({"fid": fid, "attributes": original,
                     **_captured_geometry(None if encoded is None else encoded.hex())})
    return {"name": expected["name"], "columns": expected["columns"],
            "schema": {"arrow": str(data.schema),
                       "crs": info["crs"] if expected["columns"] is None else None,
                       "geometry_type": info["geometry_type"] if expected["columns"] is None else None},
            "rows": rows}


def _capture_definitions(path: Path) -> dict:
    _, items = _oracle().read_arrow(path, layer="GDB_Items", columns=["Name", "Definition"],
                                    read_geometry=False, LIST_ALL_TABLES="YES")
    return {row["Name"]: row["Definition"] for row in items.to_pylist() if row["Definition"]}


def _capture_difference(expected, actual, path: str = "layers") -> str:
    if isinstance(expected, dict) and isinstance(actual, dict):
        if expected.keys() != actual.keys():
            return f"{path}: missing={sorted(expected.keys() - actual.keys())!r}, extra={sorted(actual.keys() - expected.keys())!r}"
        for key in expected:
            if expected[key] != actual[key]:
                return _capture_difference(expected[key], actual[key], f"{path}.{key}")
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return f"{path}: expected length={len(expected)}, actual length={len(actual)}"
        for index, (left, right) in enumerate(zip(expected, actual, strict=True)):
            if left != right:
                return _capture_difference(left, right, f"{path}[{index}]")
    if isinstance(expected, str) and isinstance(actual, str):
        offset = next((i for i, (a, b) in enumerate(zip(expected, actual)) if a != b), min(len(expected), len(actual)))
        start, end = max(0, offset - 32), offset + 64
        return f"{path} at character {offset}: expected={expected[start:end]!r}, actual={actual[start:end]!r}"
    left = f"{expected!r} ({expected.hex()})" if isinstance(expected, float) else repr(expected)
    right = f"{actual!r} ({actual.hex()})" if isinstance(actual, float) else repr(actual)
    return f"{path}: expected={left[:256]}, actual={right[:256]}"


def _check_captures(inputs: dict, verify: bool, directory: Path | None = None) -> None:
    directory = FIXTURE if directory is None else directory
    inventories = _wheel_inventories(json.loads((directory / 'producer-wheels.json').read_text()))
    _check_reference(inputs["reference"], inventories)
    for case in inputs["captures"]:
        expected = case["layers"]
        actual = json.loads((directory / case["decoded"]).read_text())
        if actual != expected:
            raise ValueError(f"{case['name']}: captured coordinate/topology/scalar expectation differs")
        path = directory / case["path"]
        for field in case["field_tags"]:
            data = (path / field["table"]).read_bytes()
            if data[field["tag_file_offset"]] != field["tag"]:
                raise ValueError(f"{case['name']}: captured scalar field tag differs")
        for span in case["records"]:
            index = path / span["table"].replace(".gdbtable", ".gdbtablx")
            offset, payload = _dense_record((path / span["table"]).read_bytes(), index.read_bytes(), span["fid"])
            if offset != span["offset"] or payload.hex() != span["payload_hex"]:
                raise ValueError(f"{case['name']}: captured record/ID span differs")
        if verify:
            if _catalog(path) != case["catalog"] or _capture_definitions(path) != case["definitions"]:
                raise ValueError(f"{case['name']}: captured catalog/declared metadata differs")
            observed = [_read_captured_layer(path, layer) for layer in case["layers"]]
            if observed != expected:
                raise ValueError(f"{case['name']}: independent captured re-decode differs at "
                                 + _capture_difference(expected, observed))
    for name, digest in inputs["raw"].items():
        _retained_bytes(directory / name, digest)
    sql = inputs["sql"]
    if sql["reference"]["pin"] != oracle_manifest.PIN:
        raise ValueError("retained SQL reference pin differs")
    observed = sql["reference"]["observed"]
    if observed["image"] != observed["pinned_image"]:
        raise ValueError("retained SQL reference ran an image other than the pinned one")
    oracle_manifest.check_pin(observed)
    if (sql["status"]["cleanup"] != "dropped-and-absence-verified"
            or sql["status"]["status"] != "passed"):
        raise ValueError("retained SQL capture/cleanup evidence differs")
    if json.loads((directory / "temporal-sql.rows.json").read_text()) != sql["rows"]:
        raise ValueError("retained SQL scalar projection differs")
    if json.loads((directory / "temporal-sql.schema.json").read_text()) != sql["schema"]:
        raise ValueError("retained SQL type/schema projection differs")
    expected = []
    for name, database, layer_name in (("attributes", "ordinary", "Attributes"), ("dates", "dates", "Dates")):
        layers = json.loads((directory / f"{database}.rows.json").read_text())
        layer = next(layer for layer in layers if layer["name"] == layer_name)
        for row in layer["rows"]:
            value = row["attributes"]["observed"]
            delta = None if value is None else dt.datetime.fromisoformat(value) - dt.datetime(1970, 1, 1)
            epoch = None if delta is None else delta.days * 86400000 + delta.seconds * 1000 + delta.microseconds // 1000
            expected.append({"source": name, "objectid": row["fid"], "observed": value,
                             "is_null": value is None, "oid_is_null": False, "oid_type": "bigint",
                             "timestamp_type": "timestamp without time zone", "epoch_milliseconds": epoch})
    if sql["rows"] != expected:
        raise ValueError("retained SQL projection differs from independent GDAL input rows")


def _adopt_captures(root: Path) -> tuple[dict, dict[str, Path]]:
    bundles = ("filegdb-oracle-capture", "filegdb-boundary-capture", "filegdb-measured-field-capture",
               "filegdb-negative-overflow-capture", "filegdb-dimensional-supplement",
               "filegdb-review-witnesses", "filegdb-attribute-oracles")
    def load(bundle, name):
        return json.loads((root / bundle / name).read_text())
    upstream = {}
    for bundle in bundles:
        path = root / bundle / "manifest.json"
        manifest = json.loads(path.read_text())
        _check_reference(manifest["reference"])
        if any(sha((path.parent / name).read_bytes()) != digest for name, digest in manifest["sha256"].items()):
            raise ValueError(f"{bundle}: independent source artifact hash differs")
        upstream[bundle] = {"manifest_sha256": sha(path.read_bytes())}
    baseline = (json.loads((RETAINED / "manifest.json").read_text()) if not (RETAINED / "capture-inputs.json").exists()
                else json.loads((RETAINED / "capture-inputs.json").read_text())["baseline"])
    result = {"baseline": baseline, "reference": load(bundles[0], "producer-identity.json"),
              "upstream": upstream, "captures": [], "raw": {},
              "unavailable": {"measured_internal_empty": load(bundles[2], "internal-empty-failure.json")}}
    sources = {name: RETAINED / name for name in baseline["sha256"]}

    def add(bundle, name, source_path, layers, model, evidence=None, baseline_path=None):
        path = baseline_path or f"captured/{name}.gdb"
        capture = {"name": name, "path": path, "decoded": f"{name}.rows.json", "bundle": bundle,
                   "input_model": model, "layers": layers, "evidence": evidence or {}, "records": [], "field_tags": []}
        source = RETAINED / baseline_path if baseline_path else root / bundle / source_path
        for member in sorted(p for p in source.rglob('*') if p.is_file()):
            relative = path + '/' + member.relative_to(source).as_posix()
            if baseline_path is None:
                result["raw"][relative] = sha(member.read_bytes())
                sources[relative] = member
        capture["catalog"] = _catalog(source)
        capture["definitions"] = _capture_definitions(source)
        for layer in layers:
            table_id = next(row['id'] for row in capture['catalog']['system'] if row['name'] == layer['name'])
            table = f"a{table_id:08x}.gdbtable"
            data = (source / table).read_bytes()
            index = (source / table.replace('.gdbtable', '.gdbtablx')).read_bytes()
            for row in layer['rows']:
                if struct.unpack_from('<I', index, 12)[0] != 5:
                    capture['evidence']['system_record_spans'] = 'unavailable: existing bounded helper requires five-byte offsets'
                    break
                offset, payload = _dense_record(data, index, row['fid'])
                capture['records'].append({'table': table, 'fid': row['fid'], 'offset': offset,
                                           'payload_hex': payload.hex()})
        result['captures'].append(capture)
        return capture

    bundle = bundles[0]
    add(bundle, 'multipart-nested', 'capture.gdb', [_captured_layer(v) for v in load(bundle, 'capture.rows.json')],
        load(bundle, 'input-model.json'), {'ring_model': load(bundle, 'ring-model.json')})
    bundle = bundles[2]
    for model, observed in zip(load(bundle, 'input-model.json'), load(bundle, 'capture.rows.json'), strict=True):
        name = model['name']
        add(bundle, 'measured-' + name, name + '.gdb', [_captured_layer(observed)], model,
            {'metadata': load(bundle, 'metadata.json')[0 if name == 'xym' else 1],
             'raw_metadata': load(bundle, name + '.raw-metadata.json')})
    bundle = bundles[4]
    for model, observed in zip(load(bundle, 'input-model.json'), load(bundle, 'captures.json'), strict=True):
        name = model['name']
        add(bundle, name, name + '.gdb', [_captured_layer(observed['decoded'])], model,
            {'metadata': observed['metadata'], 'raw_spans': load(bundle, name + '.raw-spans.json')})
    optional = load(bundle, 'optional-result.json')
    add(bundle, 'optional-m-minus-two', 'optional-m-minus-two.gdb', [_captured_layer(optional['decoded'])],
        load(bundle, 'optional-input.json'), {'metadata': optional['metadata'],
                                            'raw_record': load(bundle, 'optional-record.json')})
    bundle = bundles[1]
    for observed in [*load(bundle, 'captures.json'), *load(bundle, 'producer-probes.json')]:
        name = observed['input']['name']
        add(bundle, name, name + '.gdb', [_captured_layer(observed['decoded'])], observed['input'],
            {'validity': observed['decoded']['gdal_sql_validity']})
    bundle = bundles[3]
    add(bundle, 'negative-overflow', 'negative-overflow.gdb', [_captured_layer(load(bundle, 'capture.rows.json'))],
        load(bundle, 'input-model.json'), {'quantization': load(bundle, 'grid-observation.json'),
                                         'rounded_ulp_precision': load(bundle, 'rounded-ulp-precision.json')})
    bundle = bundles[5]
    for model, observed in zip(load(bundle, 'input-model.json'), load(bundle, 'captures.json'), strict=True):
        name = model['name']
        add(bundle, name, name + '.gdb', [_captured_layer(observed['decoded'])], model,
            {key: observed[key] for key in ('metadata', 'raw', 'point_arithmetic') if key in observed})
    bundle = bundles[6]
    def projection(value):
        return {"name": value['layer'], "columns": value['fields'],
                "schema": {"arrow": value['arrow_schema'], "crs": None, "geometry_type": None},
                "rows": [{"fid": row[value['fid_column']], **_captured_geometry(None),
                          "attributes": {k: v for k, v in row.items() if k != value['fid_column']}}
                         for row in value['rows']]}
    attributes = [load(bundle, 'controlled.json'), load(bundle, 'controlled-items.json')]
    controlled = add(bundle, 'xml-globalid', 'controlled.gdb', list(map(projection, attributes)),
                     load(bundle, 'controlled-input.json'), {'writer_results': load(bundle, 'controlled-api.json')})
    frozen = load(bundle, 'frozen-items.json')
    catalog = add(bundle, 'xml-catalog-baseline', '', [projection(frozen)], {'projection': frozen['fields']},
                  baseline_path='ordinary/ordinary.gdb')
    for case, values in ((controlled, attributes), (catalog, [frozen])):
        for value in values:
            case['field_tags'] += [{'table': value['raw_table'], 'field': field, **tag}
                                   for field, tag in value['field_tags'].items()]
    result['sql'] = {key: load(bundle, filename) for key, filename in (
        ('reference', 'sql-reference-identity.json'), ('status', 'sql-status.json'),
        ('rows', 'temporal-sql.rows.json'), ('schema', 'temporal-sql.schema.json'),
        ('gdal_inputs', 'temporal-gdal-input.json'))}
    result['sql']['import_sql'] = (root / bundle / 'temporal-import.sql').read_text()
    result['sql']['projection_sql'] = (root / bundle / 'temporal-projection.sql').read_text()
    return result, sources


def _expected_members() -> set[str]:
    names = {"input-model.json", "producer-wheels.json"}
    for name, model in corpus().items():
        names.add(f"{name}.rows.json")
        names.update(f"ordinary/{name}.gdb/{member}" for member in _raw_members(model))
    for name, spec in NEGATIVES.items():
        names.update(f"{spec['category']}/{name}.gdb/{member}" for member in _raw_members(corpus()["utf16-bmp"]))
    inputs = _capture_inputs()
    names.update(inputs["raw"])
    names.update(case["decoded"] for case in inputs["captures"])
    names.update({"capture-inputs.json", "temporal-sql.rows.json", "temporal-sql.schema.json"})
    return names


def _files(root: Path) -> dict[str, str]:
    paths = sorted(p for p in root.rglob("*") if p.is_file() and p != root / "manifest.json")
    if any(p.is_symlink() for p in root.rglob("*")):
        raise ValueError("fixture contains a symlink")
    return {p.relative_to(root).as_posix(): sha(p.read_bytes()) for p in paths}


def generate_fixture(capture_root: Path | None = None) -> None:
    inventories = _wheel_inventories(_capture_wheels())
    _check_reference(_identity(), inventories, live=True)
    if capture_root is None:
        inputs = _capture_inputs(RETAINED)
        sources = {name: RETAINED / name for name in {*inputs['baseline']['sha256'], *inputs['raw']}}
    else:
        inputs, sources = _adopt_captures(capture_root)
    encoded_inputs = render(inputs).encode()
    if sha(encoded_inputs) != CAPTURE_INPUTS_SHA256:
        raise ValueError('independent capture input provenance differs')
    manifest = json.loads(render(inputs['baseline']))
    manifest['captures'] = [{key: case[key] for key in ('name', 'path', 'decoded')} for case in inputs['captures']]
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='filegdb-', dir=FIXTURE.parent) as temporary:
        output = Path(temporary)
        for name, digest in {**inputs['baseline']['sha256'], **inputs['raw']}.items():
            content = _retained_bytes(sources[name], digest)
            target = output / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        (output / 'capture-inputs.json').write_bytes(encoded_inputs)
        for case in inputs['captures']:
            (output / case['decoded']).write_text(render(case['layers']))
        for part in ('rows', 'schema'):
            (output / f'temporal-sql.{part}.json').write_text(render(inputs['sql'][part]))
        for entry, model in zip(manifest['databases'], corpus().values(), strict=True):
            path = output / entry['path']
            if _catalog(path) != entry['catalog']:
                raise ValueError('retained baseline catalog differs')
            observed = json.loads((output / entry['decoded']).read_text())
            for layer, expected in zip(model['layers'], observed, strict=True):
                _compare(layer, expected)
                decoder = _unicode_capture if entry['name'] == 'utf16' else _decode
                if decoder(path, layer) != expected:
                    raise ValueError('retained baseline independent re-decode differs')
        _check_captures(inputs, True, output)
        manifest['sha256'] = _files(output)
        (output / 'manifest.json').write_text(render(manifest))
        if FIXTURE.exists():
            shutil.rmtree(FIXTURE)
        for name, content in _directory_bytes(output).items():
            target = FIXTURE / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
    check_fixture()


def check_fixture(verify: bool = False) -> None:
    manifest_cases.check(FIXTURE / "manifest.json", manifest_sets()[FIXTURE])
    manifest = json.loads((FIXTURE / "manifest.json").read_text())
    if set(manifest) != MANIFEST_FIELDS:
        raise ValueError(f"manifest fields differ: {sorted(set(manifest) ^ MANIFEST_FIELDS)}")
    if manifest["generator"] != GENERATOR or any(manifest["reference"].get(k) != v for k, v in PIN.items()):
        raise ValueError("oracle/generator pin differs")
    actual_files = _files(FIXTURE)
    if set(actual_files) != _expected_members():
        raise ValueError("fixture file set differs from the generator corpus")
    _check_reference(manifest["reference"])
    if verify:
        _check_reference(_identity(), live=True)
    if manifest["grid"] != GRID or manifest["sha256"] != actual_files:
        raise ValueError("fixture file membership/hash differs")
    if (FIXTURE / "input-model.json").read_text() != render(corpus()):
        raise InputModelMismatch("original input model differs")
    if manifest["comparison"] != {"coordinate_absolute_tolerance": COORDINATE_ABS_TOLERANCE,
                                   "scalar_and_id": "exact", "temporal_resolution": "millisecond"}:
        raise ValueError("comparison contract differs")
    for entry, (name, model) in zip(manifest["databases"], corpus().items(), strict=True):
        if entry["path"] != f"ordinary/{name}.gdb" or entry["decoded"] != f"{name}.rows.json":
            raise ValueError("database paths differ")
        if entry["layers"] != _layer_manifest(model):
            raise ValueError("logical layer/raw table association differs")
        _check_catalog(model, entry["catalog"])
        if verify:
            current_catalog = _catalog(FIXTURE / entry["path"])
            _check_catalog(model, current_catalog)
            if current_catalog != entry["catalog"]:
                raise ValueError(f"{name}: independent catalog capture differs")
        _check_mutations(FIXTURE / entry["path"], name, entry["mutations"])
        decoded = json.loads((FIXTURE / entry["decoded"]).read_text())
        if len(decoded) != len(model["layers"]):
            raise ValueError("layer membership differs")
        for layer, actual in zip(model["layers"], decoded, strict=True):
            _compare(layer, actual)
            if name == "utf16":
                _check_unicode_failure(actual)
            elif "gdal_export" in actual:
                raise ValueError("unaccounted failed oracle export")
            decoder = _unicode_capture if name == "utf16" else _decode
            if verify and decoder(FIXTURE / entry["path"], layer) != actual:
                raise ValueError(f"{name}/{layer['name']}: independent re-decode differs")
    for entry, (name, spec) in zip(manifest["negatives"], NEGATIVES.items(), strict=True):
        if entry != {"name": name, "path": f"{spec['category']}/{name}.gdb", **spec}:
            raise ValueError("negative classification differs")
        expected = _negative_bytes(_directory_bytes(FIXTURE / "ordinary/utf16-bmp.gdb"), spec["operation"])
        if _directory_bytes(FIXTURE / entry["path"]) != expected:
            raise ValueError("negative raw mutation differs from its independent control")
    inputs = _capture_inputs()
    if manifest["captures"] != [{key: case[key] for key in ("name", "path", "decoded")} for case in inputs["captures"]]:
        raise ValueError("independent capture membership differs")
    _check_captures(inputs, verify)
    print(f"filegdb: {len(manifest['databases'])} baseline databases, {len(manifest['negatives'])} negative probes, "
          f"{len(inputs['captures'])} independent captures and {len(inputs['sql']['rows'])} SQL rows checked"
          + ("; independent re-decode verified" if verify else "; offline"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=["generate", "check", "verify"])
    parser.add_argument("--capture-root", type=Path, help="read-only independent capture bundles for initial adoption")
    args = parser.parse_args()
    if args.capture_root is not None and args.mode != "generate":
        parser.error("--capture-root is only for generate")
    try:
        generate_fixture(args.capture_root) if args.mode == "generate" else check_fixture(args.mode == "verify")
    except (ValueError, KeyError, OSError, struct.error, TypeError) as error:
        parser.exit(1, f"filegdb: {error}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
