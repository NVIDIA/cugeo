#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generates multi-file GeoParquet 1.1 datasets and their Arrow-read oracle.

Run from cugeo-geometry/ with `uv run --group benchmark python <this file>`;
`--check` regenerates into a temporary directory and fails unless the
checked-in datasets hold the same rows, schemas and footer metadata and
`expected.inc` is the oracle of the checked-in files.

Every file holds `id` (int64), `name` (UTF-8, nullable) and a WKB geometry
column of Points and Polygons with NULL rows. Each file's `geo` declares the
geometry column with a `bbox` of that file's geometries (GeoParquet 1.1
"bbox"), so the bbox differs between files.

Datasets that open and read every row in file order:

- `bbox_differs/`: four files with `geom`, POINT EMPTY rows and `bounds`, the
  GeoParquet 1.1 covering struct of `geom`. `geo` is a footer key and
  `ARROW:schema` carries no `geo`. `part-2` has no rows and no bbox member;
  `part-3` writes its `geo` with other member order and whitespace.
- `pyarrow_schema_geo/`: three files as `pq.write_table` writes a table whose
  schema metadata holds `geo`, so each file's `ARROW:schema` embeds its own
  bbox, with `name` dictionary-encoded.
- `geopandas_layout/`: a three-row and a four-row file written as geopandas
  1.0.1's `to_parquet` writes them: `pa.Table.from_pandas` records the frame's
  RangeIndex, with the file's row count as its `stop`, in the `pandas` schema
  metadata, and `geo` joins it with a PROJJSON CRS, per-file `geometry_types`
  and `bbox`, and `creator`, over a `geometry` column without a covering.
  geopandas is not in uv.lock, so the generator adds the `geo` it writes; the
  `pandas` value is the locked pyarrow's and pandas'.
- `arrow_schema_trailing_bytes/`: two files whose second `ARROW:schema` holds
  eight zero bytes after the Schema message, which pyarrow ignores.

Each other directory holds two files whose second file differs from the
first in one more respect than its bbox, and the dataset is refused with
CUGEO_GEOMETRY_CUDF_IO_ERROR. Every file opens alone, except the second file of
`invalid_json`, `arrow_schema_not_base64`, `arrow_schema_not_ipc`,
`arrow_type_payload_absent` and the last two `pandas_*` datasets, which are
also refused alone. The `arrow_*` datasets differ only in
`ARROW:schema`: the type of `name` (large_string), the nullability of `id`,
the nullability of the `xmin` child of `bounds`, metadata on the `name`
field, the index type of a dictionary-encoded `name`, the value of a `writer`
schema metadata entry, the CRS of a `geo` that only `ARROW:schema` carries
differently, a missing `ARROW:schema`, an `ARROW:schema` that is not
base64 or not an Arrow IPC Schema message, and one whose `id` field keeps its
type tag without its type payload; pyarrow opens none of the last three files
either. The `pandas_*` datasets are geopandas layout files of
three and four rows, so their RangeIndex bounds differ too, whose second
`pandas` value differs in the metadata of its `name` column entry, in the name
of its RangeIndex (written so), or in naming another column as its
materialized index (both files materialize one); or whose second `pandas`
value holds a RangeIndex without `stop` or is not JSON, also refused alone. Files whose `ARROW:schema` differs
from what pyarrow writes for their table are written with `store_schema=False`
and the value as a footer key, which `schema_value` reproduces byte for byte.

`expected.inc` holds, for each dataset that opens, the rows and every file's
`geo` value as pyarrow reads them, and the refused datasets.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import shutil
import struct
import sys
import tempfile
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
SPDX_HEADER = (
    "// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.",
    "// SPDX-License-Identifier: Apache-2.0", "")
EMPTY = (math.nan, math.nan)
LEAVES = ("xmin", "ymin", "xmax", "ymax")


def point(x, y):
    return struct.pack("<BIdd", 1, 1, x, y)


def rectangle(x0, y0, x1, y1):
    ring = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    return struct.pack("<BIII", 1, 3, 1, len(ring)) + b"".join(struct.pack("<dd", *p) for p in ring)


# (id, name, geometry) with geometry None (NULL), EMPTY, ("point", x, y) or
# ("rectangle", x0, y0, x1, y1).
PART_0 = [
    (1, "a", ("point", 1.0, 2.0)),
    (2, "b", None),
    (3, None, ("rectangle", 2.0, 2.0, 4.0, 5.0)),
    (4, "d", EMPTY),
    (5, "e", ("point", 9.5, 0.25)),
]
PART_1 = [
    (6, "f", ("point", 100.0, 50.0)),
    (7, "g", ("rectangle", 110.0, 40.0, 120.0, 60.0)),
    (6, "f", ("point", 100.0, 50.0)),
    (9, None, None),
]
PART_3 = [
    (10, "j", ("point", -50.0, -10.0)),
    (11, "k", ("rectangle", -45.0, -20.0, -40.0, -15.0)),
    (12, "l", None),
]
# geopandas writes the geometry types each file holds, so every file of a
# dataset that opens holds both.
GEOPANDAS_0 = [
    (1, "a", ("point", 1.0, 2.0)),
    (2, None, ("rectangle", 2.0, 2.0, 4.0, 5.0)),
    (3, "c", None),
]
GEOPANDAS_1 = [
    (4, "d", ("rectangle", 30.0, 40.0, 35.0, 45.0)),
    (5, "e", None),
    (6, None, ("point", 31.0, 41.0)),
    (7, "g", ("point", 32.0, 42.0)),
]
# An abridged PROJJSON of EPSG:4326, the form of geopandas' `crs`.
PROJJSON_4326 = {
    "$schema": "https://proj.org/schemas/v0.7/projjson.schema.json",
    "type": "GeographicCRS",
    "name": "WGS 84",
    "coordinate_system": {
        "subtype": "ellipsoidal",
        "axis": [
            {"name": "Geodetic latitude", "abbreviation": "Lat", "direction": "north", "unit": "degree"},
            {"name": "Geodetic longitude", "abbreviation": "Lon", "direction": "east", "unit": "degree"},
        ],
    },
    "id": {"authority": "EPSG", "code": 4326},
}


def wkb(geometry):
    if geometry is None:
        return None
    if geometry is EMPTY:
        return point(*EMPTY)
    kind, *values = geometry
    return point(*values) if kind == "point" else rectangle(*values)


def bounds(geometry):
    if geometry is None or geometry is EMPTY:
        return None
    kind, *values = geometry
    if kind == "point":
        return (values[0], values[1], values[0], values[1])
    return tuple(values)


def file_bbox(rows):
    boxes = [box for box in (bounds(row[2]) for row in rows) if box is not None]
    if not boxes:
        return None
    return [min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes)]


def declaration(rows):
    column = {
        "encoding": "WKB",
        "geometry_types": ["Point", "Polygon"],
        "crs": {"id": {"authority": "EPSG", "code": 4326}},
        "edges": "planar",
        "covering": {"bbox": {leaf: ["bounds", leaf] for leaf in LEAVES}},
    }
    box = file_bbox(rows)
    if box is not None:
        column["bbox"] = box
    return {"version": "1.1.0", "primary_column": "geom", "columns": {"geom": column}}


def table(rows, id_type=pa.int64(), name_type=pa.string(), name_metadata=None):
    box = pa.struct([(leaf, pa.float64()) for leaf in LEAVES])
    names = [row[1] for row in rows]
    if pa.types.is_dictionary(name_type):
        encoded = pa.array(names, name_type.value_type).dictionary_encode()
        name = pa.DictionaryArray.from_arrays(encoded.indices.cast(name_type.index_type),
                                              encoded.dictionary)
    else:
        name = pa.array(names, name_type)
    columns = {
        "id": pa.array([row[0] for row in rows], id_type),
        "name": name,
        "geom": pa.array([wkb(row[2]) for row in rows], pa.binary()),
        "bounds": pa.array([None if bounds(row[2]) is None else dict(zip(LEAVES, bounds(row[2])))
                            for row in rows], box),
    }
    schema = pa.schema([pa.field(name, column.type, metadata=name_metadata if name == "name" else None)
                        for name, column in columns.items()])
    return pa.table(columns, schema=schema)


def schema_value(schema):
    """The ARROW:schema footer value pyarrow writes for `schema`."""
    return base64.b64encode(schema.serialize().to_pybytes()).decode()


def without_first_type_payload(schema):
    """The ARROW:schema value of `schema` with the Type union payload of its
    first field, and of every field whose vtable pyarrow shares with it, absent
    from that vtable while the type tag stays set."""
    message = bytearray(schema.serialize().to_pybytes())
    assert message[:4] == b"\xff\xff\xff\xff"
    base = 8

    def u32(at):
        return struct.unpack_from("<I", message, base + at)[0]

    def slot(table, index):
        return table - struct.unpack_from("<i", message, base + table)[0] + 4 + 2 * index

    def reference(table, index):
        at = table + struct.unpack_from("<H", message, base + slot(table, index))[0]
        return at + u32(at)

    fields = reference(reference(u32(0), 2), 1)  # Message.header, Schema.fields
    field = fields + 4 + u32(fields + 4)
    assert struct.unpack_from("<H", message, base + slot(field, 3))[0] != 0
    struct.pack_into("<H", message, base + slot(field, 3), 0)  # Field.type
    return base64.b64encode(bytes(message)).decode()


def write(path, rows, geo, arrow_schema=True, **columns):
    """Writes `table(rows, **columns)` with `geo` (a dict, a JSON string, or None
    for no key) as a footer key. `arrow_schema` is True for the ARROW:schema
    pyarrow writes, False for none, or the footer value to write instead."""
    data = table(rows, **columns)
    metadata = {}
    if geo is not None:
        metadata["geo"] = geo if isinstance(geo, str) else json.dumps(geo)
    if isinstance(arrow_schema, str):
        metadata["ARROW:schema"] = arrow_schema
    with pq.ParquetWriter(path, data.schema, compression="NONE",
                          store_schema=arrow_schema is True) as writer:
        if metadata:
            writer.add_key_value_metadata(metadata)
        writer.write_table(data, row_group_size=3)


def opens_in_pyarrow(path):
    try:
        pq.read_metadata(path)
    except (pa.ArrowException, OSError):
        return False
    return True


def write_schema_geo(path, rows, geo, metadata=None, **columns):
    """Writes `table(rows, **columns)` as pq.write_table writes a table whose
    schema metadata is `geo` and `metadata`."""
    data = table(rows, **columns).replace_schema_metadata({**(metadata or {}), "geo": json.dumps(geo)})
    pq.write_table(data, path, compression="NONE", row_group_size=3)


def geopandas_geo(rows):
    return {
        "primary_column": "geometry",
        "columns": {"geometry": {
            "encoding": "WKB",
            "crs": PROJJSON_4326,
            "geometry_types": sorted({"Point" if row[2][0] == "point" else "Polygon"
                                      for row in rows if row[2] is not None}),
            "bbox": file_bbox(rows),
        }},
        "version": "1.0.0",
        "creator": {"library": "geopandas", "version": "1.0.1"},
    }


def write_geopandas(path, rows, index_name=None, materialized=False, pandas=None):
    """Writes `rows` as geopandas 1.0.1's `to_parquet` writes a frame: the schema
    metadata of `pa.Table.from_pandas` with the frame's `geo` added. The frame's
    RangeIndex is named `index_name`; `materialized` gives it a non-range index
    of the row ids instead. `pandas(value)` edits the decoded `pandas` value, or
    returns the text to write in its place."""
    frame = pd.DataFrame({
        "id": pd.array([row[0] for row in rows], dtype="int64"),
        "name": [row[1] for row in rows],
        "geometry": [wkb(row[2]) for row in rows],
    }, index=pd.Index([row[0] for row in rows], dtype="int64") if materialized else None)
    frame.index.name = index_name
    data = pa.Table.from_pandas(frame)
    metadata = dict(data.schema.metadata)
    if pandas is not None:
        value = json.loads(metadata[b"pandas"])
        edited = pandas(value)
        metadata[b"pandas"] = edited if isinstance(edited, str) else json.dumps(value)
    metadata[b"geo"] = json.dumps(geopandas_geo(rows))
    pq.write_table(data.replace_schema_metadata(metadata), path, compression="NONE")


def range_index(path):
    return json.loads(pq.read_schema(path).metadata[b"pandas"])["index_columns"]


def altered(rows, change):
    geo = declaration(rows)
    change(geo, geo["columns"]["geom"])
    return geo


REFUSED = {
    "encoding_differs": lambda root, column: column.update(encoding="point"),
    "geometry_types_differ": lambda root, column: column.update(geometry_types=["Point"]),
    "axes_differ": lambda root, column: column.update(geometry_types=["Point Z", "Polygon Z"]),
    "crs_differs": lambda root, column: column.update(crs={"id": {"authority": "EPSG", "code": 3857}}),
    "edges_differ": lambda root, column: column.update(edges="spherical"),
    "covering_differs": lambda root, column: column.pop("covering"),
    "version_differs": lambda root, column: root.update(version="1.0.0"),
}
# The second file of each, refused also as a dataset of its own.
REFUSED_ALONE = ("arrow_schema_not_base64", "arrow_schema_not_ipc", "arrow_type_payload_absent", "invalid_json",
                 "pandas_not_json", "pandas_range_malformed")


def generate(output: Path) -> None:
    valid = output / "bbox_differs"
    valid.mkdir(parents=True)
    write(valid / "part-0.parquet", PART_0, declaration(PART_0))
    write(valid / "part-1.parquet", PART_1, declaration(PART_1))
    write(valid / "part-2.parquet", [], declaration([]))
    reordered = declaration(PART_3)
    reordered["columns"]["geom"] = dict(reversed(list(reordered["columns"]["geom"].items())))
    write(valid / "part-3.parquet", PART_3, json.dumps(dict(reversed(list(reordered.items()))), indent=2))
    written = pq.read_metadata(valid / "part-0.parquet").metadata[b"ARROW:schema"].decode()
    assert schema_value(table(PART_0).schema) == written, "schema_value is not what pyarrow writes"

    schema_geo = output / "pyarrow_schema_geo"
    schema_geo.mkdir()
    for index, rows in enumerate((PART_0, PART_1, PART_3)):
        write_schema_geo(schema_geo / f"part-{index}.parquet", rows, declaration(rows),
                         name_type=pa.dictionary(pa.int32(), pa.string()))

    trailing = output / "arrow_schema_trailing_bytes"
    trailing.mkdir()
    write(trailing / "part-0.parquet", PART_0, declaration(PART_0))
    write(trailing / "part-1.parquet", PART_1, declaration(PART_1),
          arrow_schema=base64.b64encode(table(PART_1).schema.serialize().to_pybytes() + bytes(8)).decode())

    geopandas = output / "geopandas_layout"
    geopandas.mkdir()
    write_geopandas(geopandas / "part-0.parquet", GEOPANDAS_0)
    write_geopandas(geopandas / "part-1.parquet", GEOPANDAS_1)
    first_index, second_index = (range_index(path) for path in sorted(geopandas.glob("*.parquet")))
    assert first_index != second_index and all(
        len(index) == 1 and index[0]["kind"] == "range" for index in (first_index, second_index))

    def directory(name):
        path = output / name
        path.mkdir()
        return path

    def pair(name, second_geo, first=None, **second):
        path = directory(name)
        write(path / "part-0.parquet", PART_0, declaration(PART_0), **(first or {}))
        write(path / "part-1.parquet", PART_1, second_geo, **second)

    for name, change in REFUSED.items():
        pair(name, altered(PART_1, change))
    box = json.dumps(file_bbox(PART_1))
    text = json.dumps(declaration(PART_1))
    assert text.count(box) == 1
    pair("invalid_json", text.replace(box, box[:-1] + ",]"))
    pair("geo_missing", None)
    pair("parquet_schema_differs", declaration(PART_1), id_type=pa.int32())

    pair("arrow_field_type_differs", declaration(PART_1), name_type=pa.large_string())
    nullable = table(PART_1).schema
    pair("arrow_nullability_differs", declaration(PART_1),
         arrow_schema=schema_value(nullable.set(0, nullable.field("id").with_nullable(False))))
    bounds = nullable.field("bounds").type
    strict_bounds = pa.struct([bounds.field(0).with_nullable(False), *list(bounds)[1:]])
    pair("arrow_child_differs", declaration(PART_1),
         arrow_schema=schema_value(nullable.set(3, nullable.field("bounds").with_type(strict_bounds))))
    pair("arrow_field_metadata_differs", declaration(PART_1), name_metadata={"comment": "part-1"})
    pair("arrow_dictionary_differs", declaration(PART_1),
         first={"name_type": pa.dictionary(pa.int32(), pa.string())},
         name_type=pa.dictionary(pa.int8(), pa.string()))
    pair("arrow_schema_missing", declaration(PART_1), arrow_schema=False)
    pair("arrow_schema_not_base64", declaration(PART_1), arrow_schema="not base64!!")
    pair("arrow_schema_not_ipc", declaration(PART_1),
         arrow_schema=base64.b64encode(b"\xff\xff\xff\xff\x10\x00\x00\x00" + bytes(16)).decode())
    pair("arrow_type_payload_absent", declaration(PART_1),
         arrow_schema=without_first_type_payload(table(PART_1).schema))
    for name in ("arrow_schema_not_base64", "arrow_schema_not_ipc", "arrow_type_payload_absent"):
        assert not opens_in_pyarrow(output / name / "part-1.parquet"), name

    arrow_geo = directory("arrow_geo_differs")
    write_schema_geo(arrow_geo / "part-0.parquet", PART_0, declaration(PART_0))
    other_crs = altered(PART_1, REFUSED["crs_differs"])
    write(arrow_geo / "part-1.parquet", PART_1, declaration(PART_1),
          arrow_schema=schema_value(table(PART_1).schema.with_metadata({"geo": json.dumps(other_crs)})))

    arrow_metadata = directory("arrow_metadata_differs")
    write_schema_geo(arrow_metadata / "part-0.parquet", PART_0, declaration(PART_0), {"writer": "part-0"})
    write_schema_geo(arrow_metadata / "part-1.parquet", PART_1, declaration(PART_1), {"writer": "part-1"})

    def geopandas_pair(name, first=None, **second):
        path = directory(name)
        write_geopandas(path / "part-0.parquet", GEOPANDAS_0, **(first or {}))
        write_geopandas(path / "part-1.parquet", GEOPANDAS_1, **second)

    def column_metadata(value):
        entry = next(column for column in value["columns"] if column["name"] == "name")
        entry["metadata"] = {"source": "part-1"}

    def other_index(value):
        assert value["index_columns"] == ["__index_level_0__"]
        value["index_columns"] = ["id"]

    def without_stop(value):
        del value["index_columns"][0]["stop"]

    geopandas_pair("pandas_columns_differ", pandas=column_metadata)
    geopandas_pair("pandas_index_name_differs", index_name="row")
    geopandas_pair("pandas_index_differs", first={"materialized": True}, materialized=True, pandas=other_index)
    geopandas_pair("pandas_range_malformed", pandas=without_stop)
    geopandas_pair("pandas_not_json", pandas=lambda value: json.dumps(value)[:-1])
    write_oracle(output)


def cxx(value):
    if value is None:
        return "nullptr"
    return json.dumps(value)


# Datasets that open, with their geometry column and whether it has a covering.
# The real writers' datasets come first, so a dataset check that fails on them
# names them.
VALID = (("pyarrow_schema_geo", "geom", True), ("geopandas_layout", "geometry", False),
         ("bbox_differs", "geom", True), ("arrow_schema_trailing_bytes", "geom", True))


def symbol(directory):
    return "k" + "".join(part.capitalize() for part in directory.split("_"))


def write_oracle(output: Path) -> None:
    datasets = []
    for directory, geometry, covering in VALID:
        files = sorted((output / directory).glob("*.parquet"))
        geos = [pq.read_metadata(path).metadata[b"geo"].decode() for path in files]
        rows = []
        for path in files:
            for record in pq.read_table(path, columns=["id", "name", geometry]).to_pylist():
                rows.append((record["id"], record["name"],
                             None if record[geometry] is None else record[geometry].hex()))
        first_file_rows = pq.read_metadata(files[0]).num_rows
        datasets.append((directory, geometry, covering, geos, rows,
                         first_file_rows - 1, len(rows) - first_file_rows))
    valid = {directory for directory, _, _ in VALID}
    refused = sorted(path.name for path in output.iterdir() if path.is_dir() and path.name not in valid)
    lines = [
        *SPDX_HEADER,
        "// Generated by generate.py from the files of this directory as pyarrow",
        f"// {pa.__version__} reads them, written with pandas {pd.__version__}. Do not edit.",
        "#pragma once",
        "",
        "#include <cstddef>",
        "#include <cstdint>",
        "#include <iterator>",
        "",
        "namespace geoparquet_bbox_dataset {",
        "",
        "// One dataset row; nullptr is NULL. geom_hex is the WKB in hex.",
        "struct Row final {",
        "  std::int64_t id;",
        "  char const* name;",
        "  char const* geom_hex;",
        "};",
        "",
    ]
    for directory, _, _, geos, rows, _, _ in datasets:
        name = symbol(directory)
        lines += [
            f"// The `geo` value of each file of {directory}, in dataset (path) order.",
            f"inline constexpr char const* {name}Geo[] = {{",
            *[f"    {cxx(geo)}," for geo in geos],
            "};",
            "",
            f"// Every row of {directory} in dataset order.",
            f"inline constexpr Row {name}Rows[] = {{",
            *[f"    {{{row[0]}, {cxx(row[1])}, {cxx(row[2])}}}," for row in rows],
            "};",
            "",
        ]
    lines += [
        "// A dataset that opens. Its rows project id, name and `geometry`; a",
        "// row-range read of `range_count` rows from `range_first` starts in the",
        "// first file and crosses into the next.",
        "struct Valid final {",
        "  char const* directory;",
        "  char const* geometry;",
        "  bool covering;",
        "  char const* const* geo;",
        "  std::size_t file_count;",
        "  Row const* rows;",
        "  std::size_t row_count;",
        "  std::size_t range_first;",
        "  std::size_t range_count;",
        "};",
        "",
        "inline constexpr Valid kValid[] = {",
    ]
    for directory, geometry, covering, _, _, first, count in datasets:
        name = symbol(directory)
        lines.append(f"    {{{cxx(directory)}, {cxx(geometry)}, {'true' if covering else 'false'}, "
                     f"{name}Geo, std::size({name}Geo), {name}Rows, std::size({name}Rows), "
                     f"{first}, {count}}},")
    lines += [
        "};",
        "",
        "// One refused dataset; `second_opens_alone` is whether its second file",
        "// opens as a dataset of its own (its first file always does).",
        "struct Refused final {",
        "  char const* directory;",
        "  bool second_opens_alone;",
        "};",
        "",
        "inline constexpr Refused kRefused[] = {",
        *[f"    {{{cxx(name)}, {'false' if name in REFUSED_ALONE else 'true'}}}," for name in refused],
        "};",
        "",
        "}  // namespace geoparquet_bbox_dataset",
        "",
    ]
    (output / "expected.inc").write_text("\n".join(lines))


def contents(root: Path) -> dict:
    """Rows, Arrow schema and footer metadata of every dataset file, by path;
    the bytes of a file pyarrow does not open."""
    result = {}
    for path in sorted(root.rglob("*.parquet")):
        if not opens_in_pyarrow(path):
            result[str(path.relative_to(root))] = path.read_bytes()
            continue
        metadata = pq.read_metadata(path)
        result[str(path.relative_to(root))] = (
            pq.read_table(path).to_pylist().__repr__(),
            str(pq.read_schema(path)),
            dict(metadata.metadata or {}),
            [metadata.row_group(index).num_rows for index in range(metadata.num_row_groups)],
        )
    return result


def check(root: Path = HERE) -> list[str]:
    """Every way `root` differs from the generator's output; empty when it is that output."""
    with tempfile.TemporaryDirectory() as scratch:
        fresh = Path(scratch) / "fixture"
        generate(fresh)
        problems = []
        if contents(fresh) != contents(root):
            problems.append("checked-in datasets differ from the generator's")
        checked_in = root / "expected.inc"
        oracle = Path(scratch) / "oracle"
        shutil.copytree(root, oracle, ignore=shutil.ignore_patterns("expected.inc", "*.py", "__pycache__"))
        write_oracle(oracle)
        if not checked_in.exists() or (oracle / "expected.inc").read_text() != checked_in.read_text():
            problems.append("expected.inc is not the oracle of the checked-in files")
        return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    if parser.parse_args().check:
        problems = check()
        for problem in problems:
            print(problem, file=sys.stderr)
        return 1 if problems else 0
    for path in HERE.iterdir():
        if path.is_dir() and path.name != "__pycache__":
            shutil.rmtree(path)
    with tempfile.TemporaryDirectory() as scratch:
        generate(Path(scratch))
        for path in Path(scratch).iterdir():
            shutil.move(str(path), HERE / path.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
