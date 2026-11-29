# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generator of the seeded GeoParquet pilot inputs at 10K, 100K and 1M parcels.

Owns row counts and geometry recipes for supported scales, the seven layers
written at each, and `tests/fixtures/pilot-workflow-scaled-inputs.json`, the
rows and sha256 of every written file. Rows carry stable IDs, scalar payloads
and planar SRID 0 WKB in donor coordinate units. The raw zone and exclusion-zone
rings may self-cross. `rows` uses the stored SQL
`ST_MakeValid` result (Polygon or MultiPolygon) from
`tests/fixtures/pilot-workflow-input-repairs/repairs.parquet`, and refuses a
self-crossing ring that file does not repair. Nothing here runs PostgreSQL.

From `cugeo-geometry`:

    uv run python tools/pilot_workflow_input_scale.py materialize --root DIR [--scale N]...
    uv run python tools/pilot_workflow_input_scale.py check --root DIR [--scale N]...
    uv run python tools/pilot_workflow_input_scale.py record [--scale N]...

`materialize` writes `DIR/<scale>/<layer>.parquet` for each layer of each scale
(default: all of `SCALES`) in `schema(layer, repaired_scale=True)`, and two runs
write identical bytes under the pinned pyarrow. `check` exits non-zero unless
each `DIR/<scale>` holds exactly those seven files, with `counts(scale)` rows,
that schema and the recorded sha256. `record` rewrites the recorded rows and
sha256 of the given scales; run it after a change to the recipes or the repairs.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import itertools
import json
import math
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import pilot_workflow_inputs as inputs

SCALES = (10_000, 100_000, 1_000_000)
SEEDS = {"zones": 21, "exclusion_zones": 50, "transit": 51}
REPAIRED = ("zones", "exclusion_zones")
REPAIRS = inputs.ROOT / "tests/fixtures/pilot-workflow-input-repairs/repairs.parquet"
RECORD = inputs.ROOT / "tests/fixtures/pilot-workflow-scaled-inputs.json"
CHUNK = 65_536


def counts(scale: int) -> dict[str, int]:
    """Seven base-layer row counts for a supported seeded parcel scale."""
    if type(scale) is not int or scale not in SCALES:
        raise ValueError(f"scale must be one of {SCALES}")
    return {"parcels": scale, "zones": scale // 100, "buildings": scale,
            "exclusion_zones": scale // 20, "transit": scale // 5,
            "network": scale // 10, "admin_boundary": 1}


def _grid(count: int):
    side = math.ceil(math.sqrt(count))
    axis = np.linspace(0.0, 1000.0, side + 1)
    for index in range(count):
        row, col = divmod(index, side)
        yield inputs._square(float(axis[col]), float(axis[row]),
                             float(axis[col + 1]), float(axis[row + 1]))


def _clusters(count: int, seed: int, clusters: int):
    rng = np.random.default_rng(seed)
    cx = rng.uniform(0.0, 1000.0, clusters)
    cy = rng.uniform(0.0, 1000.0, clusters)
    picks = rng.integers(0, clusters, count)
    xs = np.clip(cx[picks] + rng.normal(0.0, 1000.0 / 30.0, count), 0.0, 1000.0)
    ys = np.clip(cy[picks] + rng.normal(0.0, 1000.0 / 30.0, count), 0.0, 1000.0)
    return zip(xs, ys)


def _convex(count: int, seed: int, clusters: int):
    rng = np.random.default_rng(seed)
    radius = 1000.0 / max(math.ceil(math.sqrt(count)) * 3, 2)
    for cx, cy in _clusters(count, seed, clusters):
        angles = np.sort(rng.uniform(0.0, 2 * math.pi, 8))
        scales = rng.uniform(0.5, 1.0, 8)
        ring = [(float(cx + radius * scale * math.cos(angle)),
                 float(cy + radius * scale * math.sin(angle)))
                for angle, scale in zip(angles, scales)]
        yield inputs.wkb.polygon([ring + [ring[0]]])


def _network(count: int):
    side = math.ceil(math.sqrt(count))
    axis = np.linspace(0.0, 1000.0, side + 1)
    for index in range(count):
        position = float(axis[index // 2 % (side + 1)])
        yield (inputs.wkb.line([(0.0, position), (1000.0, position)]) if index % 2 == 0
               else inputs.wkb.line([(position, 0.0), (position, 1000.0)]))


def _admin() -> bytes:
    ring = []
    for index in range(24):
        angle = math.pi * index / 12
        radius = 80.0 if index % 2 else 200.0
        ring.append((500.0 + radius * math.cos(angle), 500.0 + radius * math.sin(angle)))
    return inputs.wkb.polygon([ring + [ring[0]]])


def source_rows(layer: str, scale: int):
    """Yield ordered donor-coordinate rows. Polygon rings may need ST_MakeValid."""
    if layer not in inputs.LAYERS:
        raise ValueError("unknown pilot source layer")
    count = counts(scale)[layer]
    geometries = {
        "parcels": lambda: _grid(count), "buildings": lambda: _grid(count),
        "zones": lambda: _convex(count, SEEDS["zones"], 4),
        "exclusion_zones": lambda: _convex(count, SEEDS["exclusion_zones"], 6),
        "transit": lambda: (inputs.wkb.point((float(x), float(y))) for x, y in
                           _clusters(count, SEEDS["transit"], 8)),
        "network": lambda: _network(count), "admin_boundary": lambda: iter([_admin()]),
    }[layer]()
    key, payload, _ = inputs.LAYERS[layer]
    for index, geometry in enumerate(geometries):
        row = {key: index, "geometry": geometry}
        if payload:
            row[payload[0]] = ("Region A" if layer == "admin_boundary" else
                               index % (4 if layer == "zones" else 3))
        yield row


@functools.cache
def stored_repairs() -> dict:
    """Stored SQL repairs as {(scale, layer): {source_id: (raw sha256, repaired WKB)}}.

    ValueError on a repair of a layer other than `REPAIRED`, of a scale other than `SCALES`, or
    whose geometry is neither a little-endian Polygon nor MultiPolygon.
    """
    table = pq.read_table(REPAIRS)
    repairs: dict = {}
    for size, layer, key, raw_sha256, wkb in zip(*(table.column(name).to_pylist() for name in (
            "scale", "layer", "source_id", "raw_sha256", "repaired"))):
        if (layer not in REPAIRED or size not in SCALES
                or wkb[:5] not in (b"\x01\x03\x00\x00\x00", b"\x01\x06\x00\x00\x00")
                or key in repairs.get((size, layer), ())):
            raise ValueError(f"{REPAIRS}: unusable repair of {layer} {key} at {size}")
        repairs.setdefault((size, layer), {})[key] = (raw_sha256, wkb)
    return repairs


def _self_crossing(polygon: bytes) -> bool:
    """Whether two non-adjacent edges of a one-ring Polygon WKB properly cross."""
    (count,) = struct.unpack_from("<I", polygon, 9)
    flat = struct.unpack_from(f"<{2 * count}d", polygon, 13)
    points = list(zip(flat[0::2], flat[1::2]))
    edges = list(zip(points, points[1:]))

    def side(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    for i, (a, b) in enumerate(edges):
        for j in range(i + 2, len(edges) - (i == 0)):
            c, d = edges[j]
            if side(a, b, c) * side(a, b, d) < 0 and side(c, d, a) * side(c, d, b) < 0:
                return True
    return False


def rows(layer: str, scale: int):
    """Yield the rows of `source_rows` with each stored repair in place of its raw geometry.

    ValueError when a stored repair belongs to another raw row, names a row the layer lacks,
    or when a zone or exclusion-zone ring that self-crosses has no stored repair.
    """
    repairs = stored_repairs().get((scale, layer), {})
    key = inputs.LAYERS.get(layer, (None,))[0]
    used = 0
    for row in source_rows(layer, scale):
        if layer in REPAIRED:
            stored = repairs.get(row[key])
            if stored is not None:
                if hashlib.sha256(row["geometry"]).hexdigest() != stored[0]:
                    raise ValueError(f"{layer} {row[key]} at {scale}: the repair is of another raw row")
                row = {**row, "geometry": stored[1]}
                used += 1
            elif _self_crossing(row["geometry"]):
                raise ValueError(f"{layer} {row[key]} at {scale}: a self-crossing ring has no stored repair")
        yield row
    if used != len(repairs):
        raise ValueError(f"{layer} at {scale}: {len(repairs) - used} stored repairs name rows it lacks")


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(root: Path, scale: int) -> dict:
    """Write the seven layers of `scale` under `root/<scale>`; {layer: {"rows", "sha256"}}."""
    directory = root / str(scale)
    directory.mkdir(parents=True, exist_ok=True)
    written = {}
    for layer in inputs.LAYERS:
        path = directory / f"{layer}.parquet"
        schema = inputs.schema(layer, repaired_scale=True)
        count = 0
        with pq.ParquetWriter(path, schema) as writer:
            for chunk in itertools.batched(rows(layer, scale), CHUNK):
                writer.write_table(pa.Table.from_pylist(list(chunk), schema=schema))
                count += len(chunk)
        written[layer] = {"rows": count, "sha256": _digest(path)}
    return written


def _recorded() -> dict:
    return json.loads(RECORD.read_text())


def check(root: Path, scale: int) -> None:
    """ValueError unless `root/<scale>` holds exactly the seven layer files, each with
    `counts(scale)` rows, its schema and the recorded sha256."""
    recorded = _recorded()
    if recorded["pyarrow"] != pa.__version__:
        raise ValueError(f"{RECORD} records pyarrow {recorded['pyarrow']}, this is {pa.__version__}")
    directory = root / str(scale)
    expected = counts(scale)
    if not directory.is_dir() or {p.name for p in directory.iterdir()} != {
            f"{layer}.parquet" for layer in inputs.LAYERS}:
        raise ValueError(f"{directory}: not exactly the seven layer files")
    for layer, count in expected.items():
        path = directory / f"{layer}.parquet"
        info = recorded["scales"][str(scale)][layer]
        parquet = pq.ParquetFile(path)
        if (not parquet.schema_arrow.equals(inputs.schema(layer, repaired_scale=True), check_metadata=True)
                or parquet.metadata.num_rows != count or info["rows"] != count):
            raise ValueError(f"{path}: rows or schema differ from the seeded {layer} layer at {scale}")
        if _digest(path) != info["sha256"]:
            raise ValueError(f"{path}: sha256 differs from the recorded {info['sha256']}")


def record(scales) -> None:
    """Rewrite the recorded rows and sha256 of `scales` from a fresh write."""
    recorded = _recorded() if RECORD.exists() else {"scales": {}}
    recorded["pyarrow"] = pa.__version__
    with tempfile.TemporaryDirectory() as root:
        for scale in scales:
            recorded["scales"][str(scale)] = write(Path(root), scale)
    recorded["scales"] = dict(sorted(recorded["scales"].items(), key=lambda item: int(item[0])))
    RECORD.write_text(json.dumps(recorded, indent=1, sort_keys=True) + "\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["materialize", "check", "record"])
    parser.add_argument("--root", type=Path)
    parser.add_argument("--scale", type=int, action="append", choices=SCALES)
    arguments = parser.parse_args(argv)
    if (arguments.mode == "record") == (arguments.root is not None):
        parser.error("record takes no --root; materialize and check need one")
    for size in arguments.scale or SCALES:
        if arguments.mode == "record":
            record([size])
        elif arguments.mode == "materialize":
            print(json.dumps({str(size): write(arguments.root, size)}, sort_keys=True))
        else:
            check(arguments.root, size)
            print(f"{arguments.root / str(size)}: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
