#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate the compact CugeoGeometryCuda Q9 polygon-overlap regression fixture.

Writes `--output`, one row per pair of the Q9 answer `--expected` (a TSV with
`building_1`, `building_2` and `overlap_area`): the pair's keys, the overlap
area's binary64 bits and both buildings' boundaries from `--building-parquet`,
the SpatialBench building table. Beside it, `<output stem>-manifest.json`
(tools/oracle_manifest.py `seal`) records this generator, the fixture's SHA-256,
`derived_from` with the SHA-256 of `--expected`, and `authorship` naming the
building table and its SHA-256; it records no reference, since no reference ran.

    uv run python tools/generate_cugeo_geometry_cuda_q9_overlay_fixture.py \
      --building-parquet "$CUGEO_SF1/building/building.1.parquet" \
      --expected crates/execution/tests/fixtures/spatialbench-q9/sf1-expected.tsv \
      --output backends/cuda/tests/geometry/fixtures/spatialbench-q9-sf1.tsv
"""

from __future__ import annotations

import argparse
import csv
import struct
from pathlib import Path

import pyarrow.parquet as pq

import oracle_manifest

ROOT = Path(__file__).resolve().parents[1]
GENERATOR = "tools/generate_cugeo_geometry_cuda_q9_overlay_fixture.py"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--building-parquet", type=Path, required=True)
    parser.add_argument("--expected", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    with args.expected.open(newline="", encoding="utf-8") as source:
        expected = list(csv.DictReader(source, delimiter="\t"))
    keys = {
        int(row[column])
        for row in expected
        for column in ("building_1", "building_2")
    }
    table = pq.read_table(
        args.building_parquet,
        columns=["b_buildingkey", "b_boundary"],
    )
    boundaries = {
        int(key): boundary.hex()
        for key, boundary in zip(
            table["b_buildingkey"].to_pylist(),
            table["b_boundary"].to_pylist(),
            strict=True,
        )
        if int(key) in keys
    }
    missing = sorted(keys - boundaries.keys())
    if missing:
        raise SystemExit(f"building parquet is missing Q9 keys: {missing}")

    lines = ["building_1\tbuilding_2\toverlap_bits_le\tleft_wkb\tright_wkb"]
    for row in expected:
        left = int(row["building_1"])
        right = int(row["building_2"])
        overlap_bits = struct.pack("<d", float(row["overlap_area"])).hex()
        lines.append(
            f"{left}\t{right}\t{overlap_bits}\t{boundaries[left]}\t{boundaries[right]}"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest = {
        "generator": GENERATOR,
        "authorship": f"SpatialBench SF1 building table {args.building_parquet.name}, "
                      f"SHA-256 {oracle_manifest.digest(args.building_parquet.read_bytes())}",
        "derived_from": oracle_manifest.input_digests([args.expected.resolve().relative_to(ROOT).as_posix()]),
    }
    args.output.with_name(f"{args.output.stem}-manifest.json").write_bytes(
        oracle_manifest.seal(args.output.parent, manifest, [args.output.name]))


if __name__ == "__main__":
    main()
