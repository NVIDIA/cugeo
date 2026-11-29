#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qualify the implemented fp64 cylindrical CUDA profiles against PROJ."""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import platform
import subprocess
from typing import Any

import cupy as cp
import numpy as np
import pyproj

from cugeo.proj import RowStatus, Transformer, __version__

from ..paths import ROOT, prepare_output
PROFILES = (
    (3857, 85.0511287798066, 20_037_508.342789244, 20_037_508.342789248),
    (3395, 89.0, 20_037_508.342789244, 30_198_185.169876985),
    (4087, 90.0, 20_037_508.342789244, 10_001_965.729312722),
)
RADIUS = 6_378_137.0
TOLERANCE_METRES = 1e-6


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gpu_identity() -> str:
    try:
        return subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,compute_cap,driver_version",
                "--format=csv,noheader",
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "output", nargs="?", default=".local-evidence/cuda-cylindrical-sm89.json"
    )
    parser.add_argument("--random-rows", type=int, default=200_000)
    args = parser.parse_args()
    if args.random_rows < 1:
        parser.error("--random-rows must be positive")
    if tuple(map(int, pyproj.proj_version_str.split(".")[:2])) < (9, 8):
        parser.error("EPSG:1028 qualification requires PROJ 9.8 or newer")

    rng = np.random.default_rng(20_260_912)
    maximum = 0.0
    rows = 0
    counts = {
        name: 0
        for name in (
            "OK",
            "NULL_INPUT",
            "INVALID_INPUT",
            "OUT_OF_DOMAIN",
            "NUMERICAL_FAILURE",
        )
    }
    cases: list[dict[str, Any]] = []
    source_digest = None

    for epsg, latitude_limit, x_limit, y_limit in PROFILES:
        longitude = np.concatenate(
            (
                rng.uniform(-540.0, 540.0, args.random_rows),
                [
                    -540.0,
                    np.nextafter(-540.0, 0.0),
                    -180.0,
                    np.nextafter(-180.0, 0.0),
                    np.nextafter(180.0, 0.0),
                    180.0,
                    np.nextafter(540.0, 0.0),
                    540.0,
                    0.0,
                    0.0,
                ],
            )
        )
        latitude = np.concatenate(
            (
                rng.uniform(-latitude_limit, latitude_limit, args.random_rows),
                [
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    -latitude_limit,
                    latitude_limit,
                ],
            )
        )
        oracle = pyproj.Transformer.from_crs(4326, epsg, always_xy=True)
        expected_x, expected_y = oracle.transform(longitude, latitude)

        forward = Transformer.from_crs(4326, epsg)
        device_x, device_y, forward_status = forward.transform(
            cp.asarray(longitude), cp.asarray(latitude), return_status=True
        )
        actual_x, actual_y, forward_status = (
            cp.asnumpy(device_x),
            cp.asnumpy(device_y),
            cp.asnumpy(forward_status),
        )
        if not np.all(forward_status == RowStatus.OK):
            raise AssertionError(f"EPSG:{epsg} forward returned non-OK rows")
        forward_error = float(
            np.hypot(actual_x - expected_x, actual_y - expected_y).max()
        )

        # Inverse qualification starts from independently generated PROJ
        # projected coordinates. It does not feed cugeo-proj's forward output
        # back into cugeo-proj.
        oracle_inverse = pyproj.Transformer.from_crs(epsg, 4326, always_xy=True)
        expected_lon, expected_lat = oracle_inverse.transform(expected_x, expected_y)
        inverse = Transformer.from_crs(epsg, 4326)
        actual_lon, actual_lat, inverse_status = inverse.transform(
            cp.asarray(expected_x), cp.asarray(expected_y), return_status=True
        )
        actual_lon, actual_lat, inverse_status = (
            cp.asnumpy(actual_lon),
            cp.asnumpy(actual_lat),
            cp.asnumpy(inverse_status),
        )
        if not np.all(inverse_status == RowStatus.OK):
            raise AssertionError(f"EPSG:{epsg} inverse returned non-OK rows")
        delta_lon = (actual_lon - expected_lon + 180.0) % 360.0 - 180.0
        inverse_error = float(
            (
                RADIUS
                * np.hypot(
                    np.deg2rad(delta_lon) * np.cos(np.deg2rad(expected_lat)),
                    np.deg2rad(actual_lat - expected_lat),
                )
            ).max()
        )

        edge_latitude = np.nextafter(latitude_limit, np.inf)
        _, _, edge_status = forward.transform(
            cp.asarray([0.0, np.nan, np.inf, 0.0, 0.0]),
            cp.asarray([0.0, 0.0, 0.0, edge_latitude, 0.0]),
            validity=cp.asarray([True, True, True, True, False]),
            return_status=True,
        )
        edge_status = cp.asnumpy(edge_status)
        expected_status = np.asarray(
            [
                RowStatus.OK,
                RowStatus.INVALID_INPUT,
                RowStatus.INVALID_INPUT,
                RowStatus.OUT_OF_DOMAIN,
                RowStatus.NULL_INPUT,
            ],
            dtype=np.uint8,
        )
        if not np.array_equal(edge_status, expected_status):
            raise AssertionError(f"EPSG:{epsg} row status mismatch: {edge_status}")

        _, _, inverse_edge_status = inverse.transform(
            cp.asarray([0.0, np.nan, np.inf, np.nextafter(x_limit, np.inf), 0.0]),
            cp.asarray([0.0, 0.0, 0.0, 0.0, np.nextafter(y_limit, np.inf)]),
            return_status=True,
        )
        inverse_edge_status = cp.asnumpy(inverse_edge_status)
        inverse_expected_status = np.asarray(
            [
                RowStatus.OK,
                RowStatus.INVALID_INPUT,
                RowStatus.INVALID_INPUT,
                RowStatus.OUT_OF_DOMAIN,
                RowStatus.OUT_OF_DOMAIN,
            ],
            dtype=np.uint8,
        )
        if not np.array_equal(inverse_edge_status, inverse_expected_status):
            raise AssertionError(
                f"EPSG:{epsg} inverse row status mismatch: {inverse_edge_status}"
            )

        for value in forward_status:
            counts[RowStatus(int(value)).name] += 1
        for value in inverse_status:
            counts[RowStatus(int(value)).name] += 1
        for value in edge_status:
            counts[RowStatus(int(value)).name] += 1
        for value in inverse_edge_status:
            counts[RowStatus(int(value)).name] += 1
        profile_maximum = max(forward_error, inverse_error)
        maximum = max(maximum, profile_maximum)
        rows += 2 * longitude.size + edge_status.size + inverse_edge_status.size
        prepared = forward.prepared_explain()
        source_digest = prepared["source_digest"]
        cases.append(
            {
                "epsg": epsg,
                "rows_per_direction": int(longitude.size),
                "forward_maximum_horizontal_error_metres": forward_error,
                "inverse_maximum_physical_error_metres": inverse_error,
                "row_semantics": "pass",
            }
        )

    result = "pass" if maximum <= TOLERANCE_METRES else "fail"
    record = {
        "schema_version": 1,
        "case": {
            "id": "cylindrical-sm89-v2",
            "seed": 20_260_912,
            "profiles": [3857, 3395, 4087],
            "cases": cases,
        },
        "semantics": {
            "requested_crs": "EPSG:4326 <-> EPSG:3857/3395/4087",
            "executed_operation": "three exact method profiles",
            "axis_policy": "always_xy",
            "direction": "bidirectional",
            "dimensions": 2,
        },
        "implementation": {
            "backend": "cuda-c",
            "artifact_id": "cuda-c-cylindrical-fp64-v1",
            "source_digest": source_digest,
            "argument_layout_version": prepared["argument_layout_version"],
        },
        "environment": {
            "os": platform.platform(),
            "gpu": gpu_identity(),
            "proj": pyproj.proj_version_str,
            "package": __version__,
            "cupy": cp.__version__,
        },
        "numerics": {
            "storage": "float64",
            "calculation": "float64",
            "horizontal_tolerance_metres": TOLERANCE_METRES,
            "inverse_comparison": "physical longitude-wrapped displacement",
        },
        "outcomes": {
            "result": result,
            "gpu": "executed",
            "rows": rows,
            "rows_by_status": {key: value for key, value in counts.items() if value},
            "maximum_horizontal_error_metres": maximum,
        },
        "performance": {"measured": False},
        "provenance": {
            "implementation_source": "cugeo-proj CUDA implementation; third-party attribution in THIRD_PARTY_NOTICES.md",
            "fixture_source": "deterministic runtime generation",
            "oracle": f"pyproj/PROJ {pyproj.proj_version_str}",
            "manifest_sha256": sha256(
                ROOT / "artifacts/cuda/cylindrical_manifest.json"
            ),
        },
    }
    output = pathlib.Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    prepare_output(output).write_text(json.dumps(record, indent=2) + "\n")
    print(f"wrote {output}; {rows} rows; maximum error {maximum:.3e} m; {result}")
    return 0 if result == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
