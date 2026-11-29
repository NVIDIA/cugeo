#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qualify every registry 2D projection profile through the public CUDA API.

The registry supplies profiles and implementation limits for corpus construction.
Sample coverage does not define PROJ computational acceptance. Forward expected
coordinates come from pyproj/PROJ. Inverse inputs are independently generated
geographic coordinates projected by PROJ, then compared with a separately
constructed inverse PROJ transformer. Planned profiles that cugeo-proj does not
yet lower remain explicit ``unsupported`` records.

Typical use::

    CUGEO_PROJ_LIBRARY=target/release/libcugeo_proj.so \
      PYTHONPATH=. python3 tools/qualify_native_profiles.py \
      --output .local-evidence/native-profiles.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import platform
import subprocess
import sys
import uuid
from collections import Counter
from typing import Any, Sequence

import numpy as np

from ...evidence.device_identity import cuda_runtime_lane
from ...paths import ROOT, prepare_output
from ...registry.operations import iter_2d_profiles
from ..identity import (
    NATIVE_PROFILES_GENERATOR,
    QualificationError,
    built_library_identity,
    release_source_paths,
    sha256_file,
    source_bundle_identity,
)
from .evaluate import _aggregate_direction, qualify_pair
from .pairs import (
    DEFAULT_RANDOM_ROWS,
    DEFAULT_REGISTRY,
    DEFAULT_SEED,
    ONE_MICROMETRE,
    concrete_pairs,
    load_registry,
)


def _git_head() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None


def _git_status() -> str | None:
    try:
        return subprocess.run(
            ["git", "status", "--short", "--untracked-files=all"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None


def _canonical_device_uuid(cp: Any, device_id: int) -> str:
    getter = getattr(cp.cuda.runtime, "deviceGetUuid", None)
    if getter is not None:
        raw = getter(device_id)
    else:
        from cuda.bindings import driver

        (result,) = driver.cuInit(0)
        if int(result) != 0:
            raise QualificationError(
                f"cuInit failed while reading device UUID: {result}"
            )
        result, device = driver.cuDeviceGet(device_id)
        if int(result) != 0:
            raise QualificationError(
                f"cuDeviceGet failed while reading device UUID: {result}"
            )
        result, cuda_uuid = driver.cuDeviceGetUuid(device)
        if int(result) != 0:
            raise QualificationError(f"cuDeviceGetUuid failed: {result}")
        raw = bytes(cuda_uuid.bytes)
    if isinstance(raw, str):
        return str(uuid.UUID(raw.removeprefix("GPU-")))
    try:
        value = bytes((int(byte) & 0xFF for byte in raw))
    except (TypeError, ValueError) as error:
        raise QualificationError("CUDA returned an unreadable device UUID") from error
    if len(value) != 16:
        raise QualificationError(
            f"CUDA returned a {len(value)}-byte device UUID instead of 16 bytes"
        )
    return str(uuid.UUID(bytes=value))


def environment_identity(cp: Any, pyproj: Any, cugeo_proj: Any) -> dict[str, Any]:
    device = cp.cuda.Device()
    lane = cuda_runtime_lane(cp)
    database_version = None
    try:
        database_version = pyproj.database.get_database_metadata("EPSG.VERSION")
    except Exception:
        pass
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "cugeo_proj": cugeo_proj.__version__,
        "cupy": cp.__version__,
        "pyproj": pyproj.__version__,
        "proj": pyproj.proj_version_str,
        "proj_database": database_version,
        "cuda": {
            "device_ordinal": int(device.id),
            "device_uuid": lane["device_uuid"],
            "device_uuid_source": "cudaDeviceGetUuid",
            "name": lane["device_name"],
            "compute_capability": lane["compute_capability"],
            "multiprocessors": lane["multiprocessors"],
            "total_global_memory_bytes": lane["total_global_memory_bytes"],
            "driver_version": lane["driver_version"],
            "runtime_version": lane["runtime_version"],
            "stream": "non-blocking non-default caller stream",
        },
    }


def _parse_profiles(value: str) -> set[str] | None:
    values = {item.strip() for item in value.split(",") if item.strip()}
    if not values or values == {"all"}:
        return None
    if "all" in values:
        raise argparse.ArgumentTypeError("'all' cannot be combined with profile IDs")
    return values


def _positive_integer(value: str) -> int:
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=pathlib.Path, default=DEFAULT_REGISTRY)
    parser.add_argument(
        "--output",
        default="-",
        help="JSON output path, or '-' for stdout (default: stdout)",
    )
    parser.add_argument("--profiles", type=_parse_profiles, default=None)
    parser.add_argument(
        "--random-rows", type=_positive_integer, default=DEFAULT_RANDOM_ROWS
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--strict-all",
        action="store_true",
        help="return failure while any registry profile remains unsupported",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    registry_path = args.registry.resolve()
    registry = load_registry(registry_path)
    discovered = list(iter_2d_profiles(registry, args.profiles))
    if args.profiles is not None:
        found = {profile["id"] for _, profile in discovered}
        missing = sorted(args.profiles - found)
        if missing:
            raise QualificationError(f"unknown profile IDs: {', '.join(missing)}")

    try:
        import cupy as cp
        import pyproj

        import cugeo.proj as cugeo_proj
    except ImportError as error:
        raise QualificationError(
            "install the test dependencies and run with PYTHONPATH=."
        ) from error

    pyproj.network.set_network_enabled(active=False)
    try:
        cp.cuda.Device().use()
        stream = cp.cuda.Stream(non_blocking=True)
        environment = environment_identity(cp, pyproj, cugeo_proj)
    except Exception as error:
        raise QualificationError(f"CUDA environment unavailable: {error}") from error

    profile_records = []
    for family, profile in discovered:
        tolerance = min(
            registry["coordinate_contract"]["maximum_horizontal_error_metres"],
            profile["numerical_budget"]["target_horizontal_metres"],
        )
        directions = {}
        for direction in profile.get("directions", []):
            pairs = concrete_pairs(family, profile, direction)
            pair_results = [
                qualify_pair(
                    pair,
                    args.random_rows,
                    args.seed,
                    tolerance,
                    cugeo_proj,
                    pyproj,
                    cp,
                    stream,
                )
                for pair in pairs
            ]
            directions[direction] = _aggregate_direction(profile, pair_results)
        profile_records.append(
            {
                "family": family,
                "profile_id": profile["id"],
                "registry_status": profile.get("status"),
                "scope": profile.get("scope"),
                "source": profile.get("source"),
                "target": profile.get("target", profile.get("targets")),
                "horizontal_tolerance_metres": tolerance,
                "directions": directions,
            }
        )

    direction_results = [
        result
        for profile in profile_records
        for result in profile["directions"].values()
    ]
    cuda_source_digests = {
        pair.get("prepared_identity", {}).get("source_digest")
        for profile in profile_records
        for direction in profile["directions"].values()
        for pair in direction.get("pairs", [])
        if isinstance(pair.get("prepared_identity"), dict)
        and isinstance(pair["prepared_identity"].get("source_digest"), str)
    }
    if len(cuda_source_digests) != 1:
        raise QualificationError(
            "public prepared operations did not report one CUDA source identity"
        )
    result_counts = Counter(item["result"] for item in direction_results)
    if result_counts["fail"]:
        overall = "fail"
    elif any(result != "pass" for result, count in result_counts.items() if count):
        overall = "partial"
    else:
        overall = "pass"
    record = {
        "schema_version": 1,
        "case": {
            "id": "native-2d-profiles-cuda-v1",
            "generator": "tools/qualify_native_profiles.py",
            "coverage_scope": "implementation-limit-samples",
            "seed": args.seed,
            "random_rows_per_concrete_pair": args.random_rows,
            "categories": [
                "independent-proj-forward",
                "independently-generated-projected-inputs",
                "independent-analytic-pole-anchors",
                "inverse-forward-residuals",
                "curved-outline-boundaries",
                "domain-boundaries",
                "adjacent-floats",
                "nonfinite",
                "huge-finite",
                "null-precedence",
                "mixed-status",
                "nondefault-stream",
            ],
        },
        "source_identity": {
            "git_head": _git_head(),
            "git_status": _git_status(),
            "registry_path": str(registry_path),
            "registry_sha256": sha256_file(registry_path),
            "generator_sha256": sha256_file(pathlib.Path(__file__)),
            "cuda_source_sha256": next(iter(cuda_source_digests)),
            "source_bundle": source_bundle_identity(
                release_source_paths(NATIVE_PROFILES_GENERATOR)
            ),
            "library": built_library_identity(),
        },
        "environment": environment,
        "numerics": {
            "storage": "float64",
            "calculation": "float64",
            "maximum_horizontal_error_metres": ONE_MICROMETRE,
            "forward_metric": "projected ordinate difference converted to metres; nonpolar ellipsoidal LAEA uses cancellation-free analytic anchors within 2 degrees of both poles",
            "inverse_metric": "target-geographic ellipsoid geodesic distance with a pole-safe local angular fallback; nonpolar ellipsoidal LAEA analytically inverts rounded binary64 polar-cap inputs; world curved-outline profiles use independent forward-projection residuals and analytic cut anchors",
            "status_comparison_precedes_coordinate_comparison": True,
            "oracle": "independent pyproj/PROJ transformation selected with allow_ballpark=False and network disabled, plus explicit analytic anchors where a recorded PROJ polar failure makes that transform unreliable",
        },
        "outcomes": {
            "result": overall,
            "profiles": len(profile_records),
            "directions": len(direction_results),
            "directions_by_result": dict(sorted(result_counts.items())),
            "rows": sum(item["rows"] for item in direction_results),
            "comparison_rows": sum(
                item["comparison_rows"] for item in direction_results
            ),
            "maximum_horizontal_error_metres": max(
                (
                    item["maximum_horizontal_error_metres"]
                    for item in direction_results
                    if item["maximum_horizontal_error_metres"] is not None
                ),
                default=None,
            ),
            "oracle_finding_count": sum(
                item.get("oracle_finding_count", 0) for item in direction_results
            ),
            "performance": {"measured": False},
        },
        "profiles": profile_records,
    }

    rendered = json.dumps(record, indent=2, sort_keys=True) + "\n"
    if args.output == "-":
        sys.stdout.write(rendered)
    else:
        output = pathlib.Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        prepare_output(output).write_text(rendered)
        print(
            f"wrote {output}; {record['outcomes']['rows']} rows; result {overall}",
            file=sys.stderr,
        )
    if overall == "fail" or (args.strict_all and overall != "pass"):
        return 1
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except QualificationError as error:
        print(f"qualification error: {error}", file=sys.stderr)
        raise SystemExit(2) from error
