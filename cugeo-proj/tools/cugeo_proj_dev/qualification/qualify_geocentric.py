#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qualify every public geocentric CUDA profile against an independent PROJ oracle.

The record covers EPSG:4979 <-> EPSG:4978 and the explicit height-zero
EPSG:4326, EPSG:3857, and EPSG:32631 -> EPSG:4978 profiles.  Qualification is
refused for a dirty source tree so a result can be bound to exact committed
source and shared-library bytes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys
from typing import Any

from ..corpus.geocentric_workloads import SEED, TOLERANCE_METRES, geographic_corpus
from ..evidence.device_identity import cuda_runtime_lane


from ..paths import ROOT, prepare_output
from .identity import (
    GEOCENTRIC_GENERATOR,
    QualificationError,
    loaded_library_identity,
    release_source_paths,
    source_bundle_identity,
)
SCHEMA = ROOT / "schemas/geocentric-qualification.schema.json"
PROFILE_IDS = (
    "epsg-4979-to-epsg-4978",
    "epsg-4326-height-zero-to-epsg-4978",
    "epsg-3857-height-zero-to-epsg-4978",
    "epsg-32631-height-zero-to-epsg-4978",
)
ARTIFACTS = {
    PROFILE_IDS[0]: ["cuda-c-geocentric-fp64-v1"],
    PROFILE_IDS[1]: ["cuda-c-geocentric-fp64-v1"],
    PROFILE_IDS[2]: [
        "cuda-c-cylindrical-fp64-v1",
        "cuda-c-geocentric-fp64-v1",
    ],
    PROFILE_IDS[3]: [
        "cuda-c-poder-engsager6-v2",
        "cuda-c-geocentric-fp64-v1",
    ],
}


def _git(arguments: list[str]) -> str:
    import subprocess

    try:
        return subprocess.run(
            ["git", *arguments],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        raise QualificationError(f"git identity unavailable: {error}") from error


def _sha256(path: pathlib.Path) -> str:
    if not path.is_file():
        raise QualificationError(f"required file is missing: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _validate_manifest_sources(manifest: dict[str, Any]) -> None:
    sources = manifest.get("sources")
    if not isinstance(sources, list) or not sources:
        raise QualificationError("geocentric manifest has no source inventory")
    for member in sources:
        if not isinstance(member, dict) or set(member) != {"path", "sha256"}:
            raise QualificationError("geocentric manifest has an invalid source member")
        path = ROOT / str(member["path"])
        if _sha256(path) != member["sha256"]:
            raise QualificationError(
                f"geocentric manifest source digest differs for {member['path']}"
            )
    observed = hashlib.sha256()
    for member in sources:
        observed.update(member["path"].encode())
        observed.update(b"\0")
        observed.update((ROOT / member["path"]).read_bytes())
        observed.update(b"\0")
    if observed.hexdigest() != manifest.get("combined_source_sha256"):
        raise QualificationError("geocentric manifest combined source digest differs")


def _embedded_runtime_identity(cugeo_proj: Any) -> dict[str, str]:
    transformer = cugeo_proj.Transformer.from_crs(4326, 3857)
    try:
        plan = transformer.explain()
        prepared = transformer.prepared_explain()
    finally:
        transformer.close()
    identity = {
        "cuda_source_sha256": prepared.get("source_digest", ""),
        "registry_sha256": plan.get("semantic_registry_digest", ""),
    }
    if any(
        len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
        for value in identity.values()
    ):
        raise QualificationError(
            "loaded library did not expose valid embedded source digests"
        )
    return identity


def _runtime(library: pathlib.Path, device: int) -> tuple[Any, Any, Any, Any]:
    os.environ["CUGEO_PROJ_LIBRARY"] = str(library.resolve(strict=True))
    try:
        import cupy as cp
        import numpy as np
        import pyproj
        import cugeo.proj as cugeo_proj
    except Exception as error:
        raise QualificationError(f"runtime dependency unavailable: {error}") from error
    try:
        cp.cuda.Device(device).use()
        cp.cuda.runtime.free(0)
    except Exception as error:
        raise QualificationError(f"CUDA device unavailable: {error}") from error
    pyproj.network.set_network_enabled(False)
    return np, cp, pyproj, cugeo_proj


def _rows_by_status(np: Any, values: Any) -> dict[str, int]:
    return {str(code): int(np.count_nonzero(values == code)) for code in range(5)}


def _require_quiet_nan_failures(
    np: Any, coordinates: tuple[Any, ...], status: Any
) -> None:
    failed = status != 0
    for coordinate in coordinates:
        bits = np.asarray(coordinate[failed], dtype=np.float64).view(np.uint64)
        exponent = bits & np.uint64(0x7FF0000000000000)
        mantissa = bits & np.uint64(0x000FFFFFFFFFFFFF)
        quiet = bits & np.uint64(0x0008000000000000)
        if not np.all(
            (exponent == np.uint64(0x7FF0000000000000)) & (mantissa != 0) & (quiet != 0)
        ):
            raise QualificationError("a failed CUDA row did not produce quiet NaNs")


def _execute(
    np: Any,
    cp: Any,
    cugeo_proj: Any,
    source: int,
    target: int,
    inputs: tuple[Any, ...],
    validity: Any,
) -> tuple[tuple[Any, Any, Any], Any, dict[str, Any], dict[str, Any]]:
    transformer = cugeo_proj.GeocentricTransformer.from_crs(source, target)
    stream = cp.cuda.Stream(non_blocking=True)
    try:
        with stream:
            device_inputs = tuple(
                cp.asarray(value, dtype=cp.float64) for value in inputs
            )
            device_validity = cp.asarray(validity, dtype=cp.bool_)
        execution = transformer.transform_device(
            *device_inputs, validity=device_validity, stream=stream
        )
        try:
            result = execution.wait()
            coordinates = tuple(cp.asnumpy(value) for value in result[:3])
            status = cp.asnumpy(result[3])
        finally:
            execution.close()
        return (
            coordinates,
            status,
            transformer.explain(),
            transformer.prepared_explain(),
        )
    finally:
        transformer.close()


def _append_hard_rows(
    np: Any, values: tuple[Any, ...], hard: tuple[Any, ...]
) -> tuple[Any, ...]:
    return tuple(
        np.concatenate(
            (np.asarray(value, dtype=np.float64), np.asarray(extra, dtype=np.float64))
        )
        for value, extra in zip(values, hard, strict=True)
    )


def _reference(
    np: Any,
    pyproj: Any,
    cugeo_proj: Any,
    source: int,
    target: int,
    inputs: tuple[Any, ...],
    validity: Any,
) -> tuple[tuple[Any, ...], Any]:
    """Return raw PROJ coordinates and statuses mapped by the native host profile."""
    transformer = cugeo_proj.GeocentricTransformer.from_crs(source, target)
    try:
        if (
            transformer.explain()["proj_selection"]["proj_version"]
            != pyproj.proj_version_str
        ):
            raise QualificationError("host domain owner and oracle PROJ versions differ")
        mapped = transformer.transform(*inputs, validity=validity, return_status=True)
    finally:
        transformer.close()
    oracle = pyproj.Transformer.from_crs(source, target, always_xy=True)
    ordinates = inputs if len(inputs) == 3 else (*inputs, np.zeros_like(inputs[0]))
    raw = tuple(np.asarray(value) for value in oracle.transform(*ordinates))
    return raw, mapped[3]


def _case(
    np: Any,
    cp: Any,
    pyproj: Any,
    cugeo_proj: Any,
    profile_id: str,
    source: int,
    target: int,
    direction: str,
    success_inputs: tuple[Any, ...],
    hard_inputs: tuple[Any, ...],
) -> dict[str, Any]:
    inputs = _append_hard_rows(np, success_inputs, hard_inputs)
    validity = np.ones(inputs[0].size, dtype=np.bool_)
    validity[-1] = False
    raw_reference, expected_status = _reference(
        np, pyproj, cugeo_proj, source, target, inputs, validity
    )
    actual, status, explain, prepared = _execute(
        np, cp, cugeo_proj, source, target, inputs, validity
    )
    if not np.array_equal(status, expected_status):
        mismatch = int(np.count_nonzero(status != expected_status))
        raise QualificationError(
            f"{profile_id}/{direction} has {mismatch} status mismatches"
        )
    _require_quiet_nan_failures(np, actual, status)

    admitted = expected_status == 0
    comparison_rows = int(np.count_nonzero(admitted))
    if comparison_rows == 0:
        raise QualificationError(f"{profile_id}/{direction} compared no admitted rows")
    reference = tuple(value[admitted] for value in raw_reference)
    reconstructed = tuple(value[admitted] for value in actual)
    if direction == "inverse":
        oracle_forward = pyproj.Transformer.from_crs(4979, 4978, always_xy=True)
        reconstructed = oracle_forward.transform(*reconstructed)
        reference = oracle_forward.transform(*reference)
    residual = np.sqrt(
        sum(
            (np.asarray(reconstructed[index]) - np.asarray(reference[index])) ** 2
            for index in range(3)
        )
    )
    maximum_error = float(np.max(residual, initial=0.0))
    if not np.isfinite(maximum_error) or maximum_error > TOLERANCE_METRES:
        raise QualificationError(
            f"{profile_id}/{direction} maximum ECEF error {maximum_error:.17g} m exceeds {TOLERANCE_METRES:.17g} m"
        )
    if prepared.get("artifact_id") != "cuda-c-geocentric-fp64-v1":
        raise QualificationError(
            f"{profile_id}/{direction} selected the wrong CUDA artifact"
        )
    return {
        "operation_id": f"geocentric:{profile_id}",
        "profile": profile_id,
        "direction": direction,
        "dimensions": len(success_inputs),
        "implementation": "native-fp64",
        "cuda_artifacts": ARTIFACTS[profile_id],
        "argument_layout_version": 1,
        "rows": int(inputs[0].size),
        "comparison_rows": comparison_rows,
        "rows_by_status": _rows_by_status(np, status),
        "maximum_ecef_error_metres": maximum_error,
        "semantic_fingerprint": explain["semantic_fingerprint"],
        "prepared_source_digest": prepared["source_digest"],
        "result": "pass",
    }


def run_cases(
    np: Any, cp: Any, pyproj: Any, cugeo_proj: Any, random_rows: int
) -> list[dict[str, Any]]:
    longitude, latitude, height = geographic_corpus(np, random_rows)
    geographic_oracle = pyproj.Transformer.from_crs(4979, 4978, always_xy=True)
    ecef = geographic_oracle.transform(longitude, latitude, height)

    def next_up(value: float) -> Any:
        return np.nextafter(value, np.inf)

    def next_down(value: float) -> Any:
        return np.nextafter(value, -np.inf)

    cases = [
        _case(
            np,
            cp,
            pyproj,
            cugeo_proj,
            PROFILE_IDS[0],
            4979,
            4978,
            "forward",
            (longitude, latitude, height),
            (
                [np.nan, 0.0, 0.0, np.nan],
                [0.0, next_up(90.0), 0.0, np.nan],
                [0.0, 0.0, next_up(200_000.0), np.nan],
            ),
        ),
        _case(
            np,
            cp,
            pyproj,
            cugeo_proj,
            PROFILE_IDS[0],
            4978,
            4979,
            "inverse",
            tuple(np.asarray(value) for value in ecef),
            (
                [np.nan, 0.0, next_up(6_578_137.0), np.nan],
                [0.0, 0.0, 0.0, np.nan],
                [0.0, 0.0, 0.0, np.nan],
            ),
        ),
    ]

    cases.append(
        _case(
            np,
            cp,
            pyproj,
            cugeo_proj,
            PROFILE_IDS[1],
            4326,
            4978,
            "forward",
            (longitude, latitude),
            (
                [np.nan, 0.0, 0.0, np.nan],
                [0.0, next_up(90.0), next_down(-90.0), np.nan],
            ),
        )
    )

    generator = np.random.default_rng(SEED ^ 0x3857)
    web_boundary = np.asarray(
        [
            (-20_037_508.342789244, -20_037_508.342789248),
            (-20_037_508.342789244, 20_037_508.342789248),
            (20_037_508.342789244, -20_037_508.342789248),
            (20_037_508.342789244, 20_037_508.342789248),
            (0.0, 0.0),
        ],
        dtype=np.float64,
    )
    web_x = np.concatenate(
        (
            web_boundary[:, 0],
            generator.uniform(-20_037_508.342789244, 20_037_508.342789244, random_rows),
        )
    )
    web_y = np.concatenate(
        (
            web_boundary[:, 1],
            generator.uniform(-20_037_508.342789248, 20_037_508.342789248, random_rows),
        )
    )
    cases.append(
        _case(
            np,
            cp,
            pyproj,
            cugeo_proj,
            PROFILE_IDS[2],
            3857,
            4978,
            "forward",
            (web_x, web_y),
            (
                [np.nan, next_up(20_037_508.342789244), 0.0, np.nan],
                [0.0, 0.0, next_up(20_037_508.342789248), np.nan],
            ),
        )
    )

    generator = np.random.default_rng(SEED ^ 0x32631)
    zone_geographic = np.asarray(
        [(0.0, 0.0), (6.0, 0.0), (0.0, 84.0), (6.0, 84.0), (3.0, 42.0)],
        dtype=np.float64,
    )
    zone_lon = np.concatenate(
        (zone_geographic[:, 0], generator.uniform(0.0, 6.0, random_rows))
    )
    zone_lat = np.concatenate(
        (zone_geographic[:, 1], generator.uniform(0.0, 84.0, random_rows))
    )
    to_utm = pyproj.Transformer.from_crs(4326, 32631, always_xy=True)
    utm_x, utm_y = to_utm.transform(zone_lon, zone_lat)
    cases.append(
        _case(
            np,
            cp,
            pyproj,
            cugeo_proj,
            PROFILE_IDS[3],
            32631,
            4978,
            "forward",
            (utm_x, utm_y),
            (
                [np.nan, next_down(100_000.0), 500_000.0, np.nan],
                [0.0, 0.0, next_up(9_400_000.0), np.nan],
            ),
        )
    )
    return cases


def _validate(record: dict[str, Any]) -> None:
    try:
        import jsonschema

        schema = json.loads(SCHEMA.read_text())
        jsonschema.Draft202012Validator.check_schema(schema)
        jsonschema.Draft202012Validator(schema).validate(record)
    except Exception as error:
        raise QualificationError(
            f"qualification schema validation failed: {error}"
        ) from error


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", default=".local-evidence/geocentric-qualification.json"
    )
    parser.add_argument("--library", default="target/release/libcugeo_proj.so")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--random-rows", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="execute the full live corpus without writing qualification evidence",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.random_rows < 100_000:
        parser.error("--random-rows must be at least 100000 for qualification")
    if args.seed != SEED:
        parser.error(f"--seed must equal the registered deterministic seed {SEED}")
    working_tree_status = _git(["status", "--short", "--untracked-files=all"])
    if working_tree_status and not args.preflight:
        print(
            "qualification refused: source tree is dirty; build and qualify an exact committed source bundle",
            file=sys.stderr,
        )
        return 2
    try:
        library_path = pathlib.Path(args.library)
        if not library_path.is_absolute():
            library_path = ROOT / library_path
        np, cp, pyproj, cugeo_proj = _runtime(library_path, args.device)
        cases = run_cases(np, cp, pyproj, cugeo_proj, args.random_rows)
        library = loaded_library_identity(cugeo_proj)
        embedded = _embedded_runtime_identity(cugeo_proj)
        source_bundle = source_bundle_identity(
            release_source_paths(GEOCENTRIC_GENERATOR)
        )
        lane = cuda_runtime_lane(cp)
        manifest = json.loads(
            (ROOT / "artifacts/cuda/geocentric_manifest.json").read_text()
        )
        _validate_manifest_sources(manifest)
        registry_sha256 = _sha256(ROOT / "registry/operations.json")
        if embedded["registry_sha256"] != registry_sha256:
            raise QualificationError(
                "loaded library registry digest does not match the qualified source tree"
            )
        prepared_digests = {case["prepared_source_digest"] for case in cases}
        if prepared_digests != {embedded["cuda_source_sha256"]}:
            raise QualificationError(
                "prepared CUDA source digest differs from the loaded library identity"
            )
        database_path = pathlib.Path(pyproj.datadir.get_data_dir()) / "proj.db"
        rows_by_status = {
            str(code): sum(case["rows_by_status"][str(code)] for case in cases)
            for code in range(5)
        }
        if args.preflight:
            print(
                json.dumps(
                    {
                        "schema": "cugeo.proj.geocentric-preflight.v1",
                        "qualification_status": "preflight-only",
                        "reason": (
                            "source-tree-dirty"
                            if working_tree_status
                            else "qualification-record-not-requested"
                        ),
                        "source_tree_clean": not bool(working_tree_status),
                        "library": library,
                        "cuda": lane,
                        "case_count": len(cases),
                        "rows": sum(case["rows"] for case in cases),
                        "rows_by_status": rows_by_status,
                        "maximum_ecef_error_metres": max(
                            case["maximum_ecef_error_metres"] for case in cases
                        ),
                        "cases": cases,
                    },
                    indent=2,
                )
            )
            return 0
        record = {
            "schema_version": 1,
            "case": {
                "id": "public-geocentric-v1",
                "generator": "tools/qualify_geocentric.py",
                "seed": SEED,
                "random_rows_per_case": args.random_rows,
                "categories": [
                    "independent-proj-ecef-oracle",
                    "forward-and-independent-inverse-ecef-comparison",
                    "equator-poles-antimeridian-and-domain-boundaries",
                    "adjacent-outside-values",
                    "nonfinite-null-and-mixed-status",
                    "quiet-nan-failures",
                    "nondefault-stream",
                    "native-fp64",
                ],
                "cases": cases,
            },
            "semantics": {
                "requested_crs": [
                    "EPSG:4979<->EPSG:4978",
                    "EPSG:4326+ellipsoidal-height-zero->EPSG:4978",
                    "EPSG:3857+ellipsoidal-height-zero->EPSG:4978",
                    "EPSG:32631+ellipsoidal-height-zero->EPSG:4978",
                ],
                "executed_operation": [f"geocentric:{value}" for value in PROFILE_IDS],
                "axis_policy": "always_xy",
                "direction": ["forward", "inverse"],
                "dimensions": [2, 3],
            },
            "implementation": {
                "backend": "CUDA C++ through the public cugeo-proj Python ABI",
                "artifact_id": "cuda-c-geocentric-fp64-v1",
                "source_digest": embedded["cuda_source_sha256"],
                "artifact_source_digest": manifest["combined_source_sha256"],
                "argument_layout_version": 1,
            },
            "source_identity": {
                "git_head": _git(["rev-parse", "HEAD"]),
                "git_status": "",
                "registry_sha256": registry_sha256,
                "cuda_source_sha256": embedded["cuda_source_sha256"],
                "embedded_registry_sha256": embedded["registry_sha256"],
                "generator_sha256": _sha256(pathlib.Path(__file__)),
                "source_bundle": source_bundle,
                "library": library,
            },
            "environment": {
                "cugeo_proj": cugeo_proj.__version__,
                "cupy": cp.__version__,
                "pyproj": pyproj.__version__,
                "proj": {"version": pyproj.proj_version_str, "network_enabled": False},
                "proj_database": {
                    "epsg_version": pyproj.database.get_database_metadata(
                        "EPSG.VERSION"
                    ),
                    "path": str(database_path.resolve()),
                    "sha256": _sha256(database_path),
                },
                "cuda": {
                    "device_ordinal": args.device,
                    **lane,
                    "stream": "non-blocking non-default caller stream",
                },
            },
            "lane": {
                "backend": "cuda",
                "device_ordinal": args.device,
                "device_uuid": lane["device_uuid"],
                "compute_capability": lane["compute_capability"],
                "driver_version": lane["driver_version"],
                "runtime_version": lane["runtime_version"],
                "library_sha256": library["sha256"],
                "source_bundle_sha256": source_bundle["sha256"],
            },
            "numerics": {
                "storage": "float64",
                "calculation": "float64",
                "ecef_tolerance_metres": TOLERANCE_METRES,
                "oracle": "pyproj/PROJ selected CRS transform; inverse results compared in independent PROJ ECEF metres; host profile owner maps admission",
                "status_comparison_precedes_coordinate_comparison": True,
            },
            "outcomes": {
                "result": "pass",
                "gpu": "executed",
                "case_count": len(cases),
                "rows": sum(case["rows"] for case in cases),
                "rows_by_status": rows_by_status,
                "maximum_ecef_error_metres": max(
                    case["maximum_ecef_error_metres"] for case in cases
                ),
            },
            "performance": {"measured": False},
            "provenance": {
                "implementation_source": ["kernels/cuda/operations/geocentric.cu"],
                "fixture_source": "tools/geocentric_workloads.py and deterministic profile corpora",
                "references": [
                    "artifacts/cuda/geocentric_manifest.json",
                    "registry/operations.json",
                    "tests/cuda_geocentric_runtime.cu",
                ],
                "qualifier_sha256": _sha256(pathlib.Path(__file__)),
                "workloads_sha256": _sha256(ROOT / "tools/geocentric_workloads.py"),
                "manifest_sha256": _sha256(
                    ROOT / "artifacts/cuda/geocentric_manifest.json"
                ),
            },
        }
        _validate(record)
    except QualificationError as error:
        print(f"qualification unavailable: {error}", file=sys.stderr)
        return 2
    output = pathlib.Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    prepare_output(output).write_text(json.dumps(record, indent=2) + "\n")
    print(f"wrote {output}; {len(cases)} cases; pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
