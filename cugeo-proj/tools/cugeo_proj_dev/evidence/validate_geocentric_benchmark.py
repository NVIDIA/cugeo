#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate a geocentric CUDA performance record and its raw samples."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import sys
from typing import Any

import jsonschema


from ..paths import ROOT
from ..qualification.identity import (
    GEOCENTRIC_GENERATOR,
    QualificationError,
    release_source_paths,
    source_bundle_identity,
)
SCHEMA = ROOT / "schemas/geocentric-performance.schema.json"
QUALIFICATION_SCHEMA = ROOT / "schemas/geocentric-qualification.schema.json"
FORMAL_SCHEMA = "cugeo.proj.geocentric-performance.v1"
CASE_SPECS = (
    (
        "geocentric:epsg-4979-to-epsg-4978",
        "forward",
        3,
        ("cuda-c-geocentric-fp64-v1",),
    ),
    (
        "geocentric:epsg-4979-to-epsg-4978",
        "inverse",
        3,
        ("cuda-c-geocentric-fp64-v1",),
    ),
    (
        "geocentric:epsg-4326-height-zero-to-epsg-4978",
        "forward",
        2,
        ("cuda-c-geocentric-fp64-v1",),
    ),
    (
        "geocentric:epsg-3857-height-zero-to-epsg-4978",
        "forward",
        2,
        ("cuda-c-cylindrical-fp64-v1", "cuda-c-geocentric-fp64-v1"),
    ),
    (
        "geocentric:epsg-32631-height-zero-to-epsg-4978",
        "forward",
        2,
        ("cuda-c-poder-engsager6-v2", "cuda-c-geocentric-fp64-v1"),
    ),
)
EXPECTED_CASES = tuple(
    (f"{operation}/{direction}/{corpus}", operation, direction, corpus, dimensions, artifacts)
    for operation, direction, dimensions, artifacts in CASE_SPECS
    for corpus in ("representative", "adversarial")
)


class GeocentricBenchmarkValidationError(RuntimeError):
    """A benchmark record is internally inconsistent or not acceptable."""


def _sha256(path: pathlib.Path) -> str:
    if not path.is_file():
        raise GeocentricBenchmarkValidationError(f"required file is missing: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _nearest_rank(values: list[float], probability: float) -> float:
    if not values:
        raise GeocentricBenchmarkValidationError("cannot summarize empty timings")
    ordered = sorted(values)
    return ordered[max(0, math.ceil(probability * len(ordered)) - 1)]


def _close(label: str, actual: Any, expected: float) -> None:
    if (
        isinstance(actual, bool)
        or not isinstance(actual, (int, float))
        or not math.isfinite(float(actual))
        or not math.isclose(float(actual), expected, rel_tol=1.0e-12, abs_tol=1.0e-12)
    ):
        raise GeocentricBenchmarkValidationError(
            f"{label} does not match raw samples: {actual!r} != {expected!r}"
        )


def _source_bundle_sha256(source_root: pathlib.Path) -> str:
    try:
        bundle = source_bundle_identity(
            release_source_paths(GEOCENTRIC_GENERATOR, source_root), source_root
        )
    except QualificationError as error:
        raise GeocentricBenchmarkValidationError(str(error)) from error
    return bundle["sha256"]


def _validate_source_bindings(identity: dict[str, Any], source_root: pathlib.Path) -> None:
    bindings = {
        "source_bundle_sha256": _source_bundle_sha256(source_root),
        "benchmark_sha256": _sha256(source_root / "tools/benchmark_geocentric.py"),
        "schema_sha256": _sha256(
            source_root / "schemas/geocentric-performance.schema.json"
        ),
        "workloads_sha256": _sha256(source_root / "tools/geocentric_workloads.py"),
    }
    for field, expected in bindings.items():
        if identity[field] != expected:
            raise GeocentricBenchmarkValidationError(
                f"{field} does not bind the supplied source tree"
            )


def _validate_qualification(
    record: dict[str, Any], qualification_path: pathlib.Path
) -> None:
    try:
        qualification = json.loads(qualification_path.read_text())
        schema = json.loads(QUALIFICATION_SCHEMA.read_text())
        jsonschema.Draft202012Validator(schema).validate(qualification)
    except (OSError, UnicodeError, json.JSONDecodeError, jsonschema.ValidationError) as error:
        raise GeocentricBenchmarkValidationError(
            f"geocentric qualification is invalid: {error}"
        ) from error
    identity = record["identity"]
    source = qualification["source_identity"]
    lane = qualification["lane"]
    expected_hash = identity["qualification_record_sha256"]
    if expected_hash != _sha256(qualification_path):
        raise GeocentricBenchmarkValidationError(
            "qualification_record_sha256 differs from the supplied qualification"
        )
    comparisons = (
        (source["git_head"], identity["git_head"], "git commit"),
        (source["source_bundle"]["sha256"], identity["source_bundle_sha256"], "source bundle"),
        (source["library"]["sha256"], identity["library"]["sha256"], "library"),
        (lane["device_uuid"], identity["cuda"]["device_uuid"], "device UUID"),
        (lane["driver_version"], identity["cuda"]["driver_version"], "driver"),
        (lane["runtime_version"], identity["cuda"]["runtime_version"], "runtime"),
    )
    for qualified, measured, label in comparisons:
        if qualified != measured:
            raise GeocentricBenchmarkValidationError(
                f"qualification {label} differs from benchmark identity"
            )


def _require_accepted(
    record: dict[str, Any], qualification_path: pathlib.Path | None
) -> None:
    failures: list[str] = []
    identity = record["identity"]
    configuration = record["configuration"]
    if record["schema"] != FORMAL_SCHEMA:
        failures.append("record is preflight-only")
    if record["qualification_status"] != "evidence" or record["reason"] is not None:
        failures.append("record is not marked as formal evidence")
    if identity["git_status"] or not identity["source_tree_clean"]:
        failures.append("source tree was not clean")
    if not configuration["release_sampling_floor_met"]:
        failures.append("20-warmup/102-even-sample floor was not met")
    if identity["power_clock_controls"] == "unrecorded":
        failures.append("power/clock controls were not recorded")
    if qualification_path is None:
        failures.append("the exact numerical qualification record was not supplied")
    if failures:
        raise GeocentricBenchmarkValidationError(
            "benchmark does not satisfy release acceptance:\n- " + "\n- ".join(failures)
        )


def validate_record(
    record: dict[str, Any],
    *,
    source_root: pathlib.Path | None = ROOT,
    qualification_path: pathlib.Path | None = None,
    require_accepted: bool = False,
) -> dict[str, Any]:
    """Validate schema, case matrix, rotations, summaries, and identity bindings."""

    schema = json.loads(SCHEMA.read_text())
    validator = jsonschema.Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(record), key=lambda error: list(error.path))
    if errors:
        raise GeocentricBenchmarkValidationError(
            "schema validation failed:\n- "
            + "\n- ".join(error.message for error in errors)
        )

    configuration = record["configuration"]
    expected_ids = [case[0] for case in EXPECTED_CASES]
    if configuration["case_order"] != expected_ids:
        raise GeocentricBenchmarkValidationError(
            "case_order is not the exact public geocentric corpus matrix"
        )
    expected_floor = (
        configuration["warmups"] >= 20
        and configuration["samples_per_case"] >= 102
        and configuration["samples_per_case"] % 2 == 0
    )
    if configuration["release_sampling_floor_met"] != expected_floor:
        raise GeocentricBenchmarkValidationError(
            "release_sampling_floor_met contradicts the sample configuration"
        )

    correctness = record["correctness"]
    if [item["case_id"] for item in correctness] != expected_ids:
        raise GeocentricBenchmarkValidationError(
            "correctness records are not the exact ordered case matrix"
        )
    rows = int(configuration["rows"])
    for item in correctness:
        if sum(item["rows_by_status"].values()) != rows:
            raise GeocentricBenchmarkValidationError(
                f"{item['case_id']} status counts do not sum to rows"
            )

    sample_count = int(configuration["samples_per_case"])
    rounds = record["rounds"]
    if len(rounds) != sample_count:
        raise GeocentricBenchmarkValidationError(
            "round count differs from samples_per_case"
        )
    samples: dict[str, list[float]] = {case_id: [] for case_id in expected_ids}
    for index, round_record in enumerate(rounds):
        offset = index % len(expected_ids)
        expected_order = expected_ids[offset:] + expected_ids[:offset]
        if round_record["index"] != index or round_record["order"] != expected_order:
            raise GeocentricBenchmarkValidationError(
                f"round {index} does not use the required cyclic order"
            )
        elapsed = round_record["elapsed_ms"]
        if set(elapsed) != set(expected_ids):
            raise GeocentricBenchmarkValidationError(
                f"round {index} elapsed keys differ from the case matrix"
            )
        for case_id in expected_ids:
            value = float(elapsed[case_id])
            if not math.isfinite(value) or value <= 0.0:
                raise GeocentricBenchmarkValidationError(
                    f"round {index} has invalid timing for {case_id}"
                )
            samples[case_id].append(value)

    summaries = record["summaries"]
    if [item["case_id"] for item in summaries] != expected_ids:
        raise GeocentricBenchmarkValidationError(
            "summaries are not the exact ordered case matrix"
        )
    for summary, spec in zip(summaries, EXPECTED_CASES, strict=True):
        case_id, operation, direction, corpus, dimensions, artifacts = spec
        observed_spec = (
            summary["case_id"],
            summary["operation_id"],
            summary["direction"],
            summary["corpus"],
            summary["dimensions"],
            tuple(summary["cuda_artifacts"]),
        )
        if observed_spec != spec:
            raise GeocentricBenchmarkValidationError(
                f"summary identity differs for {case_id}"
            )
        values = samples[case_id]
        median = _nearest_rank(values, 0.5)
        _close(f"{case_id} median", summary["median_ms"], median)
        _close(f"{case_id} p97.5", summary["p97_5_ms"], _nearest_rank(values, 0.975))
        _close(
            f"{case_id} median rate",
            summary["median_coordinates_per_second"],
            rows * 1_000.0 / median,
        )
        if summary["samples"] != sample_count:
            raise GeocentricBenchmarkValidationError(
                f"{case_id} summary sample count is inconsistent"
            )

    if source_root is not None:
        _validate_source_bindings(record["identity"], source_root.resolve())
    if qualification_path is not None:
        _validate_qualification(record, qualification_path.resolve())
    if require_accepted:
        _require_accepted(record, qualification_path)

    return {
        "schema": "cugeo.proj.geocentric-performance-validation.v1",
        "status": "accepted" if require_accepted else "valid",
        "case_count": len(expected_ids),
        "round_count": len(rounds),
        "rows_per_case": rows,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=pathlib.Path)
    parser.add_argument("--source-root", type=pathlib.Path, default=ROOT)
    parser.add_argument("--qualification", type=pathlib.Path)
    parser.add_argument("--require-accepted", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        record = json.loads(args.record.read_text())
        result = validate_record(
            record,
            source_root=args.source_root,
            qualification_path=args.qualification,
            require_accepted=args.require_accepted,
        )
    except (
        OSError,
        UnicodeError,
        json.JSONDecodeError,
        GeocentricBenchmarkValidationError,
    ) as error:
        print(f"geocentric benchmark validation failed: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
