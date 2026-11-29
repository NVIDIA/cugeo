#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate a cugeo-proj USD point-pipeline JSONL benchmark as one evidence set."""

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
SCHEMA_PATH = ROOT / "integrations/usd/benchmark-schema.json"
MEMORY_SUMMARY_FIELDS = {
    "host_peak_rss_bytes",
    "host_peak_rss_delta_bytes",
    "device_lane_min_free_bytes",
    "device_lane_free_delta_bytes",
}


class BenchmarkValidationError(RuntimeError):
    """The benchmark records are individually or collectively invalid."""


def _sha256(path: pathlib.Path) -> str:
    if not path.is_file():
        raise BenchmarkValidationError(f"source-bound file is missing: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _nearest_rank(values: list[float], probability: float) -> float:
    if not values:
        raise BenchmarkValidationError("cannot summarize an empty sample set")
    ordered = sorted(values)
    index = min(len(ordered) - 1, math.ceil(probability * len(ordered)) - 1)
    return ordered[index]


def _close(name: str, recorded: Any, expected: float) -> None:
    if (
        isinstance(recorded, bool)
        or not isinstance(recorded, (int, float))
        or not math.isfinite(float(recorded))
        or not math.isclose(float(recorded), expected, rel_tol=1e-12, abs_tol=1e-12)
    ):
        raise BenchmarkValidationError(
            f"{name} does not match the raw samples: {recorded!r} != {expected!r}"
        )


def recompute_summary(
    schema: str,
    identity: dict[str, Any],
    samples: list[dict[str, Any]],
) -> dict[str, Any]:
    """Recompute the benchmark's nearest-rank summary from paired samples."""

    serial = [float(sample["serial"]["wall_ms"]) for sample in samples]
    pipeline = [float(sample["pipeline"]["wall_ms"]) for sample in samples]
    serial_first = [
        float(sample["serial"]["first_submitted_tile_ms"]) for sample in samples
    ]
    pipeline_first = [
        float(sample["pipeline"]["first_submitted_tile_ms"]) for sample in samples
    ]
    output_sizes = {
        int(sample[strategy]["output_bytes"])
        for sample in samples
        for strategy in ("serial", "pipeline")
    }
    if len(output_sizes) != 1 or next(iter(output_sizes)) <= 0:
        raise BenchmarkValidationError(
            "serial and pipeline output byte counts are not constant and positive"
        )
    output_bytes = next(iter(output_sizes))
    points = int(identity["rows_per_tile"]) * int(identity["tiles_per_batch"])
    serial_median = _nearest_rank(serial, 0.5)
    pipeline_median = _nearest_rank(pipeline, 0.5)
    serial_p975 = _nearest_rank(serial, 0.975)
    pipeline_p975 = _nearest_rank(pipeline, 0.975)
    return {
        "schema": schema,
        "kind": "summary",
        "serial_median_ms": serial_median,
        "pipeline_median_ms": pipeline_median,
        "median_ratio_pipeline_over_serial": pipeline_median / serial_median,
        "serial_p97_5_ms": serial_p975,
        "pipeline_p97_5_ms": pipeline_p975,
        "marginal_p97_5_ratio_pipeline_over_serial": pipeline_p975 / serial_p975,
        "serial_median_points_per_second": points * 1000.0 / serial_median,
        "pipeline_median_points_per_second": points * 1000.0 / pipeline_median,
        "serial_median_output_bytes_per_second": output_bytes * 1000.0 / serial_median,
        "pipeline_median_output_bytes_per_second": output_bytes
        * 1000.0
        / pipeline_median,
        "serial_median_first_submitted_tile_ms": _nearest_rank(serial_first, 0.5),
        "pipeline_median_first_submitted_tile_ms": _nearest_rank(pipeline_first, 0.5),
        "output_bytes_per_batch": output_bytes,
        "output_bytes_per_point": output_bytes / points,
    }


def _validate_source_bindings(
    identity: dict[str, Any], source_root: pathlib.Path
) -> None:
    bindings = {
        "benchmark_source_sha256": (
            source_root / "integrations/usd/benchmarks/point_pipeline_benchmark.cpp"
        ),
        "adapter_cuda_source_sha256": (
            source_root / "integrations/usd/src/geometry/PointPacking.cu"
        ),
        "adapter_cuda_header_sha256": (
            source_root / "integrations/usd/src/geometry/PointPacking.h"
        ),
        "adapter_cuda_manifest_sha256": (
            source_root / "integrations/usd/adapter-cuda-manifest.json"
        ),
    }
    for field, path in bindings.items():
        observed = _sha256(path)
        if identity[field] != observed:
            raise BenchmarkValidationError(
                f"{field} does not bind the supplied source tree"
            )

    manifest = json.loads(bindings["adapter_cuda_manifest_sha256"].read_text())
    if identity["adapter_cuda_artifact_id"] != manifest.get("artifact_id"):
        raise BenchmarkValidationError(
            "adapter artifact ID differs from the source-bound manifest"
        )
    for member in manifest.get("source_state", {}).get("sources", []):
        if not isinstance(member, dict) or set(member) != {"path", "sha256"}:
            raise BenchmarkValidationError(
                "adapter manifest contains an invalid source member"
            )
        if _sha256(source_root / member["path"]) != member["sha256"]:
            raise BenchmarkValidationError(
                f"adapter manifest source digest differs for {member['path']}"
            )
    expected_architectures = ",".join(
        manifest.get("build_contract", {}).get("cmake_cuda_architectures", [])
    )
    architecture_match = (
        identity["adapter_cuda_architectures"] == expected_architectures
    )
    if bool(identity["adapter_manifest_matches_architectures"]) != architecture_match:
        raise BenchmarkValidationError(
            "adapter_manifest_matches_architectures contradicts the source-bound manifest"
        )


def _validate_explain_identity(identity: dict[str, Any]) -> dict[str, Any]:
    try:
        plan = json.loads(identity["plan_explain"])
        prepared = json.loads(identity["prepared_explain"])
    except (KeyError, TypeError, json.JSONDecodeError) as error:
        raise BenchmarkValidationError(
            f"plan/prepared identity is not valid embedded JSON: {error}"
        ) from error
    if plan.get("schema") != "cugeo.proj.explain.v3":
        raise BenchmarkValidationError("unexpected logical-plan explain schema")
    if prepared.get("schema") != "cugeo.proj.prepared-explain.v1":
        raise BenchmarkValidationError("unexpected prepared explain schema")
    if plan.get("semantic_fingerprint") != prepared.get("semantic_fingerprint"):
        raise BenchmarkValidationError(
            "logical and prepared semantic fingerprints differ"
        )
    return prepared


def _validate_memory(identity: dict[str, Any], summary: dict[str, Any]) -> None:
    host_baseline = int(identity["host_peak_rss_baseline_bytes"])
    host_peak = int(summary["host_peak_rss_bytes"])
    device_baseline = int(identity["device_free_baseline_bytes"])
    device_total = int(identity["device_total_memory_bytes"])
    device_minimum = int(summary["device_lane_min_free_bytes"])
    if host_peak < host_baseline:
        raise BenchmarkValidationError("host peak RSS is below its baseline")
    if int(summary["host_peak_rss_delta_bytes"]) != host_peak - host_baseline:
        raise BenchmarkValidationError("host peak RSS delta contradicts its baseline")
    if device_baseline > device_total or device_minimum > device_baseline:
        raise BenchmarkValidationError(
            "device free-memory observations contradict their baseline/total"
        )
    if int(summary["device_lane_free_delta_bytes"]) != device_baseline - device_minimum:
        raise BenchmarkValidationError(
            "device lane free-memory delta contradicts its observations"
        )
    process_peak_measured = bool(identity["device_process_peak_memory_measured"])
    if process_peak_measured != ("device_process_peak_bytes" in summary):
        raise BenchmarkValidationError(
            "device process-peak marker and summary field disagree"
        )


def _require_accepted(
    identity: dict[str, Any], summary: dict[str, Any], prepared: dict[str, Any]
) -> None:
    failures: list[str] = []
    if not identity["release_sampling_floor_met"]:
        failures.append("20-warmup/102-pair sampling floor was not met")
    if not identity["adapter_manifest_matches_architectures"]:
        failures.append("adapter architectures do not match the checked-in manifest")
    if identity["storage_sync_policy"] != "fsync-data-and-directory":
        failures.append("durable storage boundary was not measured")
    if not identity["durability_timing_included"]:
        failures.append("durability timing is absent")
    if identity["validation_policy"] != "all-openusd-validators-strict":
        failures.append("strict OpenUSD validation was not measured")
    if not identity["validation_enabled"] or not identity["validation_timing_included"]:
        failures.append("validation timing is absent")
    if int(identity["validation_rule_count"]) <= 0:
        failures.append("validation rule set is empty")
    if not identity["host_peak_memory_measured"]:
        failures.append("peak host memory was not measured")
    if not identity["device_process_peak_memory_measured"]:
        failures.append("process-specific peak device memory was not measured")
    if identity["power_clock_controls"] == "unrecorded":
        failures.append("power/clock controls were not recorded")
    if float(summary["median_ratio_pipeline_over_serial"]) > 1.0:
        failures.append("pipeline median regresses the serial baseline")
    if float(summary["marginal_p97_5_ratio_pipeline_over_serial"]) > 1.0:
        failures.append("pipeline marginal p97.5 regresses the serial baseline")
    if failures:
        raise BenchmarkValidationError(
            "benchmark does not satisfy release acceptance:\n- " + "\n- ".join(failures)
        )


def validate_records(
    records: list[dict[str, Any]],
    *,
    source_root: pathlib.Path | None = ROOT,
    require_accepted: bool = False,
) -> dict[str, Any]:
    """Validate schema, ordering, raw samples, summary, and optional acceptance."""

    schema = json.loads(SCHEMA_PATH.read_text())
    validator = jsonschema.Draft202012Validator(schema)
    errors = [
        f"record {index}: {error.message}"
        for index, record in enumerate(records)
        for error in validator.iter_errors(record)
    ]
    if errors:
        raise BenchmarkValidationError(
            "schema validation failed:\n- " + "\n- ".join(errors)
        )
    if len(records) < 3:
        raise BenchmarkValidationError(
            "benchmark evidence must contain identity, samples, and summary"
        )
    identity = records[0]
    summary = records[-1]
    samples = records[1:-1]
    if identity["kind"] != "identity" or summary["kind"] != "summary":
        raise BenchmarkValidationError(
            "benchmark record sequence must begin with identity and end with summary"
        )
    record_schema = identity["schema"]
    if any(record["schema"] != record_schema for record in records):
        raise BenchmarkValidationError("benchmark record schemas are mixed")
    if len(samples) != int(identity["paired_samples"]):
        raise BenchmarkValidationError(
            "paired sample count differs from the identity record"
        )
    for index, sample in enumerate(samples):
        if sample["kind"] != "paired-sample" or sample["index"] != index:
            raise BenchmarkValidationError(
                f"paired sample sequence is invalid at record {index}"
            )
        expected_first = "serial" if index % 2 == 0 else "pipeline"
        if sample["first"] != expected_first:
            raise BenchmarkValidationError(
                f"paired sample {index} does not use balanced alternating order"
            )
        if not sample["outputs_byte_identical"]:
            raise BenchmarkValidationError(
                f"paired sample {index} did not produce byte-identical outputs"
            )
        _close(
            f"paired sample {index} ratio",
            sample["ratio_pipeline_over_serial"],
            float(sample["pipeline"]["wall_ms"]) / float(sample["serial"]["wall_ms"]),
        )

    expected_summary = recompute_summary(record_schema, identity, samples)
    _validate_memory(identity, summary)
    expected_fields = set(expected_summary) | MEMORY_SUMMARY_FIELDS
    if identity["device_process_peak_memory_measured"]:
        expected_fields.add("device_process_peak_bytes")
    if set(summary) != expected_fields:
        raise BenchmarkValidationError(
            "summary fields differ from the canonical field set"
        )
    for field, expected in expected_summary.items():
        if isinstance(expected, float):
            _close(f"summary.{field}", summary[field], expected)
        elif summary[field] != expected:
            raise BenchmarkValidationError(
                f"summary.{field} differs from the raw samples"
            )
    prepared = _validate_explain_identity(identity)
    if source_root is not None:
        _validate_source_bindings(identity, source_root.resolve())
    if require_accepted:
        _require_accepted(identity, summary, prepared)
    return {
        "schema": "cugeo.proj.usd.point-pipeline-validation.v1",
        "status": "accepted" if require_accepted else "validated",
        "validator_source_sha256": _sha256(pathlib.Path(__file__)),
        "input_schema": record_schema,
        "paired_samples": len(samples),
        "median_ratio_pipeline_over_serial": summary[
            "median_ratio_pipeline_over_serial"
        ],
        "marginal_p97_5_ratio_pipeline_over_serial": summary[
            "marginal_p97_5_ratio_pipeline_over_serial"
        ],
    }


def _load_records(path: str) -> list[dict[str, Any]]:
    text = sys.stdin.read() if path == "-" else pathlib.Path(path).read_text()
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as error:
            raise BenchmarkValidationError(
                f"line {line_number} is not valid JSON: {error}"
            ) from error
        if not isinstance(value, dict):
            raise BenchmarkValidationError(f"line {line_number} is not a JSON object")
        records.append(value)
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", help="JSONL evidence path, or '-' for stdin")
    parser.add_argument(
        "--source-root",
        type=pathlib.Path,
        default=ROOT,
        help="source tree whose benchmark/adapter digests must match",
    )
    parser.add_argument(
        "--require-accepted",
        action="store_true",
        help="also enforce the formal release performance gate",
    )
    arguments = parser.parse_args()
    try:
        result = validate_records(
            _load_records(arguments.records),
            source_root=arguments.source_root,
            require_accepted=arguments.require_accepted,
        )
    except (BenchmarkValidationError, OSError, json.JSONDecodeError) as error:
        print(f"USD benchmark validation failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
