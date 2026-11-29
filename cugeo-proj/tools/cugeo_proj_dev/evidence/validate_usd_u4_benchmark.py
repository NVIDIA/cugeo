#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate one source-bound cugeo-proj USD U4 geometry benchmark JSONL stream."""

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
SCHEMA_PATH = ROOT / "integrations/usd/u4-benchmark-schema.json"
MODES = ("mesh", "curves", "point-instancer", "ellipsoid-patch")
FORMAL_SCHEMA = "cugeo.proj.usd.u4-geometry-benchmark.v1"


class U4BenchmarkValidationError(RuntimeError):
    """The U4 benchmark records are not a coherent evidence set."""


def _sha256(path: pathlib.Path) -> str:
    if not path.is_file():
        raise U4BenchmarkValidationError(f"source-bound file is missing: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _nearest_rank(values: list[float], probability: float) -> float:
    if not values:
        raise U4BenchmarkValidationError("cannot summarize an empty sample set")
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(probability * len(ordered)) - 1)]


def _close(name: str, recorded: Any, expected: float) -> None:
    if (
        isinstance(recorded, bool)
        or not isinstance(recorded, (int, float))
        or not math.isfinite(float(recorded))
        or not math.isclose(float(recorded), expected, rel_tol=1e-12, abs_tol=1e-12)
    ):
        raise U4BenchmarkValidationError(
            f"{name} does not match raw samples: {recorded!r} != {expected!r}"
        )


def recompute_summary(
    schema: str, mode: str, samples: list[dict[str, Any]]
) -> dict[str, Any]:
    """Recompute one mode's nearest-rank latency and throughput summary."""

    walls = [float(sample["wall_ms"]) for sample in samples]
    shapes = {
        (
            int(sample["coordinate_count"]),
            int(sample["primitive_count"]),
            int(sample["output_bytes"]),
            sample["output_fnv1a64"],
        )
        for sample in samples
    }
    if len(shapes) != 1:
        raise U4BenchmarkValidationError(f"{mode} output shape/hash is not stable")
    coordinate_count, primitive_count, output_bytes, output_hash = shapes.pop()
    median = _nearest_rank(walls, 0.5)
    return {
        "schema": schema,
        "kind": "summary",
        "mode": mode,
        "samples": len(samples),
        "median_wall_ms": median,
        "p97_5_wall_ms": _nearest_rank(walls, 0.975),
        "median_coordinates_per_second": coordinate_count * 1000.0 / median,
        "median_output_bytes_per_second": output_bytes * 1000.0 / median,
        "coordinate_count": coordinate_count,
        "primitive_count": primitive_count,
        "output_bytes": output_bytes,
        "output_fnv1a64": output_hash,
    }


def _validate_source_bindings(
    identity: dict[str, Any], source_root: pathlib.Path
) -> None:
    benchmark = source_root / "integrations/usd/benchmarks/u4_geometry_benchmark.cpp"
    manifest_path = source_root / "integrations/usd/adapter-cuda-manifest.json"
    if identity["benchmark_source_sha256"] != _sha256(benchmark):
        raise U4BenchmarkValidationError(
            "benchmark_source_sha256 does not bind the supplied source tree"
        )
    if identity["adapter_cuda_manifest_sha256"] != _sha256(manifest_path):
        raise U4BenchmarkValidationError(
            "adapter_cuda_manifest_sha256 does not bind the supplied source tree"
        )
    manifest = json.loads(manifest_path.read_text())
    members = manifest.get("source_state", {}).get("sources", [])
    if not members:
        raise U4BenchmarkValidationError("adapter manifest has no source members")
    for member in members:
        if not isinstance(member, dict) or set(member) != {"path", "sha256"}:
            raise U4BenchmarkValidationError(
                "adapter manifest contains an invalid source member"
            )
        if _sha256(source_root / member["path"]) != member["sha256"]:
            raise U4BenchmarkValidationError(
                f"adapter manifest source digest differs for {member['path']}"
            )


def _validate_explain(
    identity: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        plan = json.loads(identity["plan_explain"])
        prepared = json.loads(identity["prepared_explain"])
        geocentric_plan = json.loads(identity["geocentric_plan_explain"])
        geocentric_prepared = json.loads(identity["geocentric_prepared_explain"])
    except (KeyError, TypeError, json.JSONDecodeError) as error:
        raise U4BenchmarkValidationError(
            f"plan/prepared identity is not embedded valid JSON: {error}"
        ) from error
    if plan.get("schema") != "cugeo.proj.explain.v3":
        raise U4BenchmarkValidationError("unexpected logical plan explain schema")
    if prepared.get("schema") != "cugeo.proj.prepared-explain.v1":
        raise U4BenchmarkValidationError("unexpected prepared explain schema")
    if plan.get("semantic_fingerprint") != prepared.get("semantic_fingerprint"):
        raise U4BenchmarkValidationError(
            "logical and prepared semantic fingerprints differ"
        )
    if geocentric_plan.get("schema") != "cugeo.proj.geocentric-plan.v1":
        raise U4BenchmarkValidationError("unexpected geocentric plan explain schema")
    if geocentric_prepared.get("schema") != "cugeo.proj.prepared-explain.v1":
        raise U4BenchmarkValidationError(
            "unexpected geocentric prepared explain schema"
        )
    if geocentric_plan.get("semantic_fingerprint") != geocentric_prepared.get(
        "semantic_fingerprint"
    ):
        raise U4BenchmarkValidationError(
            "geocentric logical and prepared semantic fingerprints differ"
        )
    if (
        geocentric_plan.get("source_crs") != "EPSG:4326"
        or geocentric_plan.get("target_crs") != "EPSG:4978"
        or geocentric_plan.get("height_policy")
        != "explicit-ellipsoidal-height-zero"
    ):
        raise U4BenchmarkValidationError(
            "ellipsoid mode is not bound to the required height-zero WGS84-to-ECEF plan"
        )
    return prepared, geocentric_prepared


def _require_accepted(
    identity: dict[str, Any],
    prepared: dict[str, Any],
    geocentric_prepared: dict[str, Any],
) -> None:
    failures: list[str] = []
    if not identity["release_sampling_floor_met"]:
        failures.append("20-warmup/102-even-sample floor was not met")
    if identity["storage_sync_policy"] != "fsync-data-and-directory":
        failures.append("durable storage boundary was not measured")
    if identity["validation_policy"] != "all-openusd-validators-strict":
        failures.append("strict OpenUSD validation was not measured")
    if int(identity["validation_rule_count"]) <= 0:
        failures.append("strict validator rule set is empty")
    if identity["power_clock_controls"] == "unrecorded":
        failures.append("power/clock controls were not recorded")
    if not identity["device_process_peak_memory_measured"]:
        failures.append("process-specific peak device memory was not measured")
    if failures:
        raise U4BenchmarkValidationError(
            "U4 benchmark does not satisfy release acceptance:\n- "
            + "\n- ".join(failures)
        )


def validate_records(
    records: list[dict[str, Any]],
    *,
    source_root: pathlib.Path | None = ROOT,
    require_accepted: bool = False,
) -> dict[str, Any]:
    """Validate schema, rotation, stable outputs, source binding, and summaries."""

    schema = json.loads(SCHEMA_PATH.read_text())
    validator = jsonschema.Draft202012Validator(schema)
    errors = [
        f"record {index}: {error.message}"
        for index, record in enumerate(records)
        for error in validator.iter_errors(record)
    ]
    if errors:
        raise U4BenchmarkValidationError(
            "schema validation failed:\n- " + "\n- ".join(errors)
        )
    if len(records) == 1 and records[0].get("kind") == "unavailable":
        if require_accepted:
            raise U4BenchmarkValidationError("CUDA benchmark was unavailable")
        return {
            "schema": "cugeo.proj.usd.u4-geometry-validation.v1",
            "status": "unavailable",
            "reason": records[0]["reason"],
        }
    if len(records) < 10 or records[0].get("kind") != "identity":
        raise U4BenchmarkValidationError(
            "evidence must begin with identity and contain samples, four summaries, and memory"
        )
    identity = records[0]
    record_schema = identity["schema"]
    if any(record["schema"] != record_schema for record in records):
        raise U4BenchmarkValidationError("benchmark record schemas are mixed")
    expected_floor = (
        int(identity["warmups"]) >= 20
        and int(identity["samples_per_mode"]) >= 102
        and int(identity["samples_per_mode"]) % 2 == 0
    )
    if bool(identity["release_sampling_floor_met"]) != expected_floor:
        raise U4BenchmarkValidationError(
            "release_sampling_floor_met contradicts warmup/sample configuration"
        )
    if int(identity["side"]) ** 2 != int(identity["rows"]):
        raise U4BenchmarkValidationError("rows is not the square of side")

    sample_count = int(identity["samples_per_mode"])
    raw = records[1 : 1 + 4 * sample_count]
    summaries = records[1 + 4 * sample_count : 1 + 4 * sample_count + 4]
    memory = records[-1]
    if (
        len(records) != 1 + 4 * sample_count + 4 + 1
        or len(raw) != 4 * sample_count
        or len(summaries) != 4
        or memory.get("kind") != "memory-summary"
    ):
        raise U4BenchmarkValidationError(
            "record count does not match samples_per_mode, four summaries, and memory"
        )
    by_mode: dict[str, list[dict[str, Any]]] = {mode: [] for mode in MODES}
    for position, sample in enumerate(raw):
        index, order = divmod(position, 4)
        expected_mode = MODES[(index + order) % 4]
        if (
            sample.get("kind") != "sample"
            or sample["index"] != index
            or sample["order"] != order
            or sample["mode"] != expected_mode
        ):
            raise U4BenchmarkValidationError(
                f"rotated sample sequence is invalid at raw record {position}"
            )
        if (
            identity["storage_sync_policy"] == "save-and-reopen-no-fsync"
            and float(sample["durability_ms"]) != 0.0
        ):
            raise U4BenchmarkValidationError(
                f"sample {position} reports durability outside the durable boundary"
            )
        by_mode[expected_mode].append(sample)

    expected_summaries = {
        mode: recompute_summary(record_schema, mode, by_mode[mode]) for mode in MODES
    }
    for index, (mode, summary) in enumerate(zip(MODES, summaries, strict=True)):
        if summary.get("kind") != "summary" or summary.get("mode") != mode:
            raise U4BenchmarkValidationError(
                f"summary sequence is invalid at summary record {index}"
            )
        expected = expected_summaries[mode]
        if set(summary) != set(expected):
            raise U4BenchmarkValidationError(
                f"{mode} summary fields differ from the canonical field set"
            )
        for field, value in expected.items():
            if isinstance(value, float):
                _close(f"summary.{mode}.{field}", summary[field], value)
            elif summary[field] != value:
                raise U4BenchmarkValidationError(
                    f"summary.{mode}.{field} differs from raw samples"
                )

    host_baseline = int(identity["host_peak_rss_baseline_bytes"])
    host_peak = int(memory["host_peak_rss_bytes"])
    device_baseline = int(identity["device_free_baseline_bytes"])
    device_total = int(identity["device_total_memory_bytes"])
    device_minimum = int(memory["device_lane_min_free_bytes"])
    if host_peak < host_baseline:
        raise U4BenchmarkValidationError("host peak RSS is below its baseline")
    if int(memory["host_peak_rss_delta_bytes"]) != host_peak - host_baseline:
        raise U4BenchmarkValidationError("host peak RSS delta contradicts its baseline")
    if device_baseline > device_total or device_minimum > device_baseline:
        raise U4BenchmarkValidationError(
            "device free-memory observations contradict their baseline/total"
        )
    if (
        int(memory["device_lane_free_delta_bytes"])
        != device_baseline - device_minimum
    ):
        raise U4BenchmarkValidationError(
            "device lane free-memory delta contradicts its observations"
        )
    process_measured = bool(identity["device_process_peak_memory_measured"])
    if process_measured != ("device_process_peak_bytes" in memory):
        raise U4BenchmarkValidationError(
            "device process-peak marker and memory field disagree"
        )

    prepared, geocentric_prepared = _validate_explain(identity)
    if source_root is not None:
        _validate_source_bindings(identity, source_root.resolve())
    if require_accepted:
        _require_accepted(identity, prepared, geocentric_prepared)
    return {
        "schema": "cugeo.proj.usd.u4-geometry-validation.v1",
        "status": "accepted" if require_accepted else "validated",
        "validator_source_sha256": _sha256(pathlib.Path(__file__)),
        "input_schema": record_schema,
        "samples_per_mode": sample_count,
        "summaries": {
            mode: {
                "median_wall_ms": expected_summaries[mode]["median_wall_ms"],
                "p97_5_wall_ms": expected_summaries[mode]["p97_5_wall_ms"],
            }
            for mode in MODES
        },
        "host_peak_rss_delta_bytes": memory["host_peak_rss_delta_bytes"],
        "device_process_peak_bytes": memory.get("device_process_peak_bytes"),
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
            raise U4BenchmarkValidationError(
                f"line {line_number} is not JSON: {error}"
            ) from error
        if not isinstance(value, dict):
            raise U4BenchmarkValidationError(
                f"line {line_number} must contain one JSON object"
            )
        records.append(value)
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", help="JSONL results path, or - for stdin")
    parser.add_argument(
        "--source-root",
        type=pathlib.Path,
        default=ROOT,
        help="source tree whose digests must match the benchmark identity",
    )
    parser.add_argument(
        "--require-accepted",
        action="store_true",
        help="also enforce formal qualification, storage, validation, and sampling gates",
    )
    args = parser.parse_args()
    try:
        result = validate_records(
            _load_records(args.results),
            source_root=args.source_root,
            require_accepted=args.require_accepted,
        )
    except (OSError, U4BenchmarkValidationError, json.JSONDecodeError) as error:
        print(f"USD U4 benchmark validation failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
