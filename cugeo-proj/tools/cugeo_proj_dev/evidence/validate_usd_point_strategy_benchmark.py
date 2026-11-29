#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate one source-bound cugeo-proj USD point-strategy JSONL stream."""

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
SCHEMA_PATH = ROOT / "integrations/usd/point-strategy-benchmark-schema.json"
MODES = (
    "ordinary-preprojected",
    "foreign-preprojected",
    "pageable-end-to-end",
    "pinned-end-to-end",
)
FORMAL_SCHEMA = "cugeo.proj.usd.point-strategy-benchmark.v1"


class PointStrategyValidationError(RuntimeError):
    """The point-strategy records are not a coherent evidence set."""


def _sha256(path: pathlib.Path) -> str:
    if not path.is_file():
        raise PointStrategyValidationError(f"source-bound file is missing: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _nearest_rank(values: list[float], probability: float) -> float:
    if not values:
        raise PointStrategyValidationError("cannot summarize an empty sample set")
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(probability * len(ordered)) - 1)]


def _close(name: str, recorded: Any, expected: float) -> None:
    if (
        isinstance(recorded, bool)
        or not isinstance(recorded, (int, float))
        or not math.isfinite(float(recorded))
        or not math.isclose(float(recorded), expected, rel_tol=1e-12, abs_tol=1e-12)
    ):
        raise PointStrategyValidationError(
            f"{name} does not match raw samples: {recorded!r} != {expected!r}"
        )


def recompute_summary(
    schema: str,
    rows: int,
    samples: list[dict[str, Any]],
) -> dict[str, Any]:
    """Recompute the emitted nearest-rank summary from raw samples."""

    walls = {
        mode: [float(sample["measurements"][mode]["wall_ms"]) for sample in samples]
        for mode in MODES
    }
    medians = {mode: _nearest_rank(walls[mode], 0.5) for mode in MODES}
    first = samples[0]["measurements"][MODES[0]]
    return {
        "schema": schema,
        "kind": "summary",
        "modes": {
            mode: {
                "median_ms": medians[mode],
                "p97_5_ms": _nearest_rank(walls[mode], 0.975),
                "median_points_per_second": rows * 1000.0 / medians[mode],
            }
            for mode in MODES
        },
        "median_ratio_foreign_over_ordinary": (
            medians["foreign-preprojected"] / medians["ordinary-preprojected"]
        ),
        "p97_5_ratio_foreign_over_ordinary": (
            _nearest_rank(walls["foreign-preprojected"], 0.975)
            / _nearest_rank(walls["ordinary-preprojected"], 0.975)
        ),
        "median_ratio_pinned_over_pageable": (
            medians["pinned-end-to-end"] / medians["pageable-end-to-end"]
        ),
        "p97_5_ratio_pinned_over_pageable": (
            _nearest_rank(walls["pinned-end-to-end"], 0.975)
            / _nearest_rank(walls["pageable-end-to-end"], 0.975)
        ),
        "output_bytes": first["output_bytes"],
        "output_fnv1a64": first["output_fnv1a64"],
    }


def _validate_source_bindings(
    identity: dict[str, Any], source_root: pathlib.Path
) -> None:
    benchmark = source_root / "integrations/usd/benchmarks/point_strategy_benchmark.cpp"
    benchmark_schema = (
        source_root / "integrations/usd/point-strategy-benchmark-schema.json"
    )
    manifest_path = source_root / "integrations/usd/adapter-cuda-manifest.json"
    source_path = source_root / "integrations/usd/src/geometry/PointPacking.cu"
    header_path = source_root / "integrations/usd/src/geometry/PointPacking.h"
    expected = {
        "benchmark_source_sha256": _sha256(benchmark),
        "benchmark_schema_sha256": _sha256(benchmark_schema),
        "adapter_cuda_manifest_sha256": _sha256(manifest_path),
        "adapter_cuda_source_sha256": _sha256(source_path),
        "adapter_cuda_header_sha256": _sha256(header_path),
    }
    for field, digest in expected.items():
        if identity[field] != digest:
            raise PointStrategyValidationError(
                f"{field} does not bind the supplied source tree"
            )

    manifest = json.loads(manifest_path.read_text())
    members = manifest.get("source_state", {}).get("sources", [])
    if not members:
        raise PointStrategyValidationError("adapter manifest has no source members")
    member_digests: dict[str, str] = {}
    for member in members:
        if not isinstance(member, dict) or set(member) != {"path", "sha256"}:
            raise PointStrategyValidationError(
                "adapter manifest contains an invalid source member"
            )
        path = member["path"]
        digest = member["sha256"]
        if path in member_digests:
            raise PointStrategyValidationError(
                f"adapter manifest repeats source member {path}"
            )
        member_digests[path] = digest
        if _sha256(source_root / path) != digest:
            raise PointStrategyValidationError(
                f"adapter manifest source digest differs for {path}"
            )
    for path, field in (
        ("integrations/usd/src/geometry/PointPacking.cu", "adapter_cuda_source_sha256"),
        ("integrations/usd/src/geometry/PointPacking.h", "adapter_cuda_header_sha256"),
    ):
        if path not in member_digests:
            raise PointStrategyValidationError(
                f"adapter manifest does not bind required source member {path}"
            )
        if field is not None and member_digests[path] != identity[field]:
            raise PointStrategyValidationError(
                f"adapter manifest and identity disagree for {path}"
            )

    manifest_architectures = manifest.get("build_contract", {}).get(
        "cmake_cuda_architectures", []
    )
    recorded_architectures = identity["adapter_cuda_architectures"].split(",")
    expected_match = recorded_architectures == manifest_architectures
    if identity["adapter_manifest_matches_architectures"] != expected_match:
        raise PointStrategyValidationError(
            "adapter_manifest_matches_architectures contradicts the manifest"
        )


def _validate_explain(identity: dict[str, Any]) -> dict[str, Any]:
    try:
        plan = json.loads(identity["plan_explain"])
        prepared = json.loads(identity["prepared_explain"])
    except (KeyError, TypeError, json.JSONDecodeError) as error:
        raise PointStrategyValidationError(
            f"plan/prepared identity is not embedded valid JSON: {error}"
        ) from error
    if plan.get("schema") != "cugeo.proj.explain.v3":
        raise PointStrategyValidationError("unexpected logical plan explain schema")
    if prepared.get("schema") != "cugeo.proj.prepared-explain.v1":
        raise PointStrategyValidationError("unexpected prepared explain schema")
    if plan.get("semantic_fingerprint") != prepared.get("semantic_fingerprint"):
        raise PointStrategyValidationError(
            "logical and prepared semantic fingerprints differ"
        )
    if plan.get("source_crs") != identity["source_crs"] or plan.get(
        "target_crs"
    ) != identity["target_crs"]:
        raise PointStrategyValidationError(
            "logical plan CRS pair differs from benchmark identity"
        )
    return prepared


def _validate_measurement_contract(sample: dict[str, Any], position: int) -> None:
    measurements = sample["measurements"]
    output_identities = {
        (measurement["output_bytes"], measurement["output_fnv1a64"])
        for measurement in measurements.values()
    }
    if len(output_identities) != 1:
        raise PointStrategyValidationError(
            f"sample {position} modes do not identify the same USDC output"
        )
    for mode in MODES[:2]:
        for field in ("projection_ms", "transfer_ms", "representation_ms"):
            if float(measurements[mode][field]) != 0.0:
                raise PointStrategyValidationError(
                    f"sample {position} {mode} includes unexpected {field}"
                )
    for mode in MODES[2:]:
        for field in ("projection_ms", "transfer_ms", "representation_ms"):
            if float(measurements[mode][field]) <= 0.0:
                raise PointStrategyValidationError(
                    f"sample {position} {mode} omits required {field}"
                )
    for mode, measurement in measurements.items():
        wall = float(measurement["wall_ms"])
        for field in (
            "projection_ms",
            "transfer_ms",
            "representation_ms",
            "vt_array_construction_ms",
            "usd_authoring_ms",
            "usdc_save_ms",
            "reopen_ms",
        ):
            if float(measurement[field]) > wall:
                raise PointStrategyValidationError(
                    f"sample {position} {mode} {field} exceeds its wall time"
                )


def _require_accepted(
    identity: dict[str, Any],
    prepared: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    failures: list[str] = []
    if not identity["release_sampling_floor_met"]:
        failures.append("20-warmup/102-even-sample floor was not met")
    if not identity["adapter_manifest_matches_architectures"]:
        failures.append("adapter build architecture set differs from manifest")
    if identity["power_clock_controls"] == "unrecorded":
        failures.append("power/clock controls were not recorded")
    for field in (
        "median_ratio_foreign_over_ordinary",
        "p97_5_ratio_foreign_over_ordinary",
        "median_ratio_pinned_over_pageable",
        "p97_5_ratio_pinned_over_pageable",
    ):
        if float(summary[field]) > 1.0:
            failures.append(f"{field} regressed above 1.0")
    if failures:
        raise PointStrategyValidationError(
            "point-strategy benchmark does not satisfy release acceptance:\n- "
            + "\n- ".join(failures)
        )


def validate_records(
    records: list[dict[str, Any]],
    *,
    source_root: pathlib.Path | None = ROOT,
    require_accepted: bool = False,
) -> dict[str, Any]:
    """Validate schema, rotation, output identity, source binding, and summary."""

    schema = json.loads(SCHEMA_PATH.read_text())
    validator = jsonschema.Draft202012Validator(schema)
    errors = [
        f"record {index}: {error.message}"
        for index, record in enumerate(records)
        for error in validator.iter_errors(record)
    ]
    if errors:
        raise PointStrategyValidationError(
            "schema validation failed:\n- " + "\n- ".join(errors)
        )
    if len(records) == 1 and records[0].get("kind") == "unavailable":
        if require_accepted:
            raise PointStrategyValidationError("CUDA benchmark was unavailable")
        return {
            "schema": "cugeo.proj.usd.point-strategy-validation.v1",
            "status": "unavailable",
            "reason": records[0]["reason"],
        }
    if len(records) < 3 or records[0].get("kind") != "identity":
        raise PointStrategyValidationError(
            "evidence must begin with identity and contain samples plus one summary"
        )
    identity = records[0]
    record_schema = identity["schema"]
    if any(record["schema"] != record_schema for record in records):
        raise PointStrategyValidationError("benchmark record schemas are mixed")
    expected_floor = (
        int(identity["warmups"]) >= 20
        and int(identity["samples_per_mode"]) >= 102
        and int(identity["samples_per_mode"]) % 2 == 0
    )
    if bool(identity["release_sampling_floor_met"]) != expected_floor:
        raise PointStrategyValidationError(
            "release_sampling_floor_met contradicts warmup/sample configuration"
        )
    if tuple(identity["modes"]) != MODES:
        raise PointStrategyValidationError("identity mode order is not canonical")

    sample_count = int(identity["samples_per_mode"])
    if len(records) != sample_count + 2:
        raise PointStrategyValidationError(
            "record count does not match samples_per_mode and one summary"
        )
    samples = records[1:-1]
    summary = records[-1]
    stable_output: tuple[int, str] | None = None
    for index, sample in enumerate(samples):
        expected_order = [MODES[(index + position) % len(MODES)] for position in range(4)]
        if (
            sample.get("kind") != "sample"
            or sample["index"] != index
            or sample["order"] != expected_order
        ):
            raise PointStrategyValidationError(
                f"rotated sample sequence is invalid at sample {index}"
            )
        _validate_measurement_contract(sample, index)
        measurement = sample["measurements"][MODES[0]]
        current_output = (
            int(measurement["output_bytes"]),
            measurement["output_fnv1a64"],
        )
        if stable_output is not None and current_output != stable_output:
            raise PointStrategyValidationError(
                "point-strategy USDC output is not stable across samples"
            )
        stable_output = current_output

    if summary.get("kind") != "summary":
        raise PointStrategyValidationError("final record is not the summary")
    expected_summary = recompute_summary(
        record_schema, int(identity["rows"]), samples
    )
    if set(summary) != set(expected_summary):
        raise PointStrategyValidationError(
            "summary fields differ from the canonical field set"
        )
    for field in (
        "median_ratio_foreign_over_ordinary",
        "p97_5_ratio_foreign_over_ordinary",
        "median_ratio_pinned_over_pageable",
        "p97_5_ratio_pinned_over_pageable",
    ):
        _close(f"summary.{field}", summary[field], expected_summary[field])
    for mode in MODES:
        if set(summary["modes"][mode]) != set(expected_summary["modes"][mode]):
            raise PointStrategyValidationError(
                f"summary.{mode} fields differ from the canonical field set"
            )
        for field, value in expected_summary["modes"][mode].items():
            _close(f"summary.{mode}.{field}", summary["modes"][mode][field], value)
    for field in ("schema", "kind", "output_bytes", "output_fnv1a64"):
        if summary[field] != expected_summary[field]:
            raise PointStrategyValidationError(
                f"summary.{field} differs from raw samples"
            )

    prepared = _validate_explain(identity)
    if source_root is not None:
        _validate_source_bindings(identity, source_root.resolve())
    if require_accepted:
        _require_accepted(identity, prepared, summary)
    return {
        "schema": "cugeo.proj.usd.point-strategy-validation.v1",
        "status": "validated",
        "evidence_class": "benchmark",
        "rows": identity["rows"],
        "samples_per_mode": sample_count,
        "output_bytes": expected_summary["output_bytes"],
        "output_fnv1a64": expected_summary["output_fnv1a64"],
        "median_ratio_foreign_over_ordinary": expected_summary[
            "median_ratio_foreign_over_ordinary"
        ],
        "p97_5_ratio_foreign_over_ordinary": expected_summary[
            "p97_5_ratio_foreign_over_ordinary"
        ],
        "median_ratio_pinned_over_pageable": expected_summary[
            "median_ratio_pinned_over_pageable"
        ],
        "p97_5_ratio_pinned_over_pageable": expected_summary[
            "p97_5_ratio_pinned_over_pageable"
        ],
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", nargs="?", type=pathlib.Path)
    parser.add_argument("--source-root", type=pathlib.Path, default=ROOT)
    parser.add_argument("--require-accepted", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    try:
        text = args.jsonl.read_text() if args.jsonl is not None else sys.stdin.read()
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
        result = validate_records(
            records,
            source_root=args.source_root,
            require_accepted=args.require_accepted,
        )
    except (
        OSError,
        json.JSONDecodeError,
        PointStrategyValidationError,
    ) as error:
        print(f"point-strategy benchmark validation failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
