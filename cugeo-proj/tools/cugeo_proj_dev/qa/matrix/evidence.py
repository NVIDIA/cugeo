# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Source identity and runtime checks of linked qualification evidence.

A record's source bundle must match its recorded commit and the current tree.
Runtime checks read recorded results only; they never run a GPU.
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
import re
import subprocess
from typing import Any

from ...qualification.identity import NATIVE_PROFILES_GENERATOR, release_source_paths
from .common import GPU_BACKENDS, SHA256_PATTERN, _directions, _field

CUDA_BUILD_SOURCE_PATHS = (
    "kernels/cuda/utm.cu",
    "kernels/cuda/projections/tmerc_general.cu",
    "kernels/cuda/projections/cylindrical.cu",
    "kernels/cuda/projections/conformal.cu",
    "kernels/cuda/projections/equal_area.cu",
    "kernels/cuda/projections/azimuthal.cu",
    "kernels/cuda/projections/sinu_robin.cu",
    "kernels/cuda/projections/world.cu",
    "kernels/cuda/projections/specialized.cu",
    "kernels/cuda/projections/repair.cu",
    "kernels/cuda/arrow.cu",
    "kernels/cuda/common/runtime.cuh",
    "kernels/cuda/generated/cuda_argument_layouts.cuh",
    "registry/cuda_argument_layouts.json",
)


def _cuda_build_source_digest(root: pathlib.Path) -> str | None:
    digest = hashlib.sha256()
    for relative in CUDA_BUILD_SOURCE_PATHS:
        path = root / relative
        if not path.is_file():
            return None
        digest.update(relative.encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


_RELEASE_METADATA_KEYS = frozenset(
    {
        "qualification_lanes",
        "qualification_records",
        "qualification_evidence",
        "performance_evidence",
        "evidence",
        "qualified",
    }
)


def _registry_contract_view(value: Any) -> Any:
    """Remove release-state fields while preserving executable registry semantics."""
    if isinstance(value, list):
        return [_registry_contract_view(item) for item in value]
    if not isinstance(value, dict):
        return value
    result = {}
    for key, item in value.items():
        if key in _RELEASE_METADATA_KEYS:
            continue
        if key == "status" and item in {
            "implemented",
            "implemented-unqualified",
            "qualified",
        }:
            result[key] = "implemented"
        else:
            result[key] = _registry_contract_view(item)
    return result


def _git_blob(root: pathlib.Path, commit: str, relative: str) -> bytes | None:
    try:
        return subprocess.run(
            ["git", "show", f"{commit}:{relative}"],
            cwd=root,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=15,
        ).stdout
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None


def _source_bundle_matches_commit(
    bundle: Any,
    commit: Any,
    root: pathlib.Path,
    generator: str,
    context: str,
    errors: list[str],
) -> bool:
    if (
        not isinstance(commit, str)
        or not re.fullmatch(r"[0-9a-f]{40}", commit)
        or not isinstance(bundle, dict)
        or not isinstance(bundle.get("members"), list)
        or not SHA256_PATTERN.fullmatch(str(bundle.get("sha256", "")))
    ):
        errors.append(f"{context}: evidence needs a complete exact source bundle")
        return False

    members = bundle["members"]
    if any(
        not isinstance(member, dict)
        or not isinstance(member.get("path"), str)
        or not SHA256_PATTERN.fullmatch(str(member.get("sha256", "")))
        for member in members
    ):
        errors.append(f"{context}: source bundle has an invalid member identity")
        return False
    recorded_paths = [member["path"] for member in members]
    expected_paths = release_source_paths(generator, root)
    if recorded_paths != expected_paths:
        errors.append(f"{context}: source bundle member set is incomplete or unordered")
        return False

    aggregate = hashlib.sha256()
    for member in members:
        relative = member["path"]
        content = _git_blob(root, commit, relative)
        if content is None:
            errors.append(f"{context}: cannot resolve {relative!r} at evidence commit")
            return False
        if hashlib.sha256(content).hexdigest() != member["sha256"]:
            errors.append(f"{context}: stale source-bundle digest for {relative!r}")
            return False
        aggregate.update(relative.encode("utf-8"))
        aggregate.update(b"\0")
        aggregate.update(content)
        aggregate.update(b"\0")

        current_path = root / relative
        if not current_path.is_file():
            errors.append(f"{context}: current source bundle is missing {relative!r}")
            return False
        current_content = current_path.read_bytes()
        if relative == "registry/operations.json":
            try:
                recorded_contract = _registry_contract_view(json.loads(content))
                current_contract = _registry_contract_view(json.loads(current_content))
            except (UnicodeError, json.JSONDecodeError):
                errors.append(f"{context}: registry source bundle is unreadable")
                return False
            if recorded_contract != current_contract:
                errors.append(
                    f"{context}: current registry contract differs from evidence"
                )
                return False
        elif hashlib.sha256(current_content).hexdigest() != member["sha256"]:
            errors.append(f"{context}: current source differs for {relative!r}")
            return False

    if aggregate.hexdigest() != bundle["sha256"]:
        errors.append(f"{context}: source-bundle aggregate digest is stale")
        return False
    return True


def _qualification_identity_matches_repository(
    source_identity: dict[str, Any],
    root: pathlib.Path,
    context: str,
    errors: list[str],
) -> bool:
    commit = source_identity.get("git_head")
    bundle = source_identity.get("source_bundle")
    if source_identity.get("git_status") != "":
        errors.append(f"{context}: qualification evidence needs a clean commit")
        return False
    if not _source_bundle_matches_commit(
        bundle,
        commit,
        root,
        NATIVE_PROFILES_GENERATOR,
        context,
        errors,
    ):
        return False
    member_hashes = {member["path"]: member["sha256"] for member in bundle["members"]}
    if member_hashes.get("registry/operations.json") != source_identity.get(
        "registry_sha256"
    ) or member_hashes.get(NATIVE_PROFILES_GENERATOR) != source_identity.get(
        "generator_sha256"
    ):
        errors.append(f"{context}: qualification source aliases disagree with bundle")
        return False
    return True


def _evidence_directions(record: Any) -> set[str]:
    if not isinstance(record, dict) or not isinstance(record.get("semantics"), dict):
        return set()
    direction = record["semantics"].get("direction")
    if direction == "bidirectional":
        return {"forward", "inverse"}
    if direction in {"forward", "inverse"}:
        return {direction}
    if isinstance(direction, list):
        return {value for value in direction if value in {"forward", "inverse"}}
    return set()


def _shared_profile_evidence_directions(record: Any, profile_id: str) -> set[str]:
    """Return passing directions from the registry-wide CUDA qualification record."""
    if not isinstance(record, dict) or not isinstance(record.get("profiles"), list):
        return set()
    matches = [
        profile
        for profile in record["profiles"]
        if isinstance(profile, dict) and profile.get("profile_id") == profile_id
    ]
    if len(matches) != 1 or not isinstance(matches[0].get("directions"), dict):
        return set()
    return {
        direction
        for direction, outcome in matches[0]["directions"].items()
        if direction in {"forward", "inverse"}
        and isinstance(outcome, dict)
        and outcome.get("result") == "pass"
    }


def _expand_crs_specification(value: Any) -> list[str]:
    if isinstance(value, str):
        match = re.fullmatch(r"EPSG:(\d+)-(\d+)", value)
        if not match:
            return [value]
        first, last = (int(part) for part in match.groups())
        return [f"EPSG:{code}" for code in range(first, last + 1)]
    if isinstance(value, dict):
        return [
            crs
            for nested in value.values()
            for crs in _expand_crs_specification(nested)
        ]
    return []


def _canonical_crs_pairs(
    profile: dict[str, Any], direction: str
) -> set[tuple[str, str]]:
    source = profile.get("source")
    targets = _expand_crs_specification(profile.get("target", profile.get("targets")))
    if not isinstance(source, str):
        return set()
    if direction == "forward":
        return {(source, target) for target in targets}
    return {(target, source) for target in targets}


def _shared_profile_evidence_passes_runtime(
    record: dict[str, Any],
    profile_id: str,
    impl_id: str,
    backend: Any,
    profile_budget: float | None,
    profile_contract: dict[str, Any] | None,
    expected_cuda_source_digest: str | None,
    root: pathlib.Path,
    context: str,
    errors: list[str],
) -> bool:
    """Validate one profile inside the registry-wide public CUDA record."""
    profiles = record.get("profiles")
    matches = (
        [
            profile
            for profile in profiles
            if isinstance(profile, dict) and profile.get("profile_id") == profile_id
        ]
        if isinstance(profiles, list)
        else []
    )
    if len(matches) != 1:
        errors.append(
            f"{context}: shared evidence must contain exactly one profile {profile_id!r}"
        )
        return False
    profile = matches[0]
    if profile_contract is None:
        errors.append(f"{context}: canonical profile contract is unavailable")
        return False
    if profile.get("scope") != profile_contract.get("scope"):
        errors.append(
            f"{context}: shared evidence profile scope does not match registry"
        )
        return False
    recorded_profile_tolerance = profile.get("horizontal_tolerance_metres")
    if (
        not isinstance(recorded_profile_tolerance, (int, float))
        or isinstance(recorded_profile_tolerance, bool)
        or not math.isfinite(recorded_profile_tolerance)
        or recorded_profile_tolerance != profile_budget
    ):
        errors.append(
            f"{context}: shared evidence profile tolerance does not match registry"
        )
        return False
    outcomes = record.get("outcomes")
    result_counts = (
        outcomes.get("directions_by_result") if isinstance(outcomes, dict) else None
    )
    if not isinstance(outcomes, dict) or outcomes.get("result") not in {
        "pass",
        "partial",
    }:
        errors.append(f"{context}: shared evidence has no successful top-level outcome")
        return False
    if not isinstance(result_counts, dict) or result_counts.get("fail", 0) != 0:
        errors.append(f"{context}: shared evidence contains failed direction results")
        return False
    environment = record.get("environment")
    if backend in GPU_BACKENDS and not (
        isinstance(environment, dict) and isinstance(environment.get("cuda"), dict)
    ):
        errors.append(
            f"{context}: shared GPU evidence has no executed CUDA environment"
        )
        return False
    source_identity = record.get("source_identity")
    identity_hashes = (
        source_identity.get("registry_sha256"),
        source_identity.get("generator_sha256"),
        source_identity.get("library", {}).get("sha256")
        if isinstance(source_identity, dict)
        and isinstance(source_identity.get("library"), dict)
        else None,
    )
    if not (
        isinstance(source_identity, dict)
        and isinstance(source_identity.get("git_head"), str)
        and re.fullmatch(r"[0-9a-f]{40}", source_identity["git_head"])
        and source_identity.get("git_status") == ""
        and all(
            isinstance(value, str) and SHA256_PATTERN.fullmatch(value)
            for value in identity_hashes
        )
    ):
        errors.append(
            f"{context}: shared evidence needs a clean commit and exact registry, "
            "generator, and library SHA-256 identities"
        )
        return False
    if (
        expected_cuda_source_digest is None
        or source_identity.get("cuda_source_sha256") != expected_cuda_source_digest
    ):
        errors.append(f"{context}: shared evidence CUDA source identity is stale")
        return False
    if not _qualification_identity_matches_repository(
        source_identity, root, context, errors
    ):
        return False
    numerics = record.get("numerics")
    tolerance = (
        _field(
            numerics,
            "horizontal_tolerance_metres",
            "maximum_horizontal_error_metres",
        )
        if isinstance(numerics, dict)
        else None
    )
    if (
        not isinstance(tolerance, (int, float))
        or isinstance(tolerance, bool)
        or not math.isfinite(tolerance)
        or tolerance <= 0
    ):
        errors.append(
            f"{context}: shared evidence has no positive horizontal tolerance"
        )
        return False
    if profile_budget is not None and tolerance > profile_budget:
        errors.append(
            f"{context}: evidence tolerance {tolerance!r} exceeds profile budget {profile_budget!r}"
        )
        return False
    directions = profile.get("directions")
    if not isinstance(directions, dict) or not directions:
        errors.append(f"{context}: shared profile has no direction results")
        return False
    if set(directions) != _directions(profile_contract):
        errors.append(
            f"{context}: shared evidence directions do not match the profile contract"
        )
        return False
    passed = True
    for direction, outcome in directions.items():
        direction_context = f"{context} {direction}"
        if direction not in {"forward", "inverse"} or not isinstance(outcome, dict):
            errors.append(f"{direction_context}: invalid direction result")
            passed = False
            continue
        if outcome.get("result") != "pass":
            errors.append(
                f"{direction_context}: evidence result is {outcome.get('result')!r}, not 'pass'"
            )
            passed = False
        if outcome.get("expected_native_support") is not True:
            errors.append(f"{direction_context}: native support was not expected")
            passed = False
        if outcome.get("status_mismatch_count") != 0:
            errors.append(f"{direction_context}: row-status mismatches were recorded")
            passed = False
        if outcome.get("failed_row_non_nan_count") != 0:
            errors.append(
                f"{direction_context}: failed rows produced non-NaN ordinates"
            )
            passed = False
        rows = outcome.get("rows")
        comparison_rows = outcome.get("comparison_rows")
        if (
            not isinstance(rows, int)
            or isinstance(rows, bool)
            or rows <= 0
            or not isinstance(comparison_rows, int)
            or isinstance(comparison_rows, bool)
            or comparison_rows <= 0
            or comparison_rows > rows
        ):
            errors.append(f"{direction_context}: invalid row/comparison counts")
            passed = False
        rows_by_status = outcome.get("actual_rows_by_status")
        if not isinstance(rows_by_status, dict) or not rows_by_status:
            errors.append(
                f"{direction_context}: passing evidence needs row-status counts"
            )
            passed = False
        if outcome.get("expected_rows_by_status") != rows_by_status:
            errors.append(
                f"{direction_context}: expected and actual status counts differ"
            )
            passed = False
        maximum_error = outcome.get("maximum_horizontal_error_metres")
        if (
            not isinstance(maximum_error, (int, float))
            or isinstance(maximum_error, bool)
            or not math.isfinite(maximum_error)
            or maximum_error < 0
            or maximum_error > tolerance
        ):
            errors.append(
                f"{direction_context}: maximum error {maximum_error!r} exceeds evidence tolerance {tolerance!r}"
            )
            passed = False
        pairs = outcome.get("pairs")
        if not isinstance(pairs, list) or not pairs:
            errors.append(
                f"{direction_context}: no concrete public CRS pairs were executed"
            )
            passed = False
            continue
        if outcome.get("concrete_pairs") != len(pairs):
            errors.append(
                f"{direction_context}: concrete-pair count does not match pair records"
            )
            passed = False
        pair_outcomes = outcome.get("pair_results_by_outcome")
        if not isinstance(pair_outcomes, dict) or pair_outcomes.get("pass") != len(
            pairs
        ):
            errors.append(
                f"{direction_context}: pair outcome counts do not prove every pair passed"
            )
            passed = False
        pair_ids: set[tuple[str, str]] = set()
        for pair_index, pair in enumerate(pairs):
            if not isinstance(pair, dict) or pair.get("result") != "pass":
                errors.append(
                    f"{direction_context} pair {pair_index}: concrete pair did not pass"
                )
                passed = False
                continue
            pair_id = (str(pair.get("source")), str(pair.get("target")))
            if pair_id in pair_ids:
                errors.append(
                    f"{direction_context} pair {pair_index}: duplicate concrete CRS pair"
                )
                passed = False
            pair_ids.add(pair_id)
            pair_maximum = pair.get("maximum_horizontal_error_metres")
            pair_rows = pair.get("rows")
            pair_comparisons = pair.get("comparison_rows")
            if (
                pair.get("status_mismatch_count") != 0
                or pair.get("failed_row_non_nan_count") != 0
                or pair.get("expected_rows_by_status")
                != pair.get("actual_rows_by_status")
                or not isinstance(pair_rows, int)
                or isinstance(pair_rows, bool)
                or pair_rows <= 0
                or not isinstance(pair_comparisons, int)
                or isinstance(pair_comparisons, bool)
                or pair_comparisons <= 0
                or pair_comparisons > pair_rows
                or not isinstance(pair_maximum, (int, float))
                or isinstance(pair_maximum, bool)
                or not math.isfinite(pair_maximum)
                or pair_maximum < 0
                or pair_maximum > tolerance
            ):
                errors.append(
                    f"{direction_context} pair {pair_index}: invalid row semantics or numerical result"
                )
                passed = False
            prepared = pair.get("prepared_identity")
            artifacts = (
                set(prepared.get("cuda_artifacts", []))
                if isinstance(prepared, dict)
                and isinstance(prepared.get("cuda_artifacts"), list)
                else set()
            )
            if isinstance(prepared, dict) and isinstance(
                prepared.get("artifact_id"), str
            ):
                artifacts.add(prepared["artifact_id"])
            if (
                not isinstance(prepared, dict)
                or impl_id not in artifacts
                or prepared.get("backend") != backend
                or prepared.get("source_digest") != expected_cuda_source_digest
            ):
                errors.append(
                    f"{direction_context} pair {pair_index}: prepared identity does not select {impl_id!r}"
                )
                passed = False
            plan_identity = pair.get("plan_identity")
            if (
                not isinstance(plan_identity, dict)
                or plan_identity.get("method_profile") != profile_id
                or plan_identity.get("direction") != direction
                or plan_identity.get("semantic_registry_digest")
                != source_identity.get("registry_sha256")
            ):
                errors.append(
                    f"{direction_context} pair {pair_index}: plan identity does not bind to profile, direction, and registry"
                )
                passed = False
        expected_pair_ids = _canonical_crs_pairs(profile_contract, direction)
        if pair_ids != expected_pair_ids:
            errors.append(
                f"{direction_context}: concrete CRS pairs do not exactly cover the registry"
            )
            passed = False
    return passed


def _evidence_passes_runtime(
    record: Any,
    profile_id: str,
    impl_id: str,
    backend: Any,
    profile_budget: float | None,
    profile_contract: dict[str, Any] | None,
    expected_cuda_source_digest: str | None,
    root: pathlib.Path,
    context: str,
    errors: list[str],
) -> bool:
    if not isinstance(record, dict):
        return False
    if isinstance(record.get("profiles"), list):
        return _shared_profile_evidence_passes_runtime(
            record,
            profile_id,
            impl_id,
            backend,
            profile_budget,
            profile_contract,
            expected_cuda_source_digest,
            root,
            context,
            errors,
        )
    if backend in GPU_BACKENDS:
        errors.append(
            f"{context}: CUDA qualification requires a registry-wide public-runtime record with exact source identity"
        )
        return False
    implementation = record.get("implementation")
    if not isinstance(implementation, dict):
        errors.append(f"{context}: evidence has no implementation object")
        return False
    if implementation.get("artifact_id") != impl_id:
        errors.append(f"{context}: evidence artifact_id does not match {impl_id!r}")
    if backend and implementation.get("backend") != backend:
        errors.append(f"{context}: evidence backend does not match {backend!r}")
    for required in ("case", "semantics", "environment", "numerics", "provenance"):
        if not isinstance(record.get(required), dict):
            errors.append(f"{context}: evidence has no {required} object")
    if not _evidence_directions(record):
        errors.append(
            f"{context}: evidence does not identify forward or inverse direction"
        )
    numerics = record.get("numerics")
    tolerance = (
        numerics.get("horizontal_tolerance_metres")
        if isinstance(numerics, dict)
        else None
    )
    if (
        not isinstance(tolerance, (int, float))
        or isinstance(tolerance, bool)
        or not math.isfinite(tolerance)
        or tolerance <= 0
    ):
        errors.append(f"{context}: evidence has no positive horizontal tolerance")
    elif profile_budget is not None and tolerance > profile_budget:
        errors.append(
            f"{context}: evidence tolerance {tolerance!r} exceeds profile budget {profile_budget!r}"
        )
    outcomes = record.get("outcomes")
    if not isinstance(outcomes, dict):
        errors.append(f"{context}: evidence has no outcomes object")
        return False
    if outcomes.get("result") != "pass":
        errors.append(
            f"{context}: evidence result is {outcomes.get('result')!r}, not 'pass'"
        )
        return False
    if backend in GPU_BACKENDS and outcomes.get("gpu") in {
        "untested",
        "unavailable",
        False,
    }:
        errors.append(f"{context}: GPU evidence explicitly says runtime was not tested")
        return False
    rows_by_status = outcomes.get("rows_by_status")
    if not isinstance(rows_by_status, dict) or not rows_by_status:
        errors.append(f"{context}: passing evidence needs non-empty rows_by_status")
        return False
    maximum_error = outcomes.get("maximum_horizontal_error_metres")
    if (
        not isinstance(maximum_error, (int, float))
        or isinstance(maximum_error, bool)
        or not math.isfinite(maximum_error)
        or maximum_error < 0
    ):
        errors.append(
            f"{context}: passing evidence needs maximum_horizontal_error_metres"
        )
        return False
    if isinstance(tolerance, (int, float)) and maximum_error > tolerance:
        errors.append(
            f"{context}: maximum error {maximum_error!r} exceeds evidence tolerance {tolerance!r}"
        )
        return False
    return True
