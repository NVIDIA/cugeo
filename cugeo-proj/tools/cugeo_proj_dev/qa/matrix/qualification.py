# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The qualification stage of the QA matrix.

The stage accepts a qualified profile only when the registry links numerical
evidence that passes for the current source, registry and CUDA build.
"""

from __future__ import annotations

import hashlib
import pathlib
import re
from typing import Any

from ...qualification.identity import HELMERT_GENERATOR
from .common import (
    CheckResult,
    GPU_BACKENDS,
    _coordinate_implementation,
    _coordinate_profiles,
    _directions,
    _field,
    _implementations,
    _profile_context,
    _profiles,
    _validate_json_reference,
)
from .evidence import (
    _cuda_build_source_digest,
    _evidence_directions,
    _evidence_passes_runtime,
    _shared_profile_evidence_directions,
    _source_bundle_matches_commit,
)


def _evidence_references(implementation: dict[str, Any]) -> list[Any]:
    value = _field(
        implementation, "qualification_records", "qualification_evidence", "evidence"
    )
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _horizontal_budget(profile: dict[str, Any]) -> float | None:
    budget = profile.get("numerical_budget")
    if not isinstance(budget, dict):
        return None
    value = _field(
        budget,
        "target_horizontal_metres",
        "horizontal_metres",
        "horizontal_tolerance_metres",
    )
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
        return float(value)
    return None


def _coordinate_expected_units(
    family: str, profile: dict[str, Any], implementation_id: str
) -> set[tuple[str, str, str, str]]:
    profile_id = str(profile.get("id"))
    directions = _directions(profile)
    variants = (
        set(profile.get("epoch_modes", [])) if family == "helmert" else {"default"}
    )
    operation_id = f"{family if family == 'helmert' else 'frame'}:{profile_id}"
    return {
        (operation_id, direction, variant, implementation_id)
        for direction in directions
        for variant in variants
    }


def _coordinate_lane_id(identity: dict[str, Any]) -> str | None:
    lane = identity.get("lane")
    compute_capability = (
        lane.get("compute_capability") if isinstance(lane, dict) else None
    )
    if (
        not isinstance(compute_capability, str)
        or re.fullmatch(r"[0-9]+\.[0-9]+", compute_capability) is None
    ):
        return None
    return f"local-sm{compute_capability.replace('.', '')}"


def _coordinate_numerical_identity_matches_repository(
    record: dict[str, Any],
    identity: dict[str, Any],
    root: pathlib.Path,
    context: str,
    errors: list[str],
) -> bool:
    source = record.get("source_identity")
    if not isinstance(source, dict):
        errors.append(f"{context}: missing source identity")
        return False
    registry_path = root / "registry/operations.json"
    current_registry_sha = (
        hashlib.sha256(registry_path.read_bytes()).hexdigest()
        if registry_path.is_file()
        else None
    )
    if identity.get("registry_sha256") != current_registry_sha:
        errors.append(f"{context}: current registry does not match evidence")
        return False
    if not _source_bundle_matches_commit(
        source.get("source_bundle"),
        identity.get("commit"),
        root,
        HELMERT_GENERATOR,
        context,
        errors,
    ):
        return False
    member_hashes = identity.get("members")
    if not isinstance(member_hashes, dict) or (
        member_hashes.get("registry/operations.json") != identity.get("registry_sha256")
        or member_hashes.get(HELMERT_GENERATOR)
        != source.get("generator_sha256")
    ):
        errors.append(f"{context}: source identity aliases disagree with bundle")
        return False
    declared_lane = record.get("lane")
    lane = identity.get("lane")
    if not isinstance(declared_lane, dict) or not isinstance(lane, dict):
        errors.append(f"{context}: missing exact CUDA lane identity")
        return False
    lane_aliases = {
        "device_uuid": lane.get("device_uuid"),
        "compute_capability": lane.get("compute_capability"),
        "driver_version": lane.get("driver_version"),
        "runtime_version": lane.get("runtime_version"),
        "library_sha256": identity.get("library_sha256"),
        "source_bundle_sha256": identity.get("bundle_digest"),
    }
    if declared_lane.get("backend") != "cuda" or any(
        declared_lane.get(field) != expected for field, expected in lane_aliases.items()
    ):
        errors.append(f"{context}: declared lane does not match evidence identity")
        return False
    return True


def _coordinate_qualification_records(
    registry: dict[str, Any], root: pathlib.Path, errors: list[str]
) -> dict[str, tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]]:
    """Validate shared Helmert/frame evidence and index it by registry profile."""
    records: dict[str, tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]] = {}
    validated: dict[
        str, tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]
    ] = {}
    for family, profile in _coordinate_profiles(registry):
        if profile.get("status") != "qualified":
            continue
        profile_id = str(profile.get("id", "<missing>"))
        implementation = _coordinate_implementation(profile)
        if implementation is None or implementation.get("status") != "qualified":
            errors.append(
                f"coordinate {family} profile {profile_id!r}: qualified profile has no qualified implementation"
            )
            continue
        impl_id = str(implementation.get("id", "<missing>"))
        references = implementation.get("qualification_records")
        if not isinstance(references, list) or not references:
            errors.append(
                f"coordinate {family} profile {profile_id!r} implementation {impl_id!r}: qualified implementation has no qualification records"
            )
            continue
        if len(references) != 1:
            errors.append(
                f"coordinate {family} profile {profile_id!r} implementation {impl_id!r}: expected one shared Helmert/frame qualification record"
            )
            continue
        reference = references[0]
        if reference not in validated:
            context = f"typed coordinate qualification record {reference!r}"
            record = _validate_json_reference(root, reference, context, errors)
            if not isinstance(record, dict):
                continue
            try:
                outcomes = record["outcomes"]
                source = record["source_identity"]
                bundle = source["source_bundle"]
                environment = record["environment"]
                cases = record["case"]["cases"]
                if outcomes.get("result") != "pass" or outcomes.get("gpu") != "executed":
                    raise ValueError("record is not a passing GPU run")
                members = {
                    member["path"]: member["sha256"] for member in bundle["members"]
                }
                identity = {
                    "commit": source["git_head"],
                    "library_sha256": source["library"]["sha256"],
                    "bundle_digest": bundle["sha256"],
                    "members": members,
                    "lane": environment["cuda"],
                    "registry_sha256": source["registry_sha256"],
                }
                units = []
                for case in cases:
                    if case.get("result") != "pass" or case.get("row_semantics") != "pass":
                        raise ValueError("record contains a non-passing case")
                    operation_id = case["operation_id"]
                    artifacts = (
                        [case["artifact_id"]]
                        if operation_id.startswith("frame:")
                        else case["cuda_artifacts"]
                    )
                    units.extend(
                        {
                            "operation_id": operation_id,
                            "direction": case["direction"],
                            "variant": case.get("epoch_mode", "default"),
                            "artifact_id": artifact,
                        }
                        for artifact in artifacts
                    )
            except (KeyError, TypeError, ValueError) as error:
                errors.append(f"{context}: {error}")
                continue
            if not _coordinate_numerical_identity_matches_repository(
                record, identity, root, context, errors
            ):
                continue
            validated[reference] = (record, identity, units)
        if reference not in validated:
            continue
        record, identity, units = validated[reference]
        evidence_lane = _coordinate_lane_id(identity)
        if implementation.get("qualification_lanes") != [evidence_lane]:
            errors.append(
                f"coordinate {family} profile {profile_id!r} implementation {impl_id!r}: qualification_lanes do not exactly match evidence lane {evidence_lane!r}"
            )
            continue
        observed = {
            (
                str(unit.get("operation_id")),
                str(unit.get("direction")),
                str(unit.get("variant")),
                str(unit.get("artifact_id")),
            )
            for unit in units
        }
        expected = _coordinate_expected_units(family, profile, impl_id)
        missing = sorted(expected - observed)
        if missing:
            errors.append(
                f"coordinate {family} profile {profile_id!r} implementation {impl_id!r}: qualification evidence is missing {missing}"
            )
            continue
        records[profile_id] = (record, identity, units)
    return records


def check_qualification(registry: Any, root: pathlib.Path) -> CheckResult:
    result = CheckResult("qualification")
    if not isinstance(registry, dict) or not isinstance(
        registry.get("operations"), list
    ):
        result.errors.append(
            "registry: cannot check qualification without an operations list"
        )
        return result
    qualified = 0
    expected_cuda_source_digest = _cuda_build_source_digest(root)
    for operation in registry["operations"]:
        if not isinstance(operation, dict):
            continue
        family = str(operation.get("family", "<missing>"))
        for index, profile in enumerate(_profiles(operation)):
            context = _profile_context(family, profile, index)
            if profile.get("status") == "unsupported":
                continue
            implementations = _implementations(profile)
            passing_impls = 0
            for impl_index, implementation in enumerate(implementations):
                impl_id = implementation.get("id")
                impl_context = f"{context} implementation {impl_id or impl_index!r}"
                is_qualified = (
                    implementation.get("qualified") is True
                    or implementation.get("status") == "qualified"
                )
                references = _evidence_references(implementation)
                if not is_qualified:
                    continue
                if not references:
                    result.errors.append(
                        f"{impl_context}: qualified implementation has no qualification records"
                    )
                    continue
                runtime_pass = False
                covered_directions: set[str] = set()
                for evidence_index, reference in enumerate(references):
                    evidence_context = (
                        f"{impl_context} qualification record {evidence_index}"
                    )
                    record = _validate_json_reference(
                        root, reference, evidence_context, result.errors
                    )
                    if _evidence_passes_runtime(
                        record,
                        str(profile.get("id")),
                        str(impl_id),
                        implementation.get("backend"),
                        _horizontal_budget(profile),
                        profile,
                        expected_cuda_source_digest,
                        root,
                        evidence_context,
                        result.errors,
                    ):
                        runtime_pass = True
                        shared_directions = _shared_profile_evidence_directions(
                            record, str(profile.get("id"))
                        )
                        covered_directions.update(
                            shared_directions or _evidence_directions(record)
                        )
                required_directions = _directions(profile)
                if _directions(implementation) != required_directions:
                    result.errors.append(
                        f"{impl_context}: qualified implementation directions do not match profile directions"
                    )
                    runtime_pass = False
                if runtime_pass and covered_directions != required_directions:
                    result.errors.append(
                        f"{impl_context}: qualification evidence directions "
                        f"{sorted(covered_directions)} do not cover {sorted(required_directions)}"
                    )
                    runtime_pass = False
                if runtime_pass and implementation.get("backend") in GPU_BACKENDS:
                    passing_impls += 1
                    qualified += 1
            if profile.get("status") == "qualified" and passing_impls == 0:
                result.errors.append(
                    f"{context}: profile is qualified but has no passing qualified implementation"
                )
            if profile.get("status") != "qualified":
                result.errors.append(
                    f"{context}: {profile.get('status')} profile has not reached native qualification"
                )
    coordinate_records = _coordinate_qualification_records(
        registry, root, result.errors
    )
    qualified += len(coordinate_records)
    result.notes.append(f"qualified implementation records checked: {qualified}")
    return result
