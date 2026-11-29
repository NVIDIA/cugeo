# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The inventory and contracts stages of the QA matrix.

The inventory stage checks the registry's projection family set. The
contracts stage checks each profile's states, directions and declared
contract fields.
"""

from __future__ import annotations

from typing import Any

from ...generation.registry_validation import validate_coordinate_registry
from ...registry.contract import validate_coordinate_contract
from .common import (
    CheckResult,
    PROFILE_STATES,
    PROJECTION_FAMILIES,
    _directions,
    _field,
    _has_field,
    _implementations,
    _nonempty,
    _profile_context,
    _profiles,
)


def check_inventory(registry: Any) -> CheckResult:
    result = CheckResult("inventory")
    if not isinstance(registry, dict):
        result.errors.append("registry: top level must be an object")
        return result
    if registry.get("schema_version") != 4:
        result.errors.append(
            f"registry: complete native program requires schema_version 4, found {registry.get('schema_version')!r}"
        )
    result.errors.extend(
        f"registry: {error}"
        for error in validate_coordinate_registry(registry.get("coordinate_operations"))
    )
    result.errors.extend(validate_coordinate_contract(registry))
    operations = registry.get("operations")
    if not isinstance(operations, list):
        result.errors.append("registry: operations must be a list")
        return result
    families: list[str] = []
    for index, operation in enumerate(operations):
        if not isinstance(operation, dict):
            result.errors.append(f"registry: operation {index} must be an object")
            continue
        family = operation.get("family")
        if not isinstance(family, str) or not family:
            result.errors.append(f"registry: operation {index} has no family")
            continue
        families.append(family)
        profiles = operation.get("profiles")
        if not isinstance(profiles, list) or not profiles:
            result.errors.append(
                f"family {family!r}: profiles must be a non-empty list"
            )
    duplicates = sorted({family for family in families if families.count(family) > 1})
    if duplicates:
        result.errors.append("registry: duplicate families: " + ", ".join(duplicates))
    observed = set(families)
    missing = sorted(PROJECTION_FAMILIES - observed)
    extra = sorted(observed - PROJECTION_FAMILIES)
    if missing:
        result.errors.append(
            "registry: missing projection families: " + ", ".join(missing)
        )
    if extra:
        result.errors.append(
            "registry: unexpected projection families: " + ", ".join(extra)
        )
    target_families = registry.get("target_families")
    if (
        not isinstance(target_families, list)
        or set(target_families) != PROJECTION_FAMILIES
    ):
        result.errors.append(
            "registry: target_families must contain the exact 24-family program inventory"
        )
    elif len(target_families) != len(PROJECTION_FAMILIES):
        result.errors.append("registry: target_families contains duplicate entries")
    result.notes.append(
        f"projection families: {len(observed & PROJECTION_FAMILIES)}/{len(PROJECTION_FAMILIES)}"
    )
    return result


def check_contracts(registry: Any) -> CheckResult:
    result = CheckResult("contracts")
    if not isinstance(registry, dict) or not isinstance(
        registry.get("operations"), list
    ):
        result.errors.append(
            "registry: cannot check contracts without an operations list"
        )
        return result
    profile_count = 0
    profile_ids: list[str] = []
    for operation in registry["operations"]:
        if not isinstance(operation, dict):
            continue
        family = operation.get("family", "<missing>")
        method = operation.get("method")
        if not isinstance(method, dict) or not _nonempty(method.get("proj_aliases")):
            result.errors.append(
                f"family {family!r}: method needs non-empty proj_aliases"
            )
        if not isinstance(method, dict) or not isinstance(
            method.get("authority_ids"), list
        ):
            result.errors.append(
                f"family {family!r}: method needs an authority_ids list"
            )
        for index, profile in enumerate(_profiles(operation)):
            profile_count += 1
            context = _profile_context(str(family), profile, index)
            profile_id = _field(profile, "id", "profile")
            if not isinstance(profile_id, str) or not profile_id:
                result.errors.append(f"{context}: missing non-empty id")
            else:
                profile_ids.append(profile_id)
            status = profile.get("status")
            if status not in PROFILE_STATES:
                result.errors.append(
                    f"{context}: status must be one of {sorted(PROFILE_STATES)}, found {status!r}"
                )
            if profile.get("scope") == "port-target-only" and status in {
                "implemented",
                "qualified",
            }:
                result.errors.append(
                    f"{context}: port-target-only scope cannot claim {status} status"
                )
            if status in {
                "planned",
                "repair-required",
            } and _implementations(profile):
                result.errors.append(
                    f"{context}: {status} profile cannot advertise implementations"
                )
            if status == "unsupported":
                if profile.get("scope") != "unsupported":
                    result.errors.append(
                        f"{context}: unsupported profile must use unsupported scope"
                    )
                if _implementations(profile):
                    result.errors.append(
                        f"{context}: unsupported profile cannot advertise implementations"
                    )
                reason = profile.get("unsupported_reason")
                if not isinstance(reason, dict) or not reason:
                    result.errors.append(
                        f"{context}: unsupported profile needs a non-empty unsupported_reason object"
                    )
                else:
                    for field in (
                        "code",
                        "category",
                        "operation_selection",
                        "fallback",
                    ):
                        if not _nonempty(reason.get(field)):
                            result.errors.append(
                                f"{context}: unsupported profile needs non-empty unsupported_reason.{field}"
                            )
            elif profile.get("scope") == "unsupported":
                result.errors.append(
                    f"{context}: unsupported scope requires unsupported status"
                )
            elif profile.get("unsupported_reason") is not None:
                result.errors.append(
                    f"{context}: unsupported_reason requires unsupported status"
                )
            if _directions(profile) != {"forward", "inverse"}:
                result.errors.append(
                    f"{context}: directions must contain exactly forward and inverse"
                )
            # These concepts are mandatory.  A schema may use the concise or
            # expanded spelling. Planned port targets may leave their oracle
            # list empty, but the contract field must be present.
            required_concepts = {
                "method identifiers": _field(
                    profile, "method_identifiers", "methods", "method"
                )
                or method,
                "geometry": _field(profile, "geometry"),
                "parameter contract": _field(
                    profile, "parameters", "parameter_contract"
                ),
                "axis policy": _field(profile, "axis_policy", "axes"),
                "row status contract": _field(
                    profile, "status_contract", "row_status_contract", "row_statuses"
                ),
                "stages": _field(profile, "stages"),
                "numerical budget": profile.get("numerical_budget"),
                "oracle corpus": _field(
                    profile, "oracle_corpora", "oracle_corpus", "qualification_cases"
                ),
            }
            domains = profile.get("implementation_limits")
            if isinstance(domains, dict):
                required_concepts["directional implementation limits"] = [
                    domains[direction] for direction in ("forward", "inverse")
                    if _nonempty(domains.get(direction))
                ]
            for concept, value in required_concepts.items():
                empty_planned_oracle = (
                    concept == "oracle corpus"
                    and status in {"planned", "repair-required"}
                    and _has_field(
                        profile,
                        "oracle_corpora",
                        "oracle_corpus",
                        "qualification_cases",
                    )
                )
                if not _nonempty(value) and not empty_planned_oracle:
                    result.errors.append(f"{context}: missing {concept}")
            if not _nonempty(profile.get("axis_semantics")):
                result.errors.append(f"{context}: missing axis semantics")
            if not _nonempty(profile.get("setup_validity")):
                result.errors.append(f"{context}: missing setup validity")
            if profile.get("dimensions") not in {2, 3, 4}:
                result.errors.append(f"{context}: dimensions must be 2, 3, or 4")
            parameters = profile.get("parameters")
            if isinstance(parameters, list):
                for parameter_index, parameter in enumerate(parameters):
                    if not isinstance(parameter, dict):
                        result.errors.append(
                            f"{context}: parameter {parameter_index} must be an object"
                        )
                        continue
                    for key in ("id", "presence", "unit"):
                        if not _nonempty(parameter.get(key)):
                            result.errors.append(
                                f"{context}: parameter {parameter_index} is missing {key}"
                            )
            tolerance = profile.get("numerical_budget")
            if isinstance(tolerance, dict):
                horizontal = _field(
                    tolerance,
                    "target_horizontal_metres",
                    "horizontal_metres",
                    "horizontal_tolerance_metres",
                )
                if (
                    not isinstance(horizontal, (int, float))
                    or isinstance(horizontal, bool)
                    or horizontal <= 0
                ):
                    result.errors.append(
                        f"{context}: numerical budget needs a positive horizontal metre tolerance"
                    )

    duplicate_ids = sorted(
        {value for value in profile_ids if profile_ids.count(value) > 1}
    )
    if duplicate_ids:
        result.errors.append(
            "registry: duplicate profile ids: " + ", ".join(duplicate_ids)
        )
    result.notes.append(f"profiles checked: {profile_count}")
    return result
