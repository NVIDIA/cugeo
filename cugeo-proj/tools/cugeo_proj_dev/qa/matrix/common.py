# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared vocabulary of the QA matrix stages: registry views, check results and JSON references.

Repository references resolve under the cugeo-proj root and never outside it.
"""

from __future__ import annotations

import json
import pathlib
import re
from dataclasses import dataclass, field
from typing import Any, Iterable


PROJECTION_FAMILIES = frozenset(
    {
        "aea",
        "aeqd",
        "cea",
        "eck4",
        "eck6",
        "eqc",
        "eqearth",
        "geos",
        "gnom",
        "krovak",
        "laea",
        "lcc",
        "merc",
        "moll",
        "natearth",
        "omerc",
        "ortho",
        "robin",
        "sinu",
        "stere",
        "sterea",
        "tmerc",
        "webmerc",
        "wintri",
    }
)
STAGES = (
    "inventory",
    "contracts",
    "implementation",
    "qualification",
)
PROFILE_STATES = frozenset(
    {"planned", "implemented", "qualified", "repair-required", "unsupported"}
)
GPU_BACKENDS = frozenset({"cuda-c"})
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


@dataclass
class CheckResult:
    stage: str
    errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.errors


def _load_json(path: pathlib.Path, errors: list[str], label: str) -> Any | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        errors.append(f"{label}: missing file {path}")
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        errors.append(f"{label}: cannot read JSON {path}: {exc}")
    return None


def _nonempty(value: Any) -> bool:
    return value is not None and value != "" and value != [] and value != {}


def _profiles(operation: dict[str, Any]) -> list[dict[str, Any]]:
    profiles = operation.get("profiles")
    if isinstance(profiles, list):
        return [item for item in profiles if isinstance(item, dict)]
    # Schema v1 represented WGS84/UTM as one operation.  Retaining this view
    # gives an actionable schema diagnostic rather than a Python exception.
    return [operation]


def _directions(profile: dict[str, Any]) -> set[str]:
    value = profile.get("directions")
    if not isinstance(value, list):
        return set()
    return {item for item in value if isinstance(item, str)}


def _implementations(profile: dict[str, Any]) -> list[dict[str, Any]]:
    value = profile.get("implementations", [])
    return (
        [item for item in value if isinstance(item, dict)]
        if isinstance(value, list)
        else []
    )


def _coordinate_profiles(
    registry: dict[str, Any],
) -> Iterable[tuple[str, dict[str, Any]]]:
    operations = registry.get("coordinate_operations", [])
    if not isinstance(operations, list):
        return
    for operation in operations:
        if not isinstance(operation, dict):
            continue
        family = str(operation.get("family", "<missing>"))
        for profile in _profiles(operation):
            yield family, profile


def _coordinate_implementation(profile: dict[str, Any]) -> dict[str, Any] | None:
    implementation = profile.get("implementation")
    return implementation if isinstance(implementation, dict) else None


def _field(container: dict[str, Any], *names: str) -> Any:
    for name in names:
        if name in container:
            return container[name]
    return None


def _has_field(container: dict[str, Any], *names: str) -> bool:
    return any(name in container for name in names)


def _repo_path(
    root: pathlib.Path, reference: str, context: str, errors: list[str]
) -> tuple[pathlib.Path, str | None] | None:
    file_part, marker, fragment = reference.partition("#")
    if not file_part:
        errors.append(f"{context}: empty file in reference {reference!r}")
        return None
    candidate = (root / file_part).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError:
        errors.append(f"{context}: reference escapes repository: {reference!r}")
        return None
    if not candidate.is_file():
        errors.append(f"{context}: referenced file does not exist: {file_part}")
        return None
    return candidate, fragment if marker else None


def _find_id_records(value: Any, wanted: str) -> list[dict[str, Any]]:
    if isinstance(value, dict):
        matches = [value] if value.get("id") == wanted else []
        for child in value.values():
            matches.extend(_find_id_records(child, wanted))
        return matches
    if isinstance(value, list):
        return [match for child in value for match in _find_id_records(child, wanted)]
    return []


def _validate_json_reference(
    root: pathlib.Path, reference: Any, context: str, errors: list[str]
) -> Any | None:
    if not isinstance(reference, str) or not reference:
        errors.append(
            f"{context}: reference must be a non-empty repository-relative string"
        )
        return None
    resolved = _repo_path(root, reference, context, errors)
    if resolved is None:
        return None
    path, fragment = resolved
    data = _load_json(path, errors, context)
    if data is None or not fragment:
        return data
    matches = _find_id_records(data, fragment)
    if len(matches) != 1:
        errors.append(
            f"{context}: fragment {fragment!r} must select exactly one id in "
            f"{path.relative_to(root)}; found {len(matches)}"
        )
        return None
    return matches[0]


def _profile_context(family: str, profile: dict[str, Any], index: int) -> str:
    profile_id = profile.get("id", profile.get("profile", f"index {index}"))
    return f"family {family!r} profile {profile_id!r}"
