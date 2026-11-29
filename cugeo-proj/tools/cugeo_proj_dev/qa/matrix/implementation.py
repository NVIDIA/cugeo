# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The implementation stage of the QA matrix.

The stage checks each implementation record and the source digests of the
compiled-artifact manifests it names against the current tree.
"""

from __future__ import annotations

import hashlib
import pathlib
import re
from typing import Any

from .common import (
    CheckResult,
    GPU_BACKENDS,
    SHA256_PATTERN,
    _coordinate_implementation,
    _coordinate_profiles,
    _directions,
    _field,
    _implementations,
    _nonempty,
    _profile_context,
    _profiles,
    _repo_path,
    _validate_json_reference,
)


def _check_repository_digest(
    root: pathlib.Path,
    relative: Any,
    expected: Any,
    label: str,
    errors: list[str],
) -> None:
    if not isinstance(relative, str) or not relative:
        errors.append(f"{label}: missing repository path")
        return
    if not isinstance(expected, str) or not SHA256_PATTERN.fullmatch(expected):
        errors.append(f"{label}: invalid SHA-256 digest")
        return
    resolved = _repo_path(root, relative, label, errors)
    if resolved is None:
        return
    path, _ = resolved
    try:
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
    except (OSError, IsADirectoryError) as exc:
        errors.append(f"{label}: cannot read {path}: {exc}")
        return
    if actual != expected:
        errors.append(
            f"{label}: SHA-256 mismatch for {relative}: expected {expected}, found {actual}"
        )


def _manifest_reference(implementation: dict[str, Any]) -> Any:
    return _field(implementation, "artifact_manifest", "manifest")


def _check_manifest_file_digests(
    root: pathlib.Path,
    manifest: dict[str, Any],
    context: str,
    errors: list[str],
) -> None:
    """Bind every file-bearing manifest entry to the repository artifact."""
    entries: list[tuple[str, Any]] = []
    source = manifest.get("source")
    if isinstance(source, dict):
        entries.append(("source", source))
    sources = manifest.get("sources")
    if isinstance(sources, list):
        entries.extend(
            (f"sources[{index}]", entry) for index, entry in enumerate(sources)
        )
    ptx = manifest.get("ptx")
    if isinstance(ptx, dict):
        entries.append(("ptx", ptx))
    for label, entry in entries:
        if not isinstance(entry, dict):
            errors.append(f"{context}: manifest {label} must be an object")
            continue
        _check_repository_digest(
            root,
            entry.get("path"),
            entry.get("sha256"),
            f"{context} manifest {label}",
            errors,
        )
    if "header" in manifest or "header_sha256" in manifest:
        _check_repository_digest(
            root,
            manifest.get("header"),
            manifest.get("header_sha256"),
            f"{context} manifest header",
            errors,
        )

    # A manifest must bind direct repository-local CUDA header dependencies,
    # not merely the primary .cu file. Otherwise a helper can change the
    # compiled artifact without invalidating the manifest digest.
    declared_paths = {
        entry.get("path")
        for _, entry in entries
        if isinstance(entry, dict) and isinstance(entry.get("path"), str)
    }
    if isinstance(manifest.get("header"), str):
        declared_paths.add(manifest["header"])
    for _, entry in entries:
        source_path = entry.get("path") if isinstance(entry, dict) else None
        if not isinstance(source_path, str) or not source_path.endswith(".cu"):
            continue
        absolute_source = root / source_path
        if not absolute_source.is_file():
            continue
        for include in re.findall(
            r'^\s*#\s*include\s+"([^"]+)"',
            absolute_source.read_text(encoding="utf-8"),
            flags=re.MULTILINE,
        ):
            candidate = (absolute_source.parent / include).resolve()
            try:
                relative = candidate.relative_to(root.resolve()).as_posix()
            except ValueError:
                continue
            if candidate.is_file() and relative not in declared_paths:
                errors.append(
                    f"{context}: manifest omits direct CUDA include {relative!r} from {source_path!r}"
                )


def check_implementation(registry: Any, root: pathlib.Path) -> CheckResult:
    result = CheckResult("implementation")
    if not isinstance(registry, dict) or not isinstance(
        registry.get("operations"), list
    ):
        result.errors.append(
            "registry: cannot check implementations without an operations list"
        )
        return result
    implemented = 0
    for operation in registry["operations"]:
        if not isinstance(operation, dict):
            continue
        family = str(operation.get("family", "<missing>"))
        for index, profile in enumerate(_profiles(operation)):
            context = _profile_context(family, profile, index)
            status = profile.get("status")
            implementations = _implementations(profile)
            if status in {"planned", "repair-required"}:
                result.errors.append(
                    f"{context}: {status} profile has not reached implementation"
                )
                continue
            if status == "unsupported":
                if implementations:
                    result.errors.append(
                        f"{context}: unsupported profile cannot advertise implementations"
                    )
                if profile.get("scope") != "unsupported":
                    result.errors.append(
                        f"{context}: unsupported profile must use unsupported scope"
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
                continue
            if status in {"implemented", "qualified"} and not implementations:
                result.errors.append(
                    f"{context}: {status} profile has no implementation"
                )
            ids: list[str] = []
            complete_cuda = 0
            for impl_index, implementation in enumerate(implementations):
                impl_id = implementation.get("id")
                impl_context = f"{context} implementation {impl_id or impl_index!r}"
                if not isinstance(impl_id, str) or not impl_id:
                    result.errors.append(f"{impl_context}: missing id")
                    continue
                ids.append(impl_id)
                backend = implementation.get("backend")
                if not isinstance(backend, str) or not backend:
                    result.errors.append(f"{impl_context}: missing backend")
                state = implementation.get("status")
                qualified_flag = implementation.get("qualified")
                if state == "unsupported" or qualified_flag not in (None, True, False):
                    result.errors.append(
                        f"{impl_context}: invalid implementation support/qualification state"
                    )
                impl_directions = _directions(implementation)
                if not impl_directions:
                    result.errors.append(
                        f"{impl_context}: missing implementation directions"
                    )
                if not _nonempty(implementation.get("setup_predicate")):
                    result.errors.append(f"{impl_context}: missing setup predicate")
                if (
                    backend == "cuda-c"
                    and impl_directions == {"forward", "inverse"}
                    and state not in {"planned", "rejected", "unsupported"}
                ):
                    complete_cuda += 1
                # Host implementations have no GPU artifact. Native GPU
                # implementations must resolve their compiled artifact manifest.
                if backend not in GPU_BACKENDS:
                    continue
                manifest_ref = _manifest_reference(implementation)
                manifest = _validate_json_reference(
                    root, manifest_ref, f"{impl_context} artifact", result.errors
                )
                if (
                    isinstance(manifest, dict)
                    and manifest.get("artifact_id") != impl_id
                ):
                    result.errors.append(
                        f"{impl_context}: manifest artifact_id {manifest.get('artifact_id')!r} does not match"
                    )
                if isinstance(manifest, dict):
                    _check_manifest_file_digests(
                        root, manifest, impl_context, result.errors
                    )
                implemented += 1
            duplicates = sorted({value for value in ids if ids.count(value) > 1})
            if duplicates:
                result.errors.append(
                    f"{context}: duplicate implementation ids: {', '.join(duplicates)}"
                )
            if status in {"implemented", "qualified"} and complete_cuda == 0:
                result.errors.append(
                    f"{context}: no complete CUDA C implementation covers forward and inverse"
                )
    for family, profile in _coordinate_profiles(registry):
        profile_id = str(profile.get("id", "<missing>"))
        context = f"coordinate {family} profile {profile_id!r}"
        status = profile.get("status")
        implementation = _coordinate_implementation(profile)
        if status != "qualified":
            continue
        if implementation is None:
            result.errors.append(f"{context}: {status} profile has no implementation")
            continue
        impl_id = implementation.get("id")
        impl_context = f"{context} implementation {impl_id!r}"
        if not isinstance(impl_id, str) or not impl_id:
            result.errors.append(f"{impl_context}: missing id")
            continue
        if implementation.get("backend") != "cuda-c":
            result.errors.append(f"{impl_context}: expected cuda-c backend")
        expected_state = (
            "qualified" if status == "qualified" else "implemented-unqualified"
        )
        if implementation.get("status") != expected_state:
            result.errors.append(
                f"{impl_context}: implementation status does not match profile"
            )
        manifest_ref = _manifest_reference(implementation)
        manifest = _validate_json_reference(
            root, manifest_ref, f"{impl_context} artifact", result.errors
        )
        if isinstance(manifest, dict) and manifest.get("artifact_id") != impl_id:
            result.errors.append(
                f"{impl_context}: manifest artifact_id {manifest.get('artifact_id')!r} does not match"
            )
        if isinstance(manifest, dict):
            _check_manifest_file_digests(root, manifest, impl_context, result.errors)
        for field in (
            "qualification_lanes",
            "qualification_records",
        ):
            value = implementation.get(field)
            if not isinstance(value, list) or any(
                not isinstance(item, str) or not item for item in value
            ):
                result.errors.append(f"{impl_context}: invalid {field}")
            elif status == "qualified" and not value:
                result.errors.append(
                    f"{impl_context}: qualified implementation has no {field}"
                )
        implemented += 1
    result.notes.append(f"implementation records checked: {implemented}")
    return result
