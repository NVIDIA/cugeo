# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""File, source-bundle and library identities shared by the qualification tools.

Source paths are relative to the cugeo-proj root and use POSIX separators. A
source bundle hashes each member and an aggregate over the sorted members.
"""

from __future__ import annotations

import hashlib
import os
import pathlib
from typing import Any, Iterable

from ..paths import ROOT

NATIVE_PROFILES_GENERATOR = "tools/qualify_native_profiles.py"
HELMERT_GENERATOR = "tools/qualify_helmert.py"
GEOCENTRIC_GENERATOR = "tools/qualify_geocentric.py"

_COMMON_SOURCE_PATTERNS = (
    ("src", "*.rs"),
    ("kernels/cuda", "*.cu"),
    ("kernels/cuda", "*.cuh"),
    ("include", "*.h"),
)
_COMMON_SOURCE_FILES = (
    "Cargo.toml",
    "Cargo.lock",
    "build.rs",
    "registry/operations.json",
    "registry/cuda_argument_layouts.json",
)
_GENERATOR_SOURCES: dict[str, tuple[tuple[tuple[str, str], ...], tuple[str, ...]]] = {
    NATIVE_PROFILES_GENERATOR: (
        (
            ("tools/cugeo_proj_dev/oracle", "*.py"),
            ("tools/cugeo_proj_dev/qualification/native_profiles", "*.py"),
        ),
        (
            "config/cuda-build-contract.json",
            "schemas/qualification-record.schema.json",
            "tools/device_identity.py",
            NATIVE_PROFILES_GENERATOR,
            "tools/cugeo_proj_dev/paths.py",
            "tools/cugeo_proj_dev/percentile.py",
            "tools/cugeo_proj_dev/evidence/device_identity.py",
            "tools/cugeo_proj_dev/qualification/identity.py",
            "tools/cugeo_proj_dev/registry/operations.py",
        ),
    ),
    HELMERT_GENERATOR: (
        (("cugeo/proj", "*.py"),),
        (
            "schemas/helmert-qualification.schema.json",
            "tools/device_identity.py",
            HELMERT_GENERATOR,
            "tools/helmert_workloads.py",
            "artifacts/cuda/helmert_manifest.json",
            "artifacts/cuda/frame_manifest.json",
        ),
    ),
    GEOCENTRIC_GENERATOR: (
        (("cugeo/proj", "*.py"),),
        (
            "schemas/geocentric-qualification.schema.json",
            "tools/device_identity.py",
            GEOCENTRIC_GENERATOR,
            "tools/geocentric_workloads.py",
            "artifacts/cuda/geocentric_manifest.json",
        ),
    ),
}


class QualificationError(RuntimeError):
    """A qualification prerequisite, source identity or result violated its contract."""


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def release_source_paths(generator: str, root: pathlib.Path = ROOT) -> list[str]:
    """Return the sorted member paths of *generator*'s release source bundle.

    The members are every source and build input that can affect the native
    library, plus the generator's own inputs. Raise ``KeyError`` for a
    generator without a bundle. Members are not required to exist.
    """
    patterns, files = _GENERATOR_SOURCES[generator]
    paths = {
        path.relative_to(root).as_posix()
        for directory, pattern in (*_COMMON_SOURCE_PATTERNS, *patterns)
        for path in (root / directory).rglob(pattern)
    }
    paths.update(_COMMON_SOURCE_FILES)
    paths.update(files)
    return sorted(paths)


def source_bundle_identity(
    paths: Iterable[str], root: pathlib.Path = ROOT
) -> dict[str, Any]:
    """Hash the files at the root-relative *paths* in sorted order.

    Return ``{"sha256": aggregate, "members": [{"path", "sha256"}, ...]}``. The
    aggregate covers each member's path, a NUL byte, its bytes and a NUL byte.
    Raise ``QualificationError`` naming every member that is not a file.
    """
    members_paths = sorted(set(paths))
    missing = [path for path in members_paths if not (root / path).is_file()]
    if missing:
        raise QualificationError(
            f"release source bundle is missing: {', '.join(missing)}"
        )
    members = []
    aggregate = hashlib.sha256()
    for relative in members_paths:
        content = (root / relative).read_bytes()
        members.append(
            {"path": relative, "sha256": hashlib.sha256(content).hexdigest()}
        )
        aggregate.update(relative.encode("utf-8"))
        aggregate.update(b"\0")
        aggregate.update(content)
        aggregate.update(b"\0")
    return {"sha256": aggregate.hexdigest(), "members": members}


def loaded_library_identity(cugeo_proj: Any) -> dict[str, Any]:
    """Return the resolved path, SHA-256 and size of the library *cugeo_proj* loaded.

    Raise ``QualificationError`` when the loaded library cannot be resolved.
    """
    try:
        resolved = pathlib.Path(cugeo_proj._core._lib()._name).resolve(strict=True)
    except (AttributeError, OSError, TypeError) as error:
        raise QualificationError(
            f"the exact loaded cugeo-proj library cannot be identified: {error}"
        ) from error
    return {
        "path": str(resolved),
        "sha256": sha256_file(resolved),
        "size_bytes": resolved.stat().st_size,
    }


def built_library_identity() -> dict[str, Any]:
    """Return the path and SHA-256 of the first built library candidate.

    Candidates are ``CUGEO_PROJ_LIBRARY``, then the release and debug Cargo
    outputs. Both values are ``None`` when no candidate exists. The candidate is
    not necessarily the library a process loaded.
    """
    candidates = []
    if configured := os.environ.get("CUGEO_PROJ_LIBRARY"):
        candidates.append(pathlib.Path(configured))
    candidates.extend(
        [ROOT / "target/release/libcugeo_proj.so", ROOT / "target/debug/libcugeo_proj.so"]
    )
    for candidate in candidates:
        if candidate.exists():
            return {
                "path": str(candidate.resolve()),
                "sha256": sha256_file(candidate),
            }
    return {"path": None, "sha256": None}
