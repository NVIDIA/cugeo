#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rebind a retained native dependency closure for mutable development.

This does not reconstruct the retained candidate/runtime dependencies or change
their identity.  It verifies the retained source and installed file inventories,
requires the current source/Phase-0 schema identities, and produces a new
source manifest through the current inventory producer.  An explicitly selected isolated
cugeo-geometry-cuda SDK may replace only the cugeo-geometry-cuda root and inventory records.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from typing import Any

try:
    from .source_inventory import (
        PHASE0_KEYS,
        source_manifest,
        validate_manifest_schema,
        SOURCE_MANIFEST_KEYS,
        CUGEO_GEOMETRY_CUDA_SDK_EXCLUDED,
        CUGEO_GEOMETRY_CUDF_PATCH_DIRECTORY,
        inventory,
        inventory_digest,
        resolve_applied_patches,
        sha256,
        validate_candidate_source_manifest,
        validate_patch_provenance,
        VELOX_PATCH_MANIFEST,
        verify_runtime_origins,
        require_disjoint_output,
    )
except ImportError:
    from source_inventory import (  # type: ignore[no-redef]
        PHASE0_KEYS,
        source_manifest,
        validate_manifest_schema,
        SOURCE_MANIFEST_KEYS,
        CUGEO_GEOMETRY_CUDA_SDK_EXCLUDED,
        CUGEO_GEOMETRY_CUDF_PATCH_DIRECTORY,
        inventory,
        inventory_digest,
        resolve_applied_patches,
        sha256,
        validate_candidate_source_manifest,
        validate_patch_provenance,
        VELOX_PATCH_MANIFEST,
        verify_runtime_origins,
        require_disjoint_output,
    )


PHASE0_RECORD_KEYS = {
    "candidate": {"library_sha256", "source_manifest_sha256"},
    "sources_and_patches": {"candidate", "applied_patches"},
    "build_and_install": {"candidate_library", "candidate_install", "cmake_cache"},
    "dependencies": {"runtime_and_transitive"},
    "runtime_and_transitive": {"installed_prefix", "lock", "installation"},
    "toolchain": {"cmake_cache_values", "selected_artifacts"},
    "inventory": {
        "candidate_file_count",
        "candidate_sha256",
        "runtime_file_count",
        "runtime_sha256",
        "cugeo_geometry_cuda_file_count",
        "cugeo_geometry_cuda_sha256",
    },
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"JSON document has duplicate key: {key!r}")
        result[key] = value
    return result


def _load_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_bytes(), object_pairs_hook=_unique_object)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"{label} is unreadable") from error
    _require(type(value) is dict, f"{label} is not an object")
    return value


def _canonical_absolute_path(value: object, label: str) -> Path:
    _require(type(value) is str and bool(value), f"{label} path is invalid")
    _require(
        Path(value).is_absolute()
        and value == os.path.normpath(value)
        and "\\" not in value
        and not any(character in value for character in ("\0", "\r", "\n", "=")),
        f"{label} path is not canonical",
    )
    return Path(value)


def _record(document: dict[str, Any], *keys: str) -> dict[str, Any]:
    value: Any = document
    for key in keys:
        _require(
            type(value) is dict and key in value, f"missing record: {'.'.join(keys)}"
        )
        value = value[key]
    _require(type(value) is dict, f"record is not an object: {'.'.join(keys)}")
    return value


def _value(document: dict[str, Any], *keys: str) -> Any:
    value: Any = document
    for key in keys:
        _require(
            type(value) is dict and key in value, f"missing value: {'.'.join(keys)}"
        )
        value = value[key]
    return value


def _verify_file(path_value: object, digest_value: object, label: str) -> Path:
    path = _canonical_absolute_path(path_value, label)
    _require(path.is_file(), f"{label} is missing or is not a file: {path}")
    _require(str(path.resolve()) == str(path), f"{label} path is not canonical")
    _require(type(digest_value) is str, f"{label} digest is invalid")
    actual = sha256(path)
    _require(
        actual == digest_value,
        f"{label} digest differs: expected {digest_value}, got {actual}",
    )
    return path


def _validate_installed_inventory(
    record: dict[str, Any],
    expected_count: object,
    expected_digest: object,
    label: str,
    excluded: tuple[str, ...] = (),
) -> tuple[Path, dict[str, str]]:
    _require(set(record) == {"root", "files"}, f"{label} record fields differ")
    root_value = record["root"]
    declared_files = record["files"]
    root = _canonical_absolute_path(root_value, f"{label} root")
    _require(str(root.resolve()) == root_value, f"{label} root is not canonical")
    _require(type(declared_files) is dict, f"{label} files is not an object")
    actual_files = inventory(root, excluded)
    _require(
        actual_files == declared_files, f"{label} files differ from retained artifacts"
    )
    _require(
        type(expected_count) is int and expected_count == len(actual_files),
        f"{label} file count differs",
    )
    actual_digest = inventory_digest(actual_files)
    _require(
        type(expected_digest) is str and expected_digest == actual_digest,
        f"{label} inventory digest differs",
    )
    return root, actual_files


def _require_inventory_member(
    path: Path,
    root: Path,
    files: dict[str, str],
    expected_digest: object,
    label: str,
) -> None:
    try:
        relative = path.relative_to(root).as_posix()
        path.resolve(strict=True).relative_to(root)
    except (OSError, RuntimeError, ValueError) as error:
        raise ValueError(f"{label} is outside its installed root: {path}") from error
    _require(relative in files, f"{label} is absent from its installed inventory")
    _require(
        files[relative] == expected_digest,
        f"{label} digest differs from its installed inventory",
    )


def _validate_phase0(
    document: dict[str, Any], patch_directory: Path, velox_manifest: Path,
) -> dict[str, Any]:
    validate_manifest_schema(document, "phase0")
    _require(
        set(document) == PHASE0_KEYS,
        "retained Phase-0 manifest top-level fields differ",
    )
    _require(
        document.get("kind") == "spatial-cudf-phase0-candidate-manifest",
        "retained Phase-0 manifest kind differs",
    )
    _require(
        document.get("phase0_status") == "complete",
        "retained Phase-0 manifest is incomplete",
    )
    for record_name in (
        "candidate",
        "sources_and_patches",
        "build_and_install",
        "dependencies",
        "toolchain",
        "inventory",
    ):
        _require(
            set(_record(document, record_name)) == PHASE0_RECORD_KEYS[record_name],
            f"retained Phase-0 {record_name} fields differ",
        )

    source_record = _record(document, "sources_and_patches", "candidate")
    _require(
        set(source_record) == {"path", "sha256"},
        "candidate source record fields differ",
    )
    source_path = _verify_file(
        source_record["path"], source_record["sha256"], "candidate source manifest"
    )
    _require(
        _value(document, "candidate", "source_manifest_sha256")
        == source_record["sha256"],
        "candidate source manifest digests disagree",
    )

    source_document = _load_json(source_path, "candidate source manifest")
    origin_inputs: list[Path] = []
    validate_candidate_source_manifest(source_document, velox_manifest, protected_inputs=origin_inputs)
    source_patches = validate_patch_provenance(
        source_document.get("patches"), "candidate source patches", velox_manifest
    )
    phase0_patches = validate_patch_provenance(
        _value(document, "sources_and_patches", "applied_patches"),
        "Phase-0 applied patches", velox_manifest,
    )
    _require(
        source_patches == phase0_patches,
        "candidate source and Phase-0 patch records differ",
    )
    if type(source_patches) is dict:
        patch_files = [velox_manifest.resolve(),
                       Path(source_patches["prepared_identity"]["path"]),
                       *(velox_manifest.resolve().parent / entry["name"]
                         for entry in source_patches["patches"])]
    else:
        patch_files = resolve_applied_patches(
            source_patches, patch_directory, "candidate source patches")

    candidate_library = _record(document, "build_and_install", "candidate_library")
    _require(
        set(candidate_library) == {"path", "sha256"},
        "candidate library record fields differ",
    )
    candidate_library_path = _verify_file(
        candidate_library["path"], candidate_library["sha256"], "candidate library"
    )
    _require(
        _value(document, "candidate", "library_sha256") == candidate_library["sha256"],
        "candidate library digests disagree",
    )
    cmake_cache = _record(document, "build_and_install", "cmake_cache")
    _require(set(cmake_cache) == {"path", "sha256"}, "CMake cache record fields differ")
    cmake_cache_path = _verify_file(
        cmake_cache["path"], cmake_cache["sha256"], "candidate CMake cache"
    )

    runtime = _record(document, "dependencies", "runtime_and_transitive")
    _require(
        set(runtime) == PHASE0_RECORD_KEYS["runtime_and_transitive"],
        "retained Phase-0 runtime_and_transitive fields differ",
    )
    runtime_record_paths: list[Path] = []
    for key, label in (
        ("lock", "runtime lock"),
        ("installation", "runtime installation"),
    ):
        item = _record(runtime, key)
        _require(set(item) == {"path", "sha256"}, f"{label} record fields differ")
        runtime_record_paths.append(_verify_file(item["path"], item["sha256"], label))

    selected = _record(document, "toolchain", "selected_artifacts")
    origin_inputs.extend(verify_runtime_origins(runtime_record_paths[0]))
    _require(
        set(selected) == {"rmm", "cuda_compiler", "cxx_compiler"},
        "selected artifact fields differ",
    )
    selected_paths: dict[str, Path] = {}
    for key in ("rmm", "cuda_compiler", "cxx_compiler"):
        item = _record(selected, key)
        _require(
            set(item) == {"path", "sha256"}, f"selected {key} record fields differ"
        )
        selected_paths[key] = _verify_file(
            item["path"], item["sha256"], f"selected {key}"
        )

    summary = _record(document, "inventory")
    candidate_root, candidate_files = _validate_installed_inventory(
        _record(document, "build_and_install", "candidate_install"),
        summary.get("candidate_file_count"),
        summary.get("candidate_sha256"),
        "candidate install",
    )
    runtime_root, runtime_files = _validate_installed_inventory(
        _record(runtime, "installed_prefix"),
        summary.get("runtime_file_count"),
        summary.get("runtime_sha256"),
        "runtime install",
    )
    spatial_root, _ = _validate_installed_inventory(
        _record(document, "cugeo_geometry_cuda_sdk"),
        summary.get("cugeo_geometry_cuda_file_count"),
        summary.get("cugeo_geometry_cuda_sha256"),
        "cugeo-geometry-cuda install",
        CUGEO_GEOMETRY_CUDA_SDK_EXCLUDED,
    )
    _require_inventory_member(
        candidate_library_path,
        candidate_root,
        candidate_files,
        candidate_library["sha256"],
        "candidate library",
    )
    for key in ("rmm", "cuda_compiler"):
        _require_inventory_member(
            selected_paths[key],
            runtime_root,
            runtime_files,
            selected[key]["sha256"],
            f"selected {key}",
        )

    current_source = source_manifest(
        Path(source_document["source_root"]),
        origin=source_document["origin"], patches=source_patches,
    )
    _require(current_source == source_document, "current source capture differs from retained inventory")
    protected_directories = {
        retained_parent
        for retained_parent in (
            source_path.parent,
            cmake_cache_path.parent,
            *(path.parent for path in runtime_record_paths),
            *(path.parent for path in patch_files),
        )
    }
    protected_directories.update({candidate_root, runtime_root, spatial_root})
    protected_directories.update(path.resolve() if path.is_dir() else path.resolve().parent
                                 for path in origin_inputs)
    protected_directories.add(Path(current_source["source_root"]))
    return {
        "source_path": source_path,
        "source_document": current_source,
        "protected_directories": protected_directories,
    }


def _write_json(path: Path, value: object) -> None:
    with path.open("x") as stream:
        stream.write(json.dumps(value, indent=2, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _replacement_cugeo_geometry_cuda(root: Path) -> tuple[Path, dict[str, str]]:
    try:
        canonical_root = root.resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise ValueError("replacement cugeo-geometry-cuda root is unreadable") from error
    _require(
        canonical_root.is_dir(), "replacement cugeo-geometry-cuda root is not a directory"
    )
    files = inventory(canonical_root, CUGEO_GEOMETRY_CUDA_SDK_EXCLUDED)
    required = {
        "include/cugeo/geometry/cuda/api.h",
        "lib/libcugeo_geometry_cuda.so",
        "lib/cmake/cugeo_geometry_cuda/cugeo_geometry_cudaConfig.cmake",
        "share/cugeo-geometry-cuda/build-manifest.json",
    }
    _require(
        required <= set(files),
        "replacement cugeo-geometry-cuda root is not a complete installed SDK",
    )
    build_manifest = _load_json(
        canonical_root / "share/cugeo-geometry-cuda/build-manifest.json",
        "replacement cugeo-geometry-cuda build manifest",
    )
    _require(
        type(build_manifest.get("contract_digest")) is str
        and re.fullmatch(r"[0-9a-f]{64}", build_manifest["contract_digest"]) is not None,
        "replacement cugeo-geometry-cuda build manifest contract digest is invalid",
    )
    return canonical_root, files


def _publish_output_directory(
    output_dir: Path, source_document: dict[str, Any], phase0_document: dict[str, Any]
) -> None:
    _require(
        not output_dir.exists() and not output_dir.is_symlink(),
        "output directory already exists; choose a fresh mutable output directory",
    )
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.tmp-", dir=output_dir.parent)
    )
    try:
        _write_json(staging / "cudf-candidate-source-manifest.json", source_document)
        source_sha = sha256(staging / "cudf-candidate-source-manifest.json")
        phase0_document["candidate"]["source_manifest_sha256"] = source_sha
        phase0_document["sources_and_patches"]["candidate"] = {
            "path": str(output_dir / "cudf-candidate-source-manifest.json"),
            "sha256": source_sha,
        }
        _write_json(staging / "phase0-candidate-manifest.json", phase0_document)
        directory_fd = os.open(staging, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        _require(
            not output_dir.exists() and not output_dir.is_symlink(),
            "output directory appeared while preparing manifests",
        )
        staging.rename(output_dir)
        parent_fd = os.open(output_dir.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(parent_fd)
        finally:
            os.close(parent_fd)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise


def prepare(
    retained_manifest: Path,
    output_dir: Path,
    cugeo_geometry_cuda_sdk_root: Path | None = None,
    patch_directory: Path = CUGEO_GEOMETRY_CUDF_PATCH_DIRECTORY,
    velox_manifest: Path = VELOX_PATCH_MANIFEST,
) -> dict[str, str]:
    retained_manifest = retained_manifest.resolve()
    output_dir = _canonical_absolute_path(str(output_dir), "output directory")
    _require(
        str(output_dir.resolve()) == str(output_dir),
        "output directory path is not canonical",
    )
    phase0_document = _load_json(retained_manifest, "retained Phase-0 manifest")
    validated = _validate_phase0(phase0_document, patch_directory, velox_manifest)

    source_output = output_dir / "cudf-candidate-source-manifest.json"
    phase0_output = output_dir / "phase0-candidate-manifest.json"
    rebound = copy.deepcopy(phase0_document)
    protected_directories = set(validated["protected_directories"])
    protected_directories.add(retained_manifest.parent)
    replacement_root: Path | None = None
    if cugeo_geometry_cuda_sdk_root is not None:
        replacement_root, replacement_files = _replacement_cugeo_geometry_cuda(
            cugeo_geometry_cuda_sdk_root
        )
        for protected in protected_directories:
            _require(
                not _within(replacement_root, protected)
                and not _within(protected, replacement_root),
                "replacement cugeo-geometry-cuda root overlaps a retained input: "
                f"{protected}",
            )
        rebound["cugeo_geometry_cuda_sdk"] = {
            "root": str(replacement_root),
            "files": replacement_files,
        }
        rebound["inventory"]["cugeo_geometry_cuda_file_count"] = len(replacement_files)
        rebound["inventory"]["cugeo_geometry_cuda_sha256"] = inventory_digest(
            replacement_files
        )
        protected_directories.add(replacement_root)
    require_disjoint_output(output_dir, protected_directories)
    _publish_output_directory(output_dir, validated["source_document"], rebound)
    source_sha = sha256(source_output)
    return {
        "retained_manifest": str(retained_manifest),
        "retained_manifest_sha256": sha256(retained_manifest),
        "candidate_source_manifest": str(source_output),
        "candidate_source_manifest_sha256": source_sha,
        "phase0_candidate_manifest": str(phase0_output),
        "phase0_candidate_manifest_sha256": sha256(phase0_output),
        "cugeo_geometry_cuda_sdk_root": str(
            replacement_root
            if replacement_root is not None
            else phase0_document["cugeo_geometry_cuda_sdk"]["root"]
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--retained-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cugeo-geometry-cuda-sdk-root", type=Path)
    parser.add_argument("--velox-manifest", type=Path, default=VELOX_PATCH_MANIFEST)
    args = parser.parse_args()
    try:
        result = prepare(
            args.retained_manifest, args.output_dir, args.cugeo_geometry_cuda_sdk_root,
            velox_manifest=args.velox_manifest,
        )
    except (OSError, ValueError) as error:
        print(f"native development manifest rejected: {error}", file=sys.stderr)
        raise SystemExit(1) from error
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
