#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate the hash-bound Phase-0 candidate manifest used by CMake verification."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
import sys

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from tools.native.source_inventory import (  # noqa: E402
    MANIFEST_IDENTITIES,
    PHASE0_KEYS,
    CUGEO_GEOMETRY_CUDA_SDK_EXCLUDED,
    CUGEO_GEOMETRY_CUDF_PATCH_DIRECTORY,
    inventory,
    inventory_digest,
    patch_record,
    evidence_outputs,
    sha256,
    source_manifest,
    source_origin,
    validate_patch_records,
    velox_provenance,
)


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def parse_patch(value: str) -> tuple[str, Path]:
    identifier, separator, path = value.partition("=")
    if not separator or not identifier or not path:
        raise argparse.ArgumentTypeError("patch must be ID=PATH")
    return identifier, Path(path).resolve()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--closure-root", type=Path, required=True)
    parser.add_argument("--cudf-source", type=Path, required=True)
    parser.add_argument("--cudf-origin", type=Path, required=True)
    parser.add_argument("--rmm-origin", type=Path, required=True)
    parser.add_argument("--cccl-origin", type=Path, required=True)
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--spatial-root", type=Path, required=True)
    parser.add_argument("--candidate-library", type=Path, required=True)
    parser.add_argument("--rmm-library", type=Path, required=True)
    parser.add_argument("--cmake-cache", type=Path, required=True)
    parser.add_argument("--cccl-dir", type=Path, required=True)
    parser.add_argument("--cuda-compiler", type=Path, required=True)
    parser.add_argument("--cxx-compiler", type=Path, required=True)
    parser.add_argument("--cuda-version", required=True)
    parser.add_argument("--origin-records", type=Path,
                        help="original snapshots receipt for materialized cuDF/RMM/CCCL origins")
    parser.add_argument("--cudf-base-inventory", type=Path,
                        help="original cuDF base inventory for replaying the selected Velox series")
    parser.add_argument("--velox-manifest", type=Path,
                        help="ordered Velox manifest.json authority; requires --cudf-identity")
    parser.add_argument("--cudf-identity", type=Path,
                        help="prepared cuDF identity checked by the Velox authority")
    parser.add_argument(
        "--patch",
        action="append",
        type=parse_patch,
        default=[],
        help="ID=PATH of a patch file the patch set lists as ID, in application order",
    )
    parser.add_argument(
        "--patch-dir",
        type=Path,
        default=CUGEO_GEOMETRY_CUDF_PATCH_DIRECTORY,
        help="the patch set the --patch files belong to (default: this checkout's)",
    )
    args = parser.parse_args()
    try:
        if args.velox_manifest is not None or args.cudf_identity is not None:
            if args.velox_manifest is None or args.cudf_identity is None or args.patch:
                parser.error("--velox-manifest and --cudf-identity are required together, without --patch")
            patch_records = velox_provenance(args.velox_manifest, args.cudf_identity)
        else:
            patch_records = [
                patch_record(identifier, index, path, args.patch_dir)
                for index, (identifier, path) in enumerate(args.patch, 1)
            ]
            validate_patch_records(patch_records, "--patch")
        origin_inputs = []
        cudf_origin = source_origin(args.cudf_origin, "cudf", args.origin_records,
                                    args.cudf_base_inventory,
                                    patch_records if type(patch_records) is dict else None,
                                    protected_inputs=origin_inputs)
        if type(patch_records) is dict and cudf_origin["commit"] != patch_records["base"]["commit"]:
            parser.error("cuDF origin commit differs from Velox base commit")
        if args.origin_records is not None and args.cudf_origin.resolve() != args.cudf_source.resolve():
            parser.error("cuDF snapshot origin must name the candidate source")
        rmm_origin = source_origin(args.rmm_origin, "rmm", args.origin_records, protected_inputs=origin_inputs)
        cccl_origin = source_origin(args.cccl_origin, "cccl", args.origin_records, protected_inputs=origin_inputs)
        protected = [args.cudf_source, args.cudf_origin, args.rmm_origin, args.cccl_origin,
                     args.candidate_root, args.runtime_root, args.spatial_root, *origin_inputs,
                     *(Path(origin["path"]) for origin in (cudf_origin, rmm_origin, cccl_origin))]
        protected.extend(path.resolve().parent for path in (
            args.cmake_cache, args.candidate_library, args.rmm_library, args.cuda_compiler,
            args.cxx_compiler, args.origin_records, args.cudf_base_inventory,
            args.velox_manifest, args.cudf_identity, *(path for _, path in args.patch))
            if path is not None)
        if type(patch_records) is list:
            protected.append(args.patch_dir)
        evidence, outputs = evidence_outputs(args.closure_root, (
            "cudf-candidate-source-manifest.json", "runtime-lock.json",
            "runtime-installation.json", "phase0-candidate-manifest.json"), protected)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.error(str(error))

    evidence.mkdir(parents=True, exist_ok=True)
    cudf_source = args.cudf_source.resolve()
    candidate_root = args.candidate_root.resolve()
    runtime_root = args.runtime_root.resolve()
    spatial_root = args.spatial_root.resolve()
    candidate_library = args.candidate_library.resolve()
    rmm_library = args.rmm_library.resolve()
    cmake_cache = args.cmake_cache.resolve()
    cccl_dir = args.cccl_dir.resolve()
    cuda_compiler = args.cuda_compiler.resolve()
    cxx_compiler = args.cxx_compiler.resolve()

    source_manifest_document = source_manifest(
        cudf_source,
        origin=cudf_origin,
        patches=patch_records,
    )
    source_manifest_path = outputs["cudf-candidate-source-manifest.json"]
    write_json(source_manifest_path, source_manifest_document)

    candidate_files = inventory(candidate_root)
    runtime_files = inventory(runtime_root)
    spatial_files = inventory(spatial_root, CUGEO_GEOMETRY_CUDA_SDK_EXCLUDED)
    runtime_lock = {
        "schema": MANIFEST_IDENTITIES["runtime-lock"],
        "kind": "spatial-cudf-runtime-lock",
        "cuda": {"version": args.cuda_version, "root": str(runtime_root)},
        "rmm": rmm_origin,
        "cccl": cccl_origin,
        "selected_artifacts": {
            "rmm": {"path": str(rmm_library), "sha256": sha256(rmm_library)},
            "cuda_compiler": {"path": str(cuda_compiler), "sha256": sha256(cuda_compiler)},
            "cxx_compiler": {"path": str(cxx_compiler), "sha256": sha256(cxx_compiler)},
        },
    }
    runtime_lock_path = outputs["runtime-lock.json"]
    write_json(runtime_lock_path, runtime_lock)

    runtime_installation = {
        "schema": MANIFEST_IDENTITIES["runtime-installation"],
        "kind": "spatial-cudf-runtime-installation",
        "root": str(runtime_root),
        "file_count": len(runtime_files),
        "inventory_sha256": inventory_digest(runtime_files),
    }
    runtime_installation_path = outputs["runtime-installation.json"]
    write_json(runtime_installation_path, runtime_installation)

    source_manifest_sha = sha256(source_manifest_path)
    candidate_library_sha = sha256(candidate_library)
    manifest = {
        "schema": MANIFEST_IDENTITIES["phase0"],
        "kind": "spatial-cudf-phase0-candidate-manifest",
        "phase0_status": "complete",
        "candidate": {
            "library_sha256": candidate_library_sha,
            "source_manifest_sha256": source_manifest_sha,
        },
        "sources_and_patches": {
            "candidate": {"path": str(source_manifest_path), "sha256": source_manifest_sha},
            "applied_patches": patch_records,
        },
        "build_and_install": {
            "candidate_library": {
                "path": str(candidate_library),
                "sha256": candidate_library_sha,
            },
            "candidate_install": {"root": str(candidate_root), "files": candidate_files},
            "cmake_cache": {"path": str(cmake_cache), "sha256": sha256(cmake_cache)},
        },
        "dependencies": {
            "runtime_and_transitive": {
                "installed_prefix": {"root": str(runtime_root), "files": runtime_files},
                "lock": {"path": str(runtime_lock_path), "sha256": sha256(runtime_lock_path)},
                "installation": {
                    "path": str(runtime_installation_path),
                    "sha256": sha256(runtime_installation_path),
                },
            }
        },
        "cugeo_geometry_cuda_sdk": {"root": str(spatial_root), "files": spatial_files},
        "toolchain": {
            "cmake_cache_values": {
                "CCCL_DIR": str(cccl_dir),
                "CMAKE_CUDA_COMPILER": str(cuda_compiler),
                "CMAKE_CXX_COMPILER": str(cxx_compiler),
            },
            "selected_artifacts": {
                "rmm": {"path": str(rmm_library), "sha256": sha256(rmm_library)},
                "cuda_compiler": {"path": str(cuda_compiler), "sha256": sha256(cuda_compiler)},
                "cxx_compiler": {"path": str(cxx_compiler), "sha256": sha256(cxx_compiler)},
            }
        },
        "inventory": {
            "candidate_file_count": len(candidate_files),
            "candidate_sha256": inventory_digest(candidate_files),
            "runtime_file_count": len(runtime_files),
            "runtime_sha256": inventory_digest(runtime_files),
            "cugeo_geometry_cuda_file_count": len(spatial_files),
            "cugeo_geometry_cuda_sha256": inventory_digest(spatial_files),
        },
    }
    if set(manifest) != PHASE0_KEYS:
        raise ValueError("Phase-0 fields differ from canonical schema definition")
    manifest_path = outputs["phase0-candidate-manifest.json"]
    write_json(manifest_path, manifest)
    print(manifest_path)


if __name__ == "__main__":
    main()
