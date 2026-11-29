#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configure cugeo-geometry-cudf against changed copies of a prebuilt-package manifest.

Each case copies the build's Phase-0 manifest and its package record into
WORK_DIR, changes the record, rebinds the manifest to the changed record's
digest, and reruns the build's own configure (the cache values this script
reads from --cache: toolchain, dependency packages, source archives, link
libraries, architectures and options) with the copy. Configure must refuse
each with the named cause: the CUDA provenance not naming a file configure
resolved (nvcc, the CUDA runtime library, cuda_runtime.h), the CCCL provenance
not naming cccl-config.cmake (refused by the runtime origin proof, which
requires the record's CCCL files to be exactly the package's config markers
under the manifest's CCCL_DIR), a second record entry for an installed
package, and a stock record without a lock.
Exits 0 when every case is refused for its cause, 1 otherwise, and 77 after
printing SKIP when the manifest's candidate_origin is not prebuilt-package (a
manifest without one is a source build, as configure reads it) or when the
package record lists no conda packages, as a wheel-form record
(--python-environment) does and configure reads it. A record that lists
packages but lacks a provenance component fails.

    check_prebuilt_provenance_configure.py --cache <build>/CMakeCache.txt
        --source <backends/cudf> --work-dir <dir> --cmake <cmake>
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

REPLAYED = (
    "CMAKE_GENERATOR", "CMAKE_MAKE_PROGRAM", "CMAKE_BUILD_TYPE", "CMAKE_C_COMPILER",
    "CMAKE_CXX_COMPILER", "CMAKE_CUDA_COMPILER", "CMAKE_CUDA_HOST_COMPILER",
    "CMAKE_EXE_LINKER_FLAGS", "CMAKE_SHARED_LINKER_FLAGS", "CMAKE_MODULE_LINKER_FLAGS",
    "CMAKE_CXX_STANDARD_LIBRARIES", "CMAKE_CUDA_ARCHITECTURES", "CMAKE_PREFIX_PATH",
    "CUDAToolkit_ROOT", "CCCL_DIR", "kvikio_DIR", "CUGEO_GEOMETRY_CUDA_PREFIX", "CUGEO_GEOMETRY_CUDF_STOCK_CUDF",
    "CUGEO_GEOMETRY_CUDF_CUDA_ARCHITECTURES", "CUGEO_GEOMETRY_CUDF_SOURCE_ARCHIVE_DIR", "CUGEO_GEOMETRY_CUDF_BUILD_PROBES",
    "Python3_EXECUTABLE", "CUGEO_GEOMETRY_CUDF_VELOX_PATCH_MANIFEST",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cache_values(path: Path) -> dict[str, str]:
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(("#", "//")) or "=" not in line or ":" not in line.split("=", 1)[0]:
            continue
        key, value = line.split("=", 1)
        values[key.split(":", 1)[0]] = value
    return values


def replay_arguments(cache: dict[str, str]) -> list[str]:
    """The -D arguments that repeat the build's configure selections, without the generator."""
    return [f"-D{key}={cache[key]}" for key in REPLAYED if key in cache and key != "CMAKE_GENERATOR"]


def replay_environment(cache: dict[str, str]) -> dict[str, str]:
    environment = os.environ.copy()
    if "CMAKE_CUDA_HOST_COMPILER" in cache:
        environment.pop("CUDAHOSTCXX", None)
    return environment


def drop_provenance(component: str, name: str):
    def change(record: dict) -> None:
        if component not in record["provenance"]:
            raise SystemExit(f"the record lists packages but names no {component} provenance")
        files = record["provenance"][component]["files"]
        named = [path for path in files if Path(path).name.startswith(name)]
        if len(named) != 1:
            raise SystemExit(f"the {component} provenance names {len(named)} files {name}*")
        del files[named[0]]
    return change


def second_librmm(record: dict) -> None:
    original = next(package for package in record["packages"] if package["name"] == "librmm")
    spoof = copy.deepcopy(original)
    spoof["build"] = "different-package-same-name"
    spoof["sha256"] = "9" * 64
    spoof["files"]["lib/rapids/cmake/cccl/cccl-config.cmake"] = "8" * 64
    record["packages"].append(spoof)


def no_lock(record: dict) -> None:
    record["lock"] = None


CASES = (
    ("cccl config not named", drop_provenance("cccl", "cccl-config.cmake"),
     "runtime source origins rejected", "runtime CCCL package provenance differs"),
    ("nvcc not named", drop_provenance("cuda", "nvcc"),
     "does not name", "bin/nvcc, which configure resolved"),
    ("runtime library not named", drop_provenance("cuda", "libcudart.so"),
     "does not name", "which configure resolved"),
    ("runtime header not named", drop_provenance("cuda", "cuda_runtime.h"),
     "does not name", "cuda_runtime.h, which configure resolved"),
    ("second librmm entry", second_librmm, "lists package librmm more than once", ""),
)
STOCK_CASES = (("stock record without a lock", no_lock, "names no lock", ""),)
SKIP = 77


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--cmake", required=True)
    arguments = parser.parse_args()
    cache = cache_values(arguments.cache)
    manifest_path = Path(cache["CUGEO_GEOMETRY_CUDF_PHASE0_CANDIDATE_MANIFEST"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    origin = manifest.get("candidate_origin", "source-build")
    if origin != "prebuilt-package":
        print(f"SKIP the Phase-0 candidate is a {origin}, not a prebuilt package")
        return SKIP
    record = json.loads(
        Path(manifest["sources_and_patches"]["package_record"]["path"]).read_text(encoding="utf-8"))
    packages = record.get("packages")
    if not isinstance(packages, list):
        print(f"the package record's packages is {packages!r}, not a list", file=sys.stderr)
        return 1
    if not packages:
        print("SKIP the package record lists no packages, so it has no CCCL or CUDA provenance")
        return SKIP
    stock = cache.get("CUGEO_GEOMETRY_CUDF_STOCK_CUDF", "OFF").upper() in ("ON", "1", "TRUE", "YES")
    work = arguments.work_dir.resolve()
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    build = work / "build"
    replay = replay_arguments(cache)
    environment = replay_environment(cache)
    failures = []
    for index, (name, change, expected, detail) in enumerate(CASES + (STOCK_CASES if stock else ())):
        case = work / f"case-{index}"
        case.mkdir()
        changed = copy.deepcopy(record)
        change(changed)
        record_path = case / "cudf-candidate-package-record.json"
        record_path.write_text(json.dumps(changed, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        rebound = copy.deepcopy(manifest)
        digest = sha256(record_path)
        rebound["candidate"]["package_record_sha256"] = digest
        rebound["sources_and_patches"]["package_record"] = {"path": str(record_path), "sha256": digest}
        case_manifest = case / "phase0-candidate-manifest.json"
        case_manifest.write_text(json.dumps(rebound, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        command = [arguments.cmake, "-S", str(arguments.source.resolve()), "-B", str(build),
                   "-G", cache["CMAKE_GENERATOR"], *replay, "-DCUGEO_GEOMETRY_CUDF_BUILD_TESTS=OFF",
                   f"-DCUGEO_GEOMETRY_CUDF_PHASE0_CANDIDATE_MANIFEST={case_manifest}"]
        result = subprocess.run(command, capture_output=True, text=True, env=environment)
        output = " ".join((result.stdout + result.stderr).split())
        if result.returncode == 0:
            failures.append(f"[{name}] configure accepted the changed record")
        elif expected not in output or detail not in output:
            failures.append(f"[{name}] refused for another reason:\n{result.stdout}{result.stderr}")
        else:
            print(f"[{name}] ok")
    for failure in failures:
        print(failure, file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
