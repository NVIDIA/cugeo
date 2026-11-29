#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate a Python distribution and write its file-level SPDX inventory."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import tarfile
import tempfile
import zipfile
from collections.abc import Iterable

from ..build import contract as cuda_contract
from ..paths import prepare_output


BUILD_SCRIPT_INPUTS = (
    "registry/operations.json",
    "registry/cuda_argument_layouts.json",
    "config/cuda-build-contract.json",
    "VERSION",
)
NOTICE_FILES = ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md")
SDIST_REQUIRED_FILES = (
    "Cargo.lock",
    "Cargo.toml",
    "LICENSE",
    "MANIFEST.in",
    "NOTICE",
    "README.md",
    "THIRD_PARTY_NOTICES.md",
    "VERSION",
    "build.rs",
    "config/cuda-build-contract.json",
    "cugeo/proj/__init__.py",
    "cugeo/proj/_core.py",
    "cugeo/proj/_ffi/__init__.py",
    "cugeo/proj/_ffi/buffers.py",
    "cugeo/proj/_ffi/crs.py",
    "cugeo/proj/_ffi/library.py",
    "cugeo/proj/_ffi/signatures.py",
    "cugeo/proj/_ffi/structures.py",
    "cugeo/proj/execution.py",
    "cugeo/proj/crs.py",
    "cugeo/proj/frame.py",
    "cugeo/proj/geocentric.py",
    "cugeo/proj/helmert.py",
    "cugeo/proj/transformer.py",
    "include/cugeo/proj/crs.h",
    "pyproject.toml",
    "registry/operations.json",
    "rust-toolchain.toml",
    "schemas/cuda-build-evidence.schema.json",
    "schemas/geocentric-qualification.schema.json",
    "schemas/helmert-qualification.schema.json",
    "schemas/qualification-record.schema.json",
    "schemas/solver-telemetry.schema.json",
    "setup.py",
    "src/bin/bench.rs",
    "src/bin/qualify.rs",
    "src/buffer.rs",
    "src/cuda/context.rs",
    "src/cuda/launch.rs",
    "src/cuda/mod.rs",
    "src/cuda/runtime.rs",
    "src/cuda_arguments/conformal.rs",
    "src/cuda_arguments/cylindrical.rs",
    "src/cuda_arguments/equal_area.rs",
    "src/cuda_arguments/mod.rs",
    "src/cuda_arguments/repair.rs",
    "src/cuda_arguments/specialized.rs",
    "src/cuda_arguments/utm.rs",
    "src/cuda_arguments/world.rs",
    "src/error.rs",
    "src/ffi/arrow.rs",
    "src/ffi/common.rs",
    "src/ffi/crs.rs",
    "src/ffi/descriptors.rs",
    "src/ffi/frame.rs",
    "src/ffi/geocentric.rs",
    "src/ffi/helmert.rs",
    "src/ffi/mod.rs",
    "src/ffi/projection.rs",
    "src/lib.rs",
    "src/generated/cuda_argument_layouts.rs",
    "src/generated/mod.rs",
    "src/lowering/azimuthal.rs",
    "src/lowering/common.rs",
    "src/lowering/conformal.rs",
    "src/lowering/cylindrical.rs",
    "src/lowering/equal_area.rs",
    "src/lowering/mod.rs",
    "src/lowering/repair.rs",
    "src/lowering/sinu_robin.rs",
    "src/lowering/specialized.rs",
    "src/lowering/tmerc.rs",
    "src/lowering/world.rs",
    "src/math.rs",
    "src/operation.rs",
    "src/plan.rs",
    "src/proj.rs",
    "src/proj/crs.rs",
    "src/qualification_telemetry.rs",
    "src/registry/load.rs",
    "src/registry/mod.rs",
    "src/registry/model.rs",
    "src/registry/validation/frame.rs",
    "src/registry/validation/geocentric.rs",
    "src/registry/validation/helmert.rs",
    "src/registry/validation/mod.rs",
    "src/registry/validation/projection.rs",
)


def source_build_inputs(data: bytes) -> set[str]:
    contract = json.loads(data)
    if not isinstance(contract, dict):
        raise ValueError("CUDA build contract must be an object")
    cuda_contract.validate(contract)
    inputs = set(BUILD_SCRIPT_INPUTS)
    for key in ("sources", "common_inputs"):
        entries = contract.get(key)
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"CUDA build contract needs non-empty {key}")
        for name in entries:
            if (
                not isinstance(name, str) or not name or "\\" in name
                or any(ord(char) < 32 for char in name)
                or pathlib.PurePosixPath(name).is_absolute()
                or any(part in ("", ".", "..") for part in name.split("/"))
            ):
                raise ValueError(f"invalid CUDA build input path: {name!r}")
            inputs.add(name)
    layout = contract.get("argument_layout")
    if (
        not isinstance(layout, dict)
        or layout.get("path") != "registry/cuda_argument_layouts.json"
        or type(layout.get("version")) is not int
        or not 0 <= layout["version"] <= 0xFFFFFFFF
    ):
        raise ValueError("invalid CUDA argument layout contract")
    inputs.add(layout["path"])
    return inputs


def _safe_name(name: str) -> str:
    path = pathlib.PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"archive contains unsafe member path: {name}")
    return path.as_posix().removeprefix("./")


def read_archive(path: pathlib.Path) -> tuple[str, dict[str, bytes]]:
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as archive:
            members = {}
            for info in archive.infolist():
                if info.is_dir():
                    continue
                name = _safe_name(info.filename)
                if name in members:
                    raise ValueError(f"archive contains duplicate member: {name}")
                members[name] = archive.read(info)
        return "wheel", members
    if path.name.endswith((".tar.gz", ".tar.bz2", ".tar.xz")):
        with tarfile.open(path, mode="r:*") as archive:
            members = {}
            for info in archive.getmembers():
                if not info.isfile():
                    continue
                extracted = archive.extractfile(info)
                if extracted is None:
                    raise ValueError(f"cannot read archive member: {info.name}")
                name = _safe_name(info.name)
                if name in members:
                    raise ValueError(f"archive contains duplicate member: {name}")
                members[name] = extracted.read()
        return "sdist", members
    raise ValueError("expected a .whl or compressed-tar source distribution")


def _wheel_relative_names(names: Iterable[str]) -> set[str]:
    relative = set()
    for name in names:
        parts = pathlib.PurePosixPath(name).parts
        for index, part in enumerate(parts):
            if part.endswith(".dist-info"):
                tail = parts[index + 1 :]
                if tail[:1] == ("licenses",):
                    tail = tail[1:]
                relative.add("/".join(tail))
    return relative


def _sdist_relative_names(names: Iterable[str]) -> set[str]:
    names = set(names)
    roots = {pathlib.PurePosixPath(name).parts[0] for name in names}
    if len(roots) != 1:
        raise ValueError("sdist must have one top-level directory")
    root = roots.pop()
    return {
        pathlib.PurePosixPath(name).relative_to(root).as_posix()
        for name in names
        if name != root
    }


def validate_distribution(kind: str, members: dict[str, bytes]) -> None:
    names = set(members)
    if kind == "wheel":
        installed = _wheel_relative_names(names)
        missing = sorted(set(NOTICE_FILES) - installed)
        if missing:
            raise ValueError(
                "wheel is missing installed license/notice files: " + ", ".join(missing)
            )
        return

    relative_names = _sdist_relative_names(names)
    root = next(iter(names)).split("/", 1)[0]
    relative = {name.removeprefix(root + "/"): data for name, data in members.items()}
    required = set(SDIST_REQUIRED_FILES)
    contract_path = "config/cuda-build-contract.json"
    if contract_path in relative:
        required.update(source_build_inputs(relative[contract_path]))
    missing_files = sorted(required - relative_names)
    if missing_files:
        raise ValueError(
            "sdist is incomplete for an offline source build; missing files: "
            + ", ".join(missing_files)
        )
    contract = json.loads(relative[contract_path])
    layout = json.loads(relative[contract["argument_layout"]["path"]])
    if (
        not isinstance(layout, dict)
        or type(layout.get("argument_layout_version")) is not int
        or layout["argument_layout_version"] != contract["argument_layout"]["version"]
    ):
        raise ValueError("CUDA build contract and argument layout versions differ")


def _dynamic_dependencies(dynamic_output: str) -> set[str]:
    return {
        line.split("[", 1)[1].split("]", 1)[0]
        for line in dynamic_output.splitlines()
        if "(NEEDED)" in line and "[" in line and "]" in line
    }


def validate_native_payload(path: pathlib.Path, cuda_major: int | None) -> None:
    """Check a prebuilt ELF payload's direct runtime dependencies without loading it."""
    dynamic = subprocess.run(
        ["readelf", "-d", str(path)], check=True, capture_output=True, text=True,
    ).stdout
    needed = _dynamic_dependencies(dynamic)
    if not needed:
        raise ValueError(f"native payload has no dynamic dependencies: {path}")
    if cuda_major is None:
        if any(name.startswith(("libcuda", "libnvrtc", "libnvJitLink")) for name in needed):
            raise ValueError(f"host payload has CUDA dependencies: {path}")
    else:
        _validate_cuda_dependencies(dynamic, cuda_major)


def _validate_cuda_dependencies(
    dynamic_output: str, expected_cuda_major: int | None = None
) -> None:
    needed = _dynamic_dependencies(dynamic_output)
    if not any(name.startswith("libcuda.so") for name in needed):
        raise ValueError("AOT CUDA wheel does not depend on the CUDA driver")
    if not any(name.startswith("libcudart.so") for name in needed):
        raise ValueError("AOT CUDA wheel does not depend on the CUDA runtime")
    if expected_cuda_major is not None and {
        name for name in needed if name.startswith("libcudart.so")
    } != {f"libcudart.so.{expected_cuda_major}"}:
        raise ValueError(
            f"CUDA {expected_cuda_major} payload does not depend on "
            f"libcudart.so.{expected_cuda_major}"
        )
    forbidden = sorted(
        name for name in needed if "nvrtc" in name.lower() or "oxide" in name.lower()
    )
    if forbidden:
        raise ValueError(
            "AOT CUDA wheel has a downstream compiler dependency: "
            + ", ".join(forbidden)
        )


def _validate_aot_cuda_payload(
    members: dict[str, bytes],
    architecture: str,
    library_name: str,
    expected_cuda_major: int | None,
) -> None:
    member_name = f"cugeo/proj/{library_name}"
    library = members.get(member_name)
    if library is None:
        raise ValueError(f"wheel does not contain {member_name}")
    expected_architecture = f"sm_{architecture}"
    nvcc = pathlib.Path(os.environ.get("CUDACXX", "/usr/local/cuda/bin/nvcc"))
    cuobjdump = nvcc.with_name("cuobjdump")
    if not cuobjdump.exists():
        discovered = shutil.which("cuobjdump")
        if discovered is None:
            raise ValueError("cuobjdump is required for AOT CUDA validation")
        cuobjdump = pathlib.Path(discovered)
    readelf = shutil.which("readelf")
    if readelf is None:
        raise ValueError("readelf is required for AOT CUDA validation")

    with tempfile.TemporaryDirectory() as directory:
        library_path = pathlib.Path(directory) / library_name
        library_path.write_bytes(library)
        dynamic = subprocess.run(
            [readelf, "-d", str(library_path)],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        _validate_cuda_dependencies(dynamic, expected_cuda_major)
        embedded = subprocess.run(
            [str(cuobjdump), "-lelf", str(library_path)],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    expected = f".{expected_architecture}.cubin"
    if expected not in embedded:
        raise ValueError(f"{library_name} does not contain {expected}")


def validate_aot_cuda_wheel(members: dict[str, bytes], architecture: str) -> None:
    forbidden_members = sorted(
        name
        for name in members
        if pathlib.PurePosixPath(name).name.lower()
        in {"cargo", "cuda-oxide", "nvcc", "nvrtc", "rustc"}
    )
    if forbidden_members:
        raise ValueError(
            "AOT CUDA wheel bundles a build tool: " + ", ".join(forbidden_members)
        )

    versioned = {
        major: f"libcugeo_proj_cuda{major}.so"
        for major in (12, 13)
        if f"cugeo/proj/libcugeo_proj_cuda{major}.so" in members
    }
    if versioned:
        missing = [major for major in (12, 13) if major not in versioned]
        if missing:
            raise ValueError(
                "multi-backend wheel is missing CUDA payloads: "
                + ", ".join(f"CUDA {major}" for major in missing)
            )
        if "cugeo/proj/libcugeo_proj.so" not in members:
            raise ValueError("multi-backend wheel is missing its host-only payload")
        for major, library_name in versioned.items():
            _validate_aot_cuda_payload(
                members, architecture, library_name, expected_cuda_major=major
            )
        return

    # Transitional single-backend wheels retain the original filename. They
    # can be inspected locally but are not the publishable two-major layout.
    _validate_aot_cuda_payload(
        members, architecture, "libcugeo_proj.so", expected_cuda_major=None
    )


def _created_time() -> str:
    if epoch := os.environ.get("SOURCE_DATE_EPOCH"):
        created = dt.datetime.fromtimestamp(int(epoch), tz=dt.timezone.utc)
    else:
        created = dt.datetime.now(tz=dt.timezone.utc)
    return created.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def create_inventory(
    path: pathlib.Path, members: dict[str, bytes]
) -> dict[str, object]:
    artifact_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    package_id = "SPDXRef-Package-cugeo-proj-distribution"
    files = []
    relationships = [
        {
            "spdxElementId": "SPDXRef-DOCUMENT",
            "relationshipType": "DESCRIBES",
            "relatedSpdxElement": package_id,
        }
    ]
    for index, (name, data) in enumerate(sorted(members.items()), start=1):
        file_id = (
            f"SPDXRef-File-{index}-{hashlib.sha256(name.encode()).hexdigest()[:12]}"
        )
        files.append(
            {
                "fileName": name,
                "SPDXID": file_id,
                "checksums": [
                    {
                        "algorithm": "SHA1",
                        "checksumValue": hashlib.sha1(data).hexdigest(),
                    },
                    {
                        "algorithm": "SHA256",
                        "checksumValue": hashlib.sha256(data).hexdigest(),
                    },
                ],
                "licenseConcluded": "NOASSERTION",
                "licenseInfoInFiles": ["NOASSERTION"],
                "copyrightText": "NOASSERTION",
            }
        )
        relationships.append(
            {
                "spdxElementId": package_id,
                "relationshipType": "CONTAINS",
                "relatedSpdxElement": file_id,
            }
        )
    return {
        "spdxVersion": "SPDX-2.3",
        "dataLicense": "CC0-1.0",
        "SPDXID": "SPDXRef-DOCUMENT",
        "name": f"{path.name} file inventory",
        "documentNamespace": f"https://cugeo-proj.invalid/spdx/{artifact_sha256}",
        "creationInfo": {
            "creators": ["Tool: cugeo-proj-artifact-inventory-0.1"],
            "created": _created_time(),
        },
        "packages": [
            {
                "name": "cugeo-proj Python distribution",
                "SPDXID": package_id,
                "packageFileName": path.name,
                "downloadLocation": "NOASSERTION",
                "filesAnalyzed": False,
                "checksums": [
                    {"algorithm": "SHA256", "checksumValue": artifact_sha256}
                ],
                "licenseConcluded": "NOASSERTION",
                "licenseDeclared": "Apache-2.0 AND MIT",
                "copyrightText": "NOASSERTION",
            }
        ],
        "files": files,
        "relationships": relationships,
    }


def inventory(path: pathlib.Path) -> pathlib.Path:
    kind, members = read_archive(path)
    validate_distribution(kind, members)
    document = create_inventory(path, members)
    output = path.with_suffix(path.suffix + ".spdx.json")
    prepare_output(output).write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("distribution", type=pathlib.Path)
    parser.add_argument(
        "--expect-cuda-arch",
        metavar="COMPUTE_CAPABILITY",
        help="also require AOT CUDA code for this architecture, for example 89",
    )
    args = parser.parse_args()
    try:
        kind, members = read_archive(args.distribution)
        validate_distribution(kind, members)
        if args.expect_cuda_arch:
            if kind != "wheel":
                raise ValueError("--expect-cuda-arch requires a wheel")
            validate_aot_cuda_wheel(members, args.expect_cuda_arch)
        document = create_inventory(args.distribution, members)
        output = args.distribution.with_suffix(args.distribution.suffix + ".spdx.json")
        prepare_output(output).write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    except (
        OSError,
        subprocess.CalledProcessError,
        tarfile.TarError,
        ValueError,
        zipfile.BadZipFile,
    ) as error:
        parser.error(str(error))
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
