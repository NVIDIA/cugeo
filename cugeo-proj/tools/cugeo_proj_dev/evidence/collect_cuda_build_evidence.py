#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Collect source-bound CUDA preparation and compiled-resource evidence.

The record produced here is a companion to the steady-state GPU comparison.
It never mixes wall-clock preparation samples into CUDA-event kernel timings.
Resource inspection is device independent.  ``--measure-preparation`` launches
fresh subprocesses so context establishment and eager CUDA module loading are
measured from an uninitialised process for every retained sample.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import subprocess
import sys
from typing import Any, Iterable

import jsonschema

from ..build.contract import (
    load as load_cuda_build_contract,
    supported_default_sass,
    toolkit_version_from_nvcc_output,
)
from ..paths import ROOT, prepare_output
from . import cuda_resource_inspection
from .cuda_build.common import (
    EvidenceError,
    _command,
    _sha256_bytes,
    _sha256_file,
    _tool_identity,
)
from .cuda_build.preparation import (
    _measure_preparation,
    _not_measured_preparation,
    _run_preparation_probe,
)
from .cuda_build.resources import (
    _attach_ptxas_resources,
    _inspect_object,
    _require_expected_sass_architectures,
)

SCHEMA_PATH = ROOT / "schemas/cuda-build-evidence.schema.json"
CUDA_BUILD_CONTRACT_PATH = ROOT / "config/cuda-build-contract.json"
CUDA_BUILD_CONTRACT = load_cuda_build_contract()
DEFAULT_LIBRARY = ROOT / "target/release/libcugeo_proj.so"
PRODUCTION_MANIFEST_GLOB = "*_manifest.json"


def _git_identity(allow_dirty: bool) -> tuple[str, str]:
    commit = _command(["git", "rev-parse", "HEAD"]).stdout.strip()
    status = _command(["git", "status", "--porcelain", "--untracked-files=all"]).stdout
    status = status.rstrip("\n")
    if status and not allow_dirty:
        raise EvidenceError(
            "the working tree is dirty; committed evidence requires a clean source tree"
        )
    return commit, status


def _production_manifests() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted((ROOT / "artifacts/cuda").glob(PRODUCTION_MANIFEST_GLOB)):
        value = json.loads(path.read_text())
        artifact_id = value.get("artifact_id", "")
        if not artifact_id.startswith("cuda-c-"):
            continue
        sources = value.get("sources")
        if not isinstance(sources, list) or not sources:
            raise EvidenceError(f"{path}: production manifest has no sources")
        for source in sources:
            source_path = ROOT / source["path"]
            actual = _sha256_file(source_path)
            if actual != source["sha256"]:
                raise EvidenceError(
                    f"{path}: {source['path']} digest is {actual}, expected {source['sha256']}"
                )
        records.append(
            {
                "artifact_id": artifact_id,
                "path": path.relative_to(ROOT).as_posix(),
                "sha256": _sha256_file(path),
                "manifest": value,
            }
        )
    if not records:
        raise EvidenceError("no production CUDA C manifests found")
    return records


def _expected_objects(manifests: Iterable[dict[str, Any]]) -> dict[str, str]:
    objects: dict[str, str] = {}
    sources = CUDA_BUILD_CONTRACT["sources"]
    for source_path in sources:
        member = f"{pathlib.PurePosixPath(source_path).stem}_cuda.o"
        previous = objects.setdefault(member, source_path)
        if previous != source_path:
            raise EvidenceError(
                f"object member {member} is ambiguous: {previous} and {source_path}"
            )
    for record in manifests:
        for source in record["manifest"]["sources"]:
            source_path = source["path"]
            if source_path.endswith(".cu") and source_path not in sources:
                raise EvidenceError(
                    f"manifest CUDA source is absent from the build contract: {source_path}"
                )
    return objects


def _archive_objects(
    archive: pathlib.Path, object_dir: pathlib.Path, expected: dict[str, str]
) -> tuple[list[str], list[tuple[pathlib.Path, str]]]:
    archive_members = [
        line for line in _command(["ar", "t", str(archive)]).stdout.splitlines() if line
    ]
    if len(archive_members) != len(set(archive_members)):
        raise EvidenceError("archive contains duplicate members")
    if not expected or set(archive_members) != set(expected):
        raise EvidenceError(
            f"archive members do not match the CUDA build contract: got {sorted(archive_members)}, expected {sorted(expected)}"
        )
    objects = []
    for member in sorted(expected):
        path = object_dir / member
        if not path.is_file():
            raise EvidenceError(f"archive member has no matching build object: {path}")
        archive_bytes = subprocess.run(
            ["ar", "p", str(archive), member],
            cwd=ROOT,
            check=True,
            stdout=subprocess.PIPE,
        ).stdout
        archive_member_sha256 = _sha256_bytes(archive_bytes)
        if archive_member_sha256 != _sha256_file(path):
            raise EvidenceError(f"archive member {member} does not match {path}")
        objects.append((path, archive_member_sha256))
    return archive_members, objects


def _source_bundle(manifests: Iterable[dict[str, Any]]) -> dict[str, Any]:
    paths = {
        *(ROOT / "src").rglob("*.rs"),
        *(ROOT / "include").rglob("*.h"),
        *(ROOT / "kernels/cuda").rglob("*.cu"),
        *(ROOT / "kernels/cuda").rglob("*.cuh"),
        ROOT / "Cargo.toml",
        ROOT / "Cargo.lock",
        ROOT / "build.rs",
        ROOT / "registry/operations.json",
        ROOT / "registry/cuda_argument_layouts.json",
        CUDA_BUILD_CONTRACT_PATH,
        ROOT / "tools/cugeo_proj_dev/build/contract.py",
        ROOT / "tools/cugeo_proj_dev/evidence/device_identity.py",
        ROOT / "tools/cugeo_proj_dev/percentile.py",
        ROOT / "tools/cugeo_proj_dev/paths.py",
        ROOT / "tools/device_identity.py",
        ROOT / "tools/cuda_resource_inspection.py",
        pathlib.Path(__file__).resolve(),
        pathlib.Path(cuda_resource_inspection.__file__).resolve(),
        *(pathlib.Path(__file__).resolve().parent / "cuda_build").glob("*.py"),
        SCHEMA_PATH,
    }
    for record in manifests:
        paths.add(ROOT / record["path"])
        for source in record["manifest"]["sources"]:
            paths.add(ROOT / source["path"])
    members: list[dict[str, str]] = []
    aggregate = hashlib.sha256()
    for path in sorted(paths, key=lambda value: value.relative_to(ROOT).as_posix()):
        relative = path.relative_to(ROOT).as_posix()
        content = path.read_bytes()
        members.append({"path": relative, "sha256": _sha256_bytes(content)})
        aggregate.update(relative.encode("utf-8"))
        aggregate.update(b"\0")
        aggregate.update(content)
        aggregate.update(b"\0")
    return {"sha256": aggregate.hexdigest(), "members": members}


def _compiler_contract(
    manifests: list[dict[str, Any]], nvcc: pathlib.Path
) -> dict[str, Any]:
    compiler_source = CUDA_BUILD_CONTRACT["compiler"]
    architecture_source = CUDA_BUILD_CONTRACT["architectures"]
    expected_compiler = {
        "name": compiler_source["name"],
        "executable": {
            "default": compiler_source["fallback"],
            "environment_override": compiler_source["environment_override"],
        },
        "options": compiler_source["flags"],
    }
    expected_targets = {
        "default_sass": architecture_source["default_sass"],
        "default_ptx": architecture_source["default_ptx"],
        "environment_override": architecture_source["environment_override"],
        "ptx_policy": architecture_source["ptx_policy"],
        "minimum_toolkit_versions": architecture_source[
            "minimum_toolkit_versions"
        ],
        "unsupported_default_policy": architecture_source[
            "unsupported_default_policy"
        ],
    }
    contracts = [record["manifest"].get("compiler") for record in manifests]
    first = contracts[0]
    if any(contract != first for contract in contracts[1:]):
        raise EvidenceError("production manifests do not share one compiler contract")
    if first != expected_compiler:
        raise EvidenceError("production manifests do not match the canonical compiler contract")
    targets = [record["manifest"].get("target_architectures") for record in manifests]
    first_targets = targets[0]
    if any(target != first_targets for target in targets[1:]):
        raise EvidenceError(
            "production manifests do not share one architecture contract"
        )
    if first_targets != expected_targets:
        raise EvidenceError(
            "production manifests do not match the canonical architecture contract"
        )
    architecture_override = architecture_source["environment_override"]
    configured = os.environ.get(architecture_override)
    nvcc_identity = _tool_identity(nvcc, ["--version"])
    if configured is not None:
        architecture_numbers = [item.strip() for item in configured.split(",")]
    else:
        architecture_numbers = [
            item.removeprefix("sm_")
            for item in supported_default_sass(
                toolkit_version_from_nvcc_output(nvcc_identity["version_output"]),
                CUDA_BUILD_CONTRACT,
            )
        ]
    if not architecture_numbers or any(
        not item.isdigit() for item in architecture_numbers
    ):
        raise EvidenceError(
            f"{architecture_override} must be a comma-separated integer list"
        )
    options = list(first["options"])
    for architecture in architecture_numbers:
        options.extend(
            ["-gencode", f"arch=compute_{architecture},code=sm_{architecture}"]
        )
    options.extend(
        [
            "-gencode",
            f"arch=compute_{architecture_numbers[0]},code=compute_{architecture_numbers[0]}",
        ]
    )
    return {
        "nvcc": nvcc_identity,
        "ptxas": _tool_identity(nvcc.parent / "ptxas", ["--version"]),
        "resolved_options": options,
        "sass_architectures": [f"sm_{item}" for item in architecture_numbers],
        "ptx_architecture": f"compute_{architecture_numbers[0]}",
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=pathlib.Path, default=DEFAULT_LIBRARY)
    parser.add_argument("--archive", type=pathlib.Path)
    parser.add_argument("--object-dir", type=pathlib.Path)
    parser.add_argument(
        "--nvcc",
        type=pathlib.Path,
        default=pathlib.Path(
            os.environ.get(
                CUDA_BUILD_CONTRACT["compiler"]["environment_override"],
                CUDA_BUILD_CONTRACT["compiler"]["fallback"],
            )
        ),
    )
    parser.add_argument(
        "--cuobjdump",
        type=pathlib.Path,
        default=pathlib.Path("/usr/local/cuda/bin/cuobjdump"),
    )
    parser.add_argument("--measure-preparation", action="store_true")
    parser.add_argument("--preparation-warmups", type=int, default=5)
    parser.add_argument("--preparation-samples", type=int, default=21)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--output", type=pathlib.Path)
    parser.add_argument(
        "--internal-preparation-probe", action="store_true", help=argparse.SUPPRESS
    )
    return parser


def _execute(args: argparse.Namespace) -> dict[str, Any]:
    if args.archive is None or args.object_dir is None:
        raise EvidenceError("--archive and --object-dir are required")
    library = args.library.resolve()
    archive = args.archive.resolve()
    object_dir = args.object_dir.resolve()
    for path, label in ((library, "library"), (archive, "archive")):
        if not path.is_file():
            raise EvidenceError(f"missing {label}: {path}")
    if not object_dir.is_dir():
        raise EvidenceError(f"missing object directory: {object_dir}")

    commit, status = _git_identity(args.allow_dirty)
    manifests = _production_manifests()
    compiler = _compiler_contract(manifests, args.nvcc)
    expected = _expected_objects(manifests)
    archive_members, archive_objects = _archive_objects(archive, object_dir, expected)
    objects = []
    for path, archive_member_sha256 in archive_objects:
        member = path.name
        object_record = _inspect_object(
            path, expected[member], archive_member_sha256, args.cuobjdump
        )
        _require_expected_sass_architectures(object_record, compiler)
        _attach_ptxas_resources(
            object_record,
            ROOT / expected[member],
            args.nvcc,
            compiler["resolved_options"],
            args.cuobjdump,
        )
        objects.append(object_record)
    manifest_records = []
    for record in manifests:
        members = sorted(
            {
                f"{pathlib.PurePosixPath(source['path']).stem}_cuda.o"
                for source in record["manifest"]["sources"]
                if source["path"].endswith(".cu")
            }
        )
        manifest_records.append(
            {
                "artifact_id": record["artifact_id"],
                "path": record["path"],
                "sha256": record["sha256"],
                "object_members": members,
            }
        )
    preparation = (
        _measure_preparation(
            library,
            args.device,
            args.preparation_warmups,
            args.preparation_samples,
        )
        if args.measure_preparation
        else _not_measured_preparation()
    )
    cuobjdump_identity = _tool_identity(args.cuobjdump, ["--version"])
    architectures = sorted(
        {
            architecture["architecture"]
            for record in objects
            for architecture in record["architectures"]
        }
    )
    expected_architectures = sorted(compiler["sass_architectures"])
    resource_complete = architectures == expected_architectures and all(
        sorted(architecture["architecture"] for architecture in record["architectures"])
        == expected_architectures
        and len(record["ptx_images"]) == 1
        for record in objects
    )
    clean = not status
    return {
        "schema": "cugeo.proj.cuda-build-evidence.v1",
        "passed": bool(clean and preparation["measured"] and resource_complete),
        "identity": {
            "commit": commit,
            "working_tree_status": status,
            "source_bundle": _source_bundle(manifests),
            "library": {
                "path": str(library),
                "sha256": _sha256_file(library),
                "size_bytes": library.stat().st_size,
            },
            "archive": {
                "path": str(archive),
                "sha256": _sha256_file(archive),
                "size_bytes": archive.stat().st_size,
                "members": archive_members,
            },
            "compiler": compiler,
            "cuobjdump": cuobjdump_identity,
        },
        "measurement_boundaries": {
            "preparation": "fresh-process wall time; separate context, eager module load, plan, prepare, and workspace phases",
            "compiled_resources": "static inspection of the exact Cargo CUDA archive member objects",
            "steady_state_kernel_timing": "absent; measured separately when performance data is needed",
        },
        "preparation": preparation,
        "compiled_resources": {
            "complete": resource_complete,
            "observed_sass_architectures": architectures,
            "production_manifests": manifest_records,
            "objects": objects,
        },
    }


def main() -> int:
    args = _build_parser().parse_args()
    try:
        if args.internal_preparation_probe:
            print(
                json.dumps(_run_preparation_probe(args.library.resolve(), args.device))
            )
            return 0
        record = _execute(args)
        try:
            schema = json.loads(SCHEMA_PATH.read_text())
            jsonschema.Draft202012Validator.check_schema(schema)
            jsonschema.Draft202012Validator(schema).validate(record)
        except (
            OSError, UnicodeError, json.JSONDecodeError,
            jsonschema.ValidationError, jsonschema.SchemaError,
        ) as error:
            raise EvidenceError(
                f"CUDA build evidence failed schema validation: {error}"
            ) from error
        rendered = json.dumps(record, indent=2, sort_keys=True) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            prepare_output(args.output).write_text(rendered)
        else:
            sys.stdout.write(rendered)
        return 0 if record["passed"] else 2
    except EvidenceError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
