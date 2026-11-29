#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record mutable development build/loader identity and reject a second cuDF image."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from native.source_inventory import load_and_validate_candidate_source_manifest


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def headers(path: Path, suffixes: set[str] | None = None) -> dict:
    value = hashlib.sha256()
    count = 0
    for item in sorted(path.rglob("*")):
        if item.is_file() and (suffixes is None or item.suffix in suffixes):
            relative = item.relative_to(path).as_posix().encode()
            value.update(len(relative).to_bytes(8, "little"))
            value.update(relative)
            value.update(bytes.fromhex(digest(item)))
            count += 1
    if not count:
        raise ValueError(f"no installed headers at {path}")
    return {"path": str(path), "files": count, "sha256": value.hexdigest()}


def workspace_sources() -> dict:
    # Include new engine-neutral selectors and tooling outside the adapter.
    # Adjacent/embedded dependency clones and generated build trees are excluded.
    names = subprocess.check_output([
        "git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"
    ]).decode().split("\0")
    roots = ("backends/", "crates/", "common/", "include/", "src/", "tools/",
             "tests/", "docs/", "python/")
    top = {"Cargo.toml", "Cargo.lock", "CMakeLists.txt", "pyproject.toml", "uv.lock"}
    value = hashlib.sha256()
    count = 0
    for name in sorted(set(names)):
        path = Path(name)
        if (name in top or name.startswith(roots)) and path.is_file():
            encoded = name.encode()
            value.update(len(encoded).to_bytes(8, "little"))
            value.update(encoded)
            value.update(bytes.fromhex(digest(path)))
            count += 1
    return {"path": str(Path.cwd()), "files": count, "sha256": value.hexdigest()}


def output(*command: str, cwd: Path | None = None) -> str:
    return subprocess.check_output(command, text=True, stderr=subprocess.STDOUT, cwd=cwd).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--rapids", type=Path, required=True)
    parser.add_argument("--sdk", type=Path, required=True)
    parser.add_argument("--kvikio", type=Path, help="Exact installed KvikIO headers used by the file fixture")
    parser.add_argument("--source-identity", type=Path, required=True)
    parser.add_argument("--cudf-source-manifest", type=Path,
                        help="Exact inventory and ordered patch identities for selected cuDF")
    parser.add_argument("--sanitizer", type=Path,
                        help="Exact Compute Sanitizer executable used for this closure")
    parser.add_argument("--validation-runtime", type=Path,
                        help="Exact CUDA runtime used during sanitizer validation, if separately selected")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists; retain the previous identity")
    executable = args.executable.resolve(strict=True)
    rapids = args.rapids.resolve(strict=True)
    sdk = args.sdk.resolve(strict=True)
    loader = output("ldd", str(executable))
    if "not found" in loader:
        raise ValueError(f"unresolved runtime library:\n{loader}")
    libraries = {}
    for name, filename in re.findall(r"^\s*(\S+)\s+=>\s+(/\S+)", loader, re.MULTILINE):
        path = Path(filename).resolve(strict=True)
        libraries[name] = {"path": str(path), "sha256": digest(path)}
    cuDF = [record for name, record in libraries.items() if name.startswith("libcudf.so")]
    expected = (rapids / "cudf-install/lib/libcudf.so").resolve(strict=True)
    if len(cuDF) != 1 or Path(cuDF[0]["path"]) != expected:
        raise ValueError("runtime does not load exactly the selected installed cuDF image")
    receipt = {
        "scope": "mutable development identity; not qualification or acceptance",
        "source_commit": output("git", "rev-parse", "HEAD"),
        "workspace_source_tree": workspace_sources(),
        "source_diff_sha256": hashlib.sha256(subprocess.check_output(["git", "diff", "HEAD"])).hexdigest(),
        # Unlike git diff, this also covers newly added, untracked source files.
        "adapter_source_tree": headers(Path(__file__).resolve().parents[1],
                                       {".cpp", ".h", ".hpp", ".rs", ".toml", ".txt",
                                        ".md", ".py", ".sh", ".patch", ".json"}),
        "shared_metadata_source_tree": headers(
            Path(__file__).resolve().parents[3] / "common/metadata"),
        "cmake_cache_sha256": digest(executable.parent / "CMakeCache.txt"),
        "velox": json.loads(args.source_identity.read_text()),
        "executable": {"path": str(executable), "sha256": digest(executable)},
        "loader": loader,
        "libraries": libraries,
        "installed_headers": {
            "cudf": headers(rapids / "cudf-install/include/cudf"),
            "rmm": headers(rapids / "runtime/include/rmm"),
            "cccl": headers(rapids / "cudf-install/include/rapids"),
            "sdk": headers(sdk / "include"),
        },
        "sdk": {"path": str(sdk), "sha256": digest((sdk / "lib/libcugeo_geometry_cuda.so").resolve(strict=True))},
        "tools": {"gcc": output("gcc", "--version").splitlines()[0],
                  "cuda": output("/usr/local/cuda/bin/nvcc", "--version"),
                  "rust": output(str(Path.home() / ".cargo/bin/rustc"), "--version",
                                cwd=Path(__file__).resolve().parents[3])},
        "gpu": output("nvidia-smi", "--query-gpu=name,driver_version,compute_cap", "--format=csv,noheader"),
    }
    if args.cudf_source_manifest:
        document, replay = load_and_validate_candidate_source_manifest(
            args.cudf_source_manifest.resolve(strict=True))
        receipt["cudf_source"] = {
            "manifest": str(args.cudf_source_manifest.resolve()),
            "manifest_sha256": digest(args.cudf_source_manifest),
            "origin": document["origin"], "patches": document["patches"], **replay,
        }
    if args.sanitizer:
        sanitizer = args.sanitizer.resolve(strict=True)
        receipt["sanitizer"] = {
            "path": str(sanitizer), "sha256": digest(sanitizer),
            "version": output(str(sanitizer), "--version"),
            "installed_tree": headers(sanitizer.parent),
        }
    if args.validation_runtime:
        runtime = args.validation_runtime.resolve(strict=True)
        receipt["validation_runtime"] = {
            "path": str(runtime), "sha256": digest(runtime),
            "selection": "explicit validation runtime; compare with loaded libraries above",
        }
    if args.kvikio:
        receipt["kvikio_installed_headers"] = headers(args.kvikio.resolve(strict=True) / "include")
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
