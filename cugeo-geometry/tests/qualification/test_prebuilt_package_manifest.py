# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import base64
import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from tools.native import prebuilt_package_manifest as prebuilt
from tools.native import source_inventory
from tests.qualification.test_cugeo_geometry_cudf_checkers import commit_all

LIBCUDF_ARCHIVE_SHA = "1" * 64
LIBRMM_ARCHIVE_SHA = "2" * 64
NVCC_ARCHIVE_SHA = "5" * 64
CUDART_ARCHIVE_SHA = "6" * 64
CUDART_DEV_ARCHIVE_SHA = "7" * 64


def _write(path: Path, text: str, mode: int | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    if mode is not None:
        path.chmod(mode)
    return path


def _conda_record(
    prefix: Path, name: str, version: str, archive_sha: str, files: tuple[str, ...] = ()
) -> Path:
    """Write an install record whose paths_data holds the current digest of each file.

    A symbolic link is recorded as a softlink without a digest, as conda does.
    """

    paths = [
        {"_path": relative, "path_type": "softlink"}
        if (prefix / relative).is_symlink()
        else {
            "_path": relative,
            "path_type": "hardlink",
            "sha256": source_inventory.sha256(prefix / relative),
            "sha256_in_prefix": source_inventory.sha256(prefix / relative),
        }
        for relative in files
    ]
    return _write(
        prefix / "conda-meta" / f"{name}-{version}-cuda13_0.json",
        json.dumps({
            "name": name,
            "version": version,
            "build": "cuda13_0",
            "channel": "https://conda.anaconda.org/rapidsai",
            "url": f"https://conda.anaconda.org/rapidsai/linux-64/{name}-{version}.conda",
            "sha256": archive_sha,
            "md5": "0" * 32,
            "files": list(files),
            "paths_data": {"paths": paths, "paths_version": 1},
        }),
    )


CUDF_FILES = (
    "lib/libcudf.so",
    "lib/cmake/cudf/cudf-config-version.cmake",
    "include/cudf/version_config.hpp",
    "include/cudf/column/column_device_view.cuh",
)
RMM_FILES = (
    "lib/librmm.so",
    "lib/cmake/rmm/rmm-config-version.cmake",
    "lib/rapids/cmake/cccl/cccl-config.cmake",
    "lib/rapids/cmake/cccl/cccl-config-version.cmake",
)
CUDART = "targets/x86_64-linux/lib/libcudart.so.13.4.48"
PACKAGES = (
    ("libcudf", "26.08.01", LIBCUDF_ARCHIVE_SHA),
    ("librmm", "26.08.00", LIBRMM_ARCHIVE_SHA),
    ("cuda-nvcc-tools", "13.4.48", NVCC_ARCHIVE_SHA),
    ("cuda-cudart_linux-64", "13.4.48", CUDART_ARCHIVE_SHA),
    ("cuda-cudart-dev_linux-64", "13.4.48", CUDART_DEV_ARCHIVE_SHA),
)


def _lock(path: Path, packages=PACKAGES) -> Path:
    """Write a conda explicit lock with one entry per (name, version, archive sha256)."""

    return _write(path, "@EXPLICIT\n" + "".join(
        f"https://conda.anaconda.org/rapidsai/linux-64/{name}-{version}-cuda13_0.conda#{sha}\n"
        for name, version, sha in packages))
CUDA_HEADER = "targets/x86_64-linux/include/cuda_runtime.h"


def _prefix(root: Path, *, cudf: bool = True, rmm: bool = True) -> Path:
    prefix = root / "env"
    if cudf:
        _write(prefix / "lib/libcudf.so", "libcudf bytes\n")
        _write(prefix / "lib/cmake/cudf/cudf-config-version.cmake",
               'set(PACKAGE_VERSION "26.08.01")\n')
        _write(prefix / "include/cudf/version_config.hpp", "#define CUDF_VERSION_MAJOR 26\n")
        _write(prefix / "include/cudf/column/column_device_view.cuh", "class column_device_view;\n")
        _conda_record(prefix, "libcudf", "26.08.01", LIBCUDF_ARCHIVE_SHA, CUDF_FILES)
    if rmm:
        _write(prefix / "lib/librmm.so", "librmm bytes\n")
        _write(prefix / "lib/cmake/rmm/rmm-config-version.cmake",
               'set(PACKAGE_VERSION "26.08.00")\n')
        _write(prefix / "lib/rapids/cmake/cccl/cccl-config.cmake", "# CCCL package\n")
        _write(prefix / "lib/rapids/cmake/cccl/cccl-config-version.cmake",
               "set(CCCL_VERSION_MAJOR 3)\nset(CCCL_VERSION_MINOR 4)\n"
               "set(CCCL_VERSION_PATCH 1)\nset(CCCL_VERSION_TWEAK 0)\n"
               "set(PACKAGE_VERSION ${CCCL_VERSION})\n")
        _conda_record(prefix, "librmm", "26.08.00", LIBRMM_ARCHIVE_SHA, RMM_FILES)
        _write(prefix / "bin/nvcc",
               "#!/bin/sh\necho 'Cuda compilation tools, release 13.4, V13.4.48'\n", 0o755)
        _conda_record(prefix, "cuda-nvcc-tools", "13.4.48", NVCC_ARCHIVE_SHA, ("bin/nvcc",))
        _write(prefix / CUDART, "cudart bytes\n")
        (prefix / "lib/libcudart.so").symlink_to(f"../{CUDART}")
        _conda_record(prefix, "cuda-cudart_linux-64", "13.4.48", CUDART_ARCHIVE_SHA, (CUDART,))
        _write(prefix / CUDA_HEADER, "/* cuda runtime */\n")
        _conda_record(prefix, "cuda-cudart-dev_linux-64", "13.4.48", CUDART_DEV_ARCHIVE_SHA,
                      (CUDA_HEADER, "lib/libcudart.so"))
    return prefix


WHEELS = {
    "libcudf-cu13": ("26.8.1", {
        "libcudf/__init__.py": "",
        "libcudf/lib64/libcudf.so": "libcudf bytes\n",
        "libcudf/lib64/cmake/cudf/cudf-config-version.cmake": 'set(PACKAGE_VERSION "26.08.01")\n',
        "libcudf/include/cudf/version_config.hpp": "#define CUDF_VERSION_MAJOR 26\n",
        "libcudf/include/cudf/types.hpp": "namespace cudf {}\n",
        "libcudf/include/cudf/detail/utilities.hpp": "namespace cudf::detail {}\n",
        "libcudf/include/cudf.hpp": "#pragma once\n",
        "libcudf/lib64/rapids/cmake/rapids-version.cmake": "set(RAPIDS_VERSION 26.08)\n",
    }),
    "librmm-cu13": ("26.8.0", {
        "librmm/load.py": "",
        "librmm/lib64/librmm.so": "librmm bytes\n",
        "librmm/lib64/rapids/cmake/rapids-version.cmake": "set(RAPIDS_VERSION 26.08)\n",
        "librmm/lib64/cmake/rmm/rmm-config-version.cmake": 'set(PACKAGE_VERSION "26.08.00")\n',
        "librmm/lib64/rapids/cmake/cccl/cccl-config.cmake": "# CCCL package\n",
        "librmm/lib64/rapids/cmake/cccl/cccl-config-version.cmake":
            "set(CCCL_VERSION_MAJOR 3)\nset(CCCL_VERSION_MINOR 4)\n"
            "set(CCCL_VERSION_PATCH 1)\nset(CCCL_VERSION_TWEAK 0)\n"
            "set(PACKAGE_VERSION ${CCCL_VERSION})\n",
        "librmm_cu13.libs/libbundled-0123abcd.so.1": "bundled bytes\n",
    }),
}
# The host's staging layout, written out independently of the code under test.
STAGING = (("libcudf/lib64", "lib"), ("libcudf/include", "include"),
           ("librmm/lib64", "lib"), ("librmm_cu13.libs", "lib"))


def _record_digest(data: bytes) -> str:
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")


def _dist_info(environment: Path, name: str) -> Path:
    version = WHEELS[name][0]
    return environment / f"lib/python3.12/site-packages/{name.replace('-', '_')}-{version}.dist-info"


def _staged(name: str) -> dict[str, str]:
    """The runtime-relative staged path and sha256 of each mapped file of wheel *name*."""

    staged = {}
    for relative, text in WHEELS[name][1].items():
        for source, target in STAGING:
            if relative.startswith(source + "/"):
                staged[target + relative[len(source):]] = hashlib.sha256(text.encode()).hexdigest()
    return dict(sorted(staged.items()))


def _wheel_prefix(root: Path) -> tuple[Path, Path]:
    """Install WHEELS with RECORDs into a Python environment and stage them into a prefix."""

    environment = root / "pyenv"
    site = environment / "lib/python3.12/site-packages"
    prefix = root / "staged"
    for name, (version, files) in WHEELS.items():
        dist_info = _dist_info(environment, name)
        metadata = _write(dist_info / "METADATA",
                          f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
        rows = [f"{relative},{_record_digest(text.encode())},{len(text.encode())}"
                for relative, text in files.items()]
        for relative, text in files.items():
            _write(site / relative, text)
        rows.append(f"{dist_info.name}/METADATA,{_record_digest(metadata.read_bytes())},"
                    f"{len(metadata.read_bytes())}")
        rows.append(f"{dist_info.name}/RECORD,,")
        _write(dist_info / "RECORD", "\r\n".join(rows) + "\r\n")
    for source, target in STAGING:
        for path in sorted((site / source).rglob("*")):
            if path.is_file():
                _write(prefix / target / path.relative_to(site / source), path.read_text())
    _write(prefix / "bin/nvcc",
           "#!/bin/sh\necho 'Cuda compilation tools, release 13.4, V13.4.48'\n", 0o755)
    return prefix, environment


class PrebuiltPackageManifestTests(unittest.TestCase):
    def setUp(self) -> None:
        self._directory = tempfile.TemporaryDirectory()
        self.root = Path(self._directory.name)
        self.sdk = self.root / "sdk"
        _write(self.sdk / "include/cugeo/geometry/cuda/api.h", "/* sdk */\n")
        self.cxx = _write(self.root / "toolchain/g++", "compiler\n")

    def tearDown(self) -> None:
        self._directory.cleanup()

    def run_tool(self, *extra: str, candidate: Path, runtime: Path | None = None) -> tuple[int, str]:
        argv = [
            "--output-root", str(self.root / "out"),
            "--candidate-root", str(candidate),
            "--spatial-root", str(self.sdk),
            "--cxx-compiler", str(self.cxx),
            *extra,
        ]
        if runtime is not None:
            argv += ["--runtime-root", str(runtime)]
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            status = prebuilt.main(argv)
        return status, stdout.getvalue() + stderr.getvalue()

    def manifest(self) -> dict:
        path = self.root / "out/evidence/phase0-candidate-manifest.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def check_runtime_origins(
        self, manifest_path: Path, accepted: bool, rejection: str = "runtime source origins rejected",
        cause: str | None = None,
    ) -> None:
        """Run verify-origins and native configure on *manifest_path*; a refusal names *cause*."""
        manifest = json.loads(manifest_path.read_bytes())
        lock = manifest["dependencies"]["runtime_and_transitive"]["lock"]["path"]
        direct = subprocess.run([sys.executable, source_inventory.__file__, "verify-origins",
            "--runtime-lock", lock, "--phase0-manifest", str(manifest_path)],
            capture_output=True, text=True)
        self.assertEqual(direct.returncode, 0 if accepted else 1, direct.stdout + direct.stderr)
        if cause is not None:
            self.assertIn(cause, direct.stderr)
        backend = Path(source_inventory.__file__).resolve().parents[2] / "backends/cudf"
        prefix = Path(manifest["dependencies"]["runtime_and_transitive"]["installed_prefix"]["root"])
        modules = self.root / "modules"
        marker = self.root / "reached-dependency-discovery"
        marker.unlink(missing_ok=True)
        _write(modules / "FindCUDAToolkit.cmake",
               f'file(WRITE "{marker}" "runtime origins accepted\\n")\n'
               'message(FATAL_ERROR "HOST_TEST_REACHED_DEPENDENCY_DISCOVERY")\n')
        script = _write(self.root / "runtime-origins.cmake", f'''cmake_minimum_required(VERSION 3.28)
set(Python3_EXECUTABLE "{sys.executable}")
set(CUGEO_GEOMETRY_CUDF_SOURCE_INVENTORY_VERIFIER "{source_inventory.__file__}")
set(CUGEO_GEOMETRY_CUDF_VELOX_PATCH_MANIFEST "{source_inventory.VELOX_PATCH_MANIFEST}")
set(CUGEO_GEOMETRY_CUDF_PATCH_DIRECTORY "{backend / 'patches'}")
set(CUGEO_GEOMETRY_CUDF_CANDIDATE_ORIGIN prebuilt-package)
set(CUGEO_GEOMETRY_CUDF_PHASE0_CANDIDATE_MANIFEST "{manifest_path}")
set(_CUGEO_GEOMETRY_CUDF_FORBIDDEN_CUDF_ROOT "{self.root / 'forbidden'}")
set(CUGEO_GEOMETRY_CUDA_PREFIX "{self.sdk}")
set(CMAKE_CUDA_COMPILER "{prefix / 'bin/nvcc'}")
set(CMAKE_CUDA_HOST_COMPILER "{self.cxx}")
set(CMAKE_CUDA_HOST_COMPILER_ID GNU)
set(CMAKE_CXX_COMPILER_ID GNU)
set(CMAKE_CUDA_HOST_COMPILER_VERSION 13.4)
set(CMAKE_CXX_COMPILER_VERSION 13.4)
set(CMAKE_MODULE_PATH "{modules}")
include("{backend / 'cmake/VerifyNativeDependencies.cmake'}")
cugeo_geometry_cudf_verify_native_dependencies()
''')
        cmake = subprocess.run(["cmake", "-P", str(script)], capture_output=True, text=True)
        self.assertEqual(cmake.returncode, 1, cmake.stdout + cmake.stderr)
        self.assertEqual(marker.exists(), accepted, cmake.stdout + cmake.stderr)
        self.assertIn("HOST_TEST_REACHED_DEPENDENCY_DISCOVERY" if accepted
                      else rejection, cmake.stderr)

    def test_runtime_origins_authenticate_each_record_through_native_cmake(self) -> None:
        prefix = _prefix(self.root)
        status, output = self.run_tool(candidate=prefix)
        self.assertEqual(status, 0, output)
        manifest_path = self.root / "out/evidence/phase0-candidate-manifest.json"
        manifest_bytes = manifest_path.read_bytes()
        manifest = json.loads(manifest_bytes)
        lock = Path(manifest["dependencies"]["runtime_and_transitive"]["lock"]["path"])
        lock_bytes = lock.read_bytes()
        runtime = json.loads(lock_bytes)
        self.check_runtime_origins(manifest_path, True)

        def publish_runtime(document):
            lock.write_text(json.dumps(document))
            changed = copy.deepcopy(manifest)
            changed["dependencies"]["runtime_and_transitive"]["lock"]["sha256"] = hashlib.sha256(lock.read_bytes()).hexdigest()
            manifest_path.write_text(json.dumps(changed))

        for component in ("rmm", "cccl"):
            for name, origin in (
                ("unknown", {"unexpected": "unchecked"}),
                ("snapshot", {"path": str(self.root / "absent-source"), "commit": "a" * 40,
                    "describe": "invalid", "snapshot": {"records": {
                        "path": str(self.root / "absent-record"), "sha256": "0" * 64},
                        "name": component, "source_root": str(self.root / "absent-source")}}),
            ):
                with self.subTest(component=component, origin=name):
                    changed = copy.deepcopy(runtime)
                    changed[component] = origin
                    publish_runtime(changed)
                    self.check_runtime_origins(manifest_path, False)
                    lock.write_bytes(lock_bytes)
                    manifest_path.write_bytes(manifest_bytes)
                    self.check_runtime_origins(manifest_path, True)

        for component in ("rmm", "cccl"):
            origin_root = self.root / f"{component}-origin"
            original = _write(origin_root / "source.txt", f"{component} source\n")
            commit = commit_all(origin_root, component)
            tree = subprocess.check_output(["git", "-C", str(origin_root), "rev-parse", "HEAD^{tree}"], text=True).strip()
            archive = subprocess.check_output(["git", "-C", str(origin_root), "archive", "HEAD"])
            snapshot = self.root / f"{component}-snapshot"
            _write(snapshot / "source.txt", original.read_text())
            file_sha = hashlib.sha256(original.read_bytes()).hexdigest()
            records = _write(self.root / f"{component}-records.json", json.dumps({"snapshots": [{
                "name": component, "source": str(origin_root), "commit": commit, "tree": tree,
                "archive_sha256": hashlib.sha256(archive).hexdigest(), "file_count": 1,
                "inventory_sha256": hashlib.sha256(f"source.txt={file_sha}\n".encode()).hexdigest()}]}))
            snapshot_origin = source_inventory.source_origin(snapshot, component, records)
            original.write_text("captured dirty Git source\n")
            git_origin = source_inventory.source_origin(origin_root, component)
            for name, origin in (("dirty-git", git_origin), ("snapshot", snapshot_origin)):
                with self.subTest(component=component, authenticated_origin=name):
                    changed = copy.deepcopy(runtime)
                    changed[component] = origin
                    publish_runtime(changed)
                    self.check_runtime_origins(manifest_path, True)
                    if name == "snapshot":
                        (snapshot / "source.txt").write_text("changed snapshot\n")
                        self.check_runtime_origins(manifest_path, False)
                        (snapshot / "source.txt").write_text(f"{component} source\n")
                        self.check_runtime_origins(manifest_path, True)
                    lock.write_bytes(lock_bytes)
                    manifest_path.write_bytes(manifest_bytes)
                    self.check_runtime_origins(manifest_path, True)

        originals = self.rebind_record(manifest_path,
                                       lambda record: record.update(packages=[], provenance={}))
        try:
            self.check_runtime_origins(manifest_path, False,
                                       cause="runtime package origins have no package proof")
        finally:
            self.restore_record(manifest_path, originals)
        self.check_runtime_origins(manifest_path, True)

    def test_runtime_package_proof_replays_selected_bytes_and_context(self) -> None:
        prefix = _prefix(self.root)
        lock_file = _lock(self.root / "environment.lock")
        status, output = self.run_tool("--lock", str(lock_file), candidate=prefix)
        self.assertEqual(status, 0, output)
        manifest_path = self.root / "out/evidence/phase0-candidate-manifest.json"
        manifest_bytes = manifest_path.read_bytes()
        manifest = json.loads(manifest_bytes)
        record_path = Path(manifest["sources_and_patches"]["package_record"]["path"])
        record_bytes = record_path.read_bytes()
        record = json.loads(record_bytes)
        self.check_runtime_origins(manifest_path, True)
        for relative in RMM_FILES:
            with self.subTest(published_file=relative):
                path = prefix / relative
                original = path.read_bytes()
                try:
                    path.write_bytes(original + b"changed\n")
                    self.check_runtime_origins(manifest_path, False)
                finally:
                    path.write_bytes(original)
                self.check_runtime_origins(manifest_path, True)
        for name in ("release", "root", "publisher", "lock", "record-hash", "files-type"):
            with self.subTest(package_proof=name):
                changed = copy.deepcopy(record)
                phase0 = copy.deepcopy(manifest)
                if name == "release":
                    changed["versions"]["rmm"] = "0.0"
                elif name == "root":
                    changed["runtime_root"] = str(self.sdk)
                elif name == "publisher":
                    changed["provenance"]["cccl"]["files"]["lib/rapids/cmake/cccl/cccl-config.cmake"] = "unrelated"
                elif name == "lock":
                    changed["lock"]["sha256"] = "0" * 64
                elif name == "files-type":
                    changed["packages"][1]["files"] = []
                record_path.write_text(json.dumps(changed))
                digest = hashlib.sha256(record_path.read_bytes()).hexdigest()
                phase0["sources_and_patches"]["package_record"]["sha256"] = digest if name != "record-hash" else "0" * 64
                phase0["candidate"]["package_record_sha256"] = digest
                manifest_path.write_text(json.dumps(phase0))
                try:
                    self.check_runtime_origins(
                        manifest_path, False, "candidate package record mismatch"
                        if name == "record-hash" else "runtime source origins rejected",
                        "runtime package proof files is not an object" if name == "files-type" else None)
                finally:
                    record_path.write_bytes(record_bytes)
                    manifest_path.write_bytes(manifest_bytes)
                self.check_runtime_origins(manifest_path, True)
        unrelated = prefix / "include/cudf/column/column_device_view.cuh"
        original = unrelated.read_bytes()
        try:
            unrelated.write_text("unrelated current install change\n")
            self.check_runtime_origins(manifest_path, True)
        finally:
            unrelated.write_bytes(original)

    def test_package_publication_protects_each_resolved_output(self) -> None:
        prefix = _prefix(self.root)
        protected = next((prefix / "conda-meta").glob("librmm-*.json"))
        original = protected.read_bytes()
        outputs = ("cudf-candidate-package-record.json", "runtime-lock.json",
                   "runtime-installation.json", "phase0-candidate-manifest.json")
        for name in (*outputs, "evidence-directory"):
            with self.subTest(alias=name):
                closure = self.root / f"alias-{name}"
                closure.mkdir()
                if name == "evidence-directory":
                    (closure / "evidence").symlink_to(protected.parent, target_is_directory=True)
                else:
                    (closure / "evidence").mkdir()
                    (closure / "evidence" / name).symlink_to(protected)
                before = source_inventory.inventory(prefix)
                try:
                    status, output = self.run_tool("--output-root", str(closure), candidate=prefix)
                    self.assertEqual(status, 1, output)
                    self.assertIn("protected retained input", output)
                    self.assertEqual(protected.read_bytes(), original)
                    self.assertEqual(source_inventory.inventory(prefix), before)
                    if name != "evidence-directory":
                        self.assertEqual([path.name for path in (closure / "evidence").iterdir()], [name])
                finally:
                    protected.write_bytes(original)
                    for path in protected.parent.iterdir():
                        if path.relative_to(prefix).as_posix() not in before:
                            path.unlink()
                status, output = self.run_tool("--output-root", str(self.root / f"restored-{name}"), candidate=prefix)
                self.assertEqual(status, 0, output)
                self.check_runtime_origins(self.root / f"restored-{name}/evidence/phase0-candidate-manifest.json", True)
        lock = _lock(self.root / "environment.lock")
        status, output = self.run_tool("--output-root", str(self.root), "--lock", str(lock), candidate=prefix)
        self.assertEqual(status, 0, output)
        disjoint = self.root / "disjoint-evidence"
        disjoint.mkdir()
        closure = self.root / "disjoint-alias"
        closure.mkdir()
        (closure / "evidence").symlink_to(disjoint, target_is_directory=True)
        status, output = self.run_tool("--output-root", str(closure), candidate=prefix)
        self.assertEqual(status, 0, output)
        self.check_runtime_origins(disjoint / "phase0-candidate-manifest.json", True)

    def test_package_publication_rejects_hardlinked_inputs(self) -> None:
        prefix = _prefix(self.root)
        protected = next((prefix / "conda-meta").glob("librmm-*.json"))
        original = protected.read_bytes()
        for name in ("cudf-candidate-package-record.json", "runtime-lock.json",
                     "runtime-installation.json", "phase0-candidate-manifest.json"):
            with self.subTest(target=name):
                closure = self.root / f"hardlink-{name}"
                evidence = closure / "evidence"
                evidence.mkdir(parents=True)
                os.link(protected, evidence / name)
                before = source_inventory.inventory(prefix)
                try:
                    status, output = self.run_tool("--output-root", str(closure), candidate=prefix)
                    self.assertEqual(status, 1, output)
                    self.assertEqual(protected.read_bytes(), original)
                    self.assertEqual(source_inventory.inventory(prefix), before)
                    self.assertEqual([path.name for path in evidence.iterdir()], [name])
                finally:
                    protected.write_bytes(original)
                restored = self.root / f"hardlink-restored-{name}"
                status, output = self.run_tool("--output-root", str(restored), candidate=prefix)
                self.assertEqual(status, 0, output)
                self.check_runtime_origins(restored / "evidence/phase0-candidate-manifest.json", True)
        reused = self.root / "unrelated-reuse"
        status, output = self.run_tool("--output-root", str(reused), candidate=prefix)
        self.assertEqual(status, 0, output)
        os.link(reused / "evidence/runtime-lock.json", self.root / "unrelated-hardlink")
        status, output = self.run_tool("--output-root", str(reused), candidate=prefix)
        self.assertEqual(status, 0, output)
        self.check_runtime_origins(reused / "evidence/phase0-candidate-manifest.json", True)

    def test_records_versions_packages_and_hashes_without_source_or_cache(self) -> None:
        prefix = _prefix(self.root)
        status, output = self.run_tool(candidate=prefix)
        self.assertEqual(status, 0, output)
        manifest = self.manifest()
        definition = source_inventory.MANIFEST_DEFINITIONS["phase0"]
        self.assertEqual(set(manifest), set(definition["fields"]) | set(definition["optional_fields"]))
        self.assertEqual(manifest["schema"], prebuilt.MANIFEST_SCHEMA)
        self.assertEqual(manifest["kind"], "spatial-cudf-phase0-candidate-manifest")
        self.assertEqual(manifest["candidate_origin"], "prebuilt-package")
        self.assertNotIn("cmake_cache", manifest["build_and_install"])
        self.assertNotIn("candidate", manifest["sources_and_patches"])
        self.assertEqual(manifest["sources_and_patches"]["applied_patches"], [])

        record_ref = manifest["sources_and_patches"]["package_record"]
        record_path = Path(record_ref["path"])
        self.assertEqual(source_inventory.sha256(record_path), record_ref["sha256"])
        self.assertEqual(manifest["candidate"]["package_record_sha256"], record_ref["sha256"])
        record = json.loads(record_path.read_text(encoding="utf-8"))
        self.assertEqual(set(record), set(source_inventory.MANIFEST_DEFINITIONS["package"]["fields"]))
        self.assertEqual(record["versions"], {
            "libcudf": "26.08.01", "rmm": "26.08.00", "cccl": "3.4.1.0", "cuda": "13.4.48",
        })
        self.assertEqual([package["name"] for package in record["packages"]],
                         ["libcudf", "librmm", "cuda-nvcc-tools", "cuda-cudart-dev_linux-64",
                          "cuda-cudart_linux-64"])
        self.assertEqual(record["provenance"], {
            "cccl": {"version": "3.4.1.0", "files": {
                "lib/rapids/cmake/cccl/cccl-config-version.cmake": "librmm",
                "lib/rapids/cmake/cccl/cccl-config.cmake": "librmm",
            }},
            "cuda": {"version": "13.4.48", "files": {
                "bin/nvcc": "cuda-nvcc-tools",
                CUDA_HEADER: "cuda-cudart-dev_linux-64",
                CUDART: "cuda-cudart_linux-64",
            }},
        })
        self.assertEqual(record["packages"][4]["sha256"], CUDART_ARCHIVE_SHA)
        self.assertEqual(record["packages"][4]["files"], {
            CUDART: source_inventory.sha256(prefix / CUDART)})
        self.assertEqual(record["packages"][0]["sha256"], LIBCUDF_ARCHIVE_SHA)
        self.assertEqual(record["packages"][0]["build"], "cuda13_0")
        meta = Path(record["packages"][1]["record"]["path"])
        self.assertEqual(record["packages"][1]["record"]["sha256"], source_inventory.sha256(meta))
        self.assertEqual(record["schema"], prebuilt.PACKAGE_RECORD_SCHEMA)
        self.assertEqual(record["packages"][0]["files"], {
            relative: source_inventory.sha256(prefix / relative) for relative in CUDF_FILES
        })
        self.assertEqual(sorted(record["packages"][1]["files"]), sorted(RMM_FILES))

        library = prefix / "lib/libcudf.so"
        self.assertEqual(manifest["candidate"]["library_sha256"],
                         source_inventory.sha256(library))
        files = manifest["build_and_install"]["candidate_install"]["files"]
        self.assertEqual(files["lib/libcudf.so"], source_inventory.sha256(library))
        self.assertIn("conda-meta/libcudf-26.08.01-cuda13_0.json", files)
        runtime = manifest["dependencies"]["runtime_and_transitive"]
        self.assertEqual(runtime["installed_prefix"]["root"], str(prefix.resolve()))
        self.assertEqual(runtime["installed_prefix"]["files"], files)
        for name in ("lock", "installation"):
            path = Path(runtime[name]["path"])
            self.assertEqual(source_inventory.sha256(path), runtime[name]["sha256"])
        cache = manifest["toolchain"]["cmake_cache_values"]
        self.assertEqual(cache["CCCL_DIR"], str(prefix.resolve() / "lib/rapids/cmake/cccl"))
        self.assertEqual(cache["CMAKE_CUDA_COMPILER"], str(prefix.resolve() / "bin/nvcc"))
        self.assertEqual(manifest["inventory"]["candidate_sha256"],
                         source_inventory.inventory_digest(files))

    def test_sdk_inventory_leaves_out_the_test_support_directory(self) -> None:
        """An SDK built with BUILD_TESTING adds only share/cugeo-geometry-cuda/test-support; its inventory
        and digest equal those of the same SDK without it, and every other file still counts."""
        prefix = _prefix(self.root)
        status, output = self.run_tool(candidate=prefix)
        self.assertEqual(status, 0, output)
        without = self.manifest()
        _write(self.sdk / "share/cugeo-geometry-cuda/test-support/include/cugeo_geometry_cuda_test_support/gate.hpp",
               "#pragma once\n")
        _write(self.sdk / "share/cugeo-geometry-cuda/test-support/cmake/cugeo_geometry_cudaTestSupportHeaders.cmake",
               "set(cugeo_geometry_cuda_HEADER_INVENTORY \"\")\n")
        status, output = self.run_tool(candidate=prefix)
        self.assertEqual(status, 0, output)
        with_support = self.manifest()
        self.assertEqual(with_support["cugeo_geometry_cuda_sdk"], without["cugeo_geometry_cuda_sdk"])
        self.assertEqual(with_support["inventory"]["cugeo_geometry_cuda_sha256"],
                         without["inventory"]["cugeo_geometry_cuda_sha256"])
        _write(self.sdk / "share/cugeo-geometry-cuda/contracts/extra.json", "{}\n")
        status, output = self.run_tool(candidate=prefix)
        self.assertEqual(status, 0, output)
        self.assertIn("share/cugeo-geometry-cuda/contracts/extra.json", self.manifest()["cugeo_geometry_cuda_sdk"]["files"])

    def test_lock_must_hold_every_recorded_package(self) -> None:
        prefix = _prefix(self.root)
        lock = _lock(self.root / "env.lock")
        status, output = self.run_tool("--lock", str(lock), candidate=prefix)
        self.assertEqual(status, 0, output)
        record_path = Path(self.manifest()["sources_and_patches"]["package_record"]["path"])
        record = json.loads(record_path.read_text(encoding="utf-8"))
        self.assertEqual(record["lock"]["sha256"], source_inventory.sha256(lock))

        _lock(lock, PACKAGES[:-1])
        status, output = self.run_tool("--lock", str(lock), candidate=prefix)
        self.assertEqual(status, 1)
        self.assertIn("cuda file targets/x86_64-linux/include/cuda_runtime.h was not published",
                      output)

        # The archive digest alone is not an entry: name, version and build must match too.
        _lock(lock, PACKAGES[:1] + (("librmm", "26.08.01", LIBRMM_ARCHIVE_SHA),) + PACKAGES[2:])
        status, output = self.run_tool("--lock", str(lock), candidate=prefix)
        self.assertEqual(status, 1)
        self.assertIn(f"package librmm 26.08.00 (cuda13_0, archive sha256 {LIBRMM_ARCHIVE_SHA}) "
                      "is not an entry of the lock", output)

        _write(lock, "".join(f"sha256: {sha}\n" for _, _, sha in PACKAGES))
        status, output = self.run_tool("--lock", str(lock), candidate=prefix)
        self.assertEqual(status, 1)
        self.assertIn("has no <url>/<name>-<version>-<build>.conda#<sha256> lines", output)

    def test_records_outside_the_lock_vouch_for_nothing(self) -> None:
        # A patched header that an unrelated install record lists with its
        # patched digest.
        prefix = _prefix(self.root / "header")
        header = "include/cudf/column/column_device_view.cuh"
        _write(prefix / header, "// patched\n")
        _conda_record(prefix, "zz-unrelated", "1.0", "9" * 64, (header,))
        lock = _lock(self.root / "env.lock")
        status, output = self.run_tool("--lock", str(lock), candidate=prefix)
        self.assertEqual(status, 1)
        self.assertIn(f"package libcudf files differ from the published package under "
                      f"{prefix.resolve()}: {header}", output)

        # A rebuilt nvcc that a record named like no lock entry publishes,
        # reusing a locked archive digest.
        prefix = _prefix(self.root / "nvcc")
        _write(prefix / "bin/nvcc", "#!/bin/sh\necho 'V13.4.48'\n# patched\n", 0o755)
        _conda_record(prefix, "a-cuda-nvcc-tools", "13.4.48", NVCC_ARCHIVE_SHA, ("bin/nvcc",))
        status, output = self.run_tool("--lock", str(lock), candidate=prefix)
        self.assertEqual(status, 1)
        self.assertIn("cuda file bin/nvcc was not published by any installed package", output)

    def test_missing_package_metadata_fails(self) -> None:
        prefix = _prefix(self.root)
        for record in (prefix / "conda-meta").glob("librmm-*.json"):
            record.unlink()
        status, output = self.run_tool(candidate=prefix)
        self.assertEqual(status, 1)
        self.assertIn("packages without conda-meta install records: librmm", output)

    def test_provenance_names_the_package_that_published_each_file(self) -> None:
        prefix = _prefix(self.root)
        _write(prefix / "bin/nvcc", "#!/bin/sh\necho 'V13.4.48'\n# rebuilt\n", 0o755)
        status, output = self.run_tool(candidate=prefix)
        self.assertEqual(status, 1)
        self.assertIn(f"cuda file bin/nvcc was not published by any installed package under "
                      f"{prefix.resolve()}", output)

        prefix = _prefix(self.root / "unrecorded")
        next((prefix / "conda-meta").glob("cuda-cudart-dev_linux-64-*.json")).unlink()
        status, output = self.run_tool(candidate=prefix)
        self.assertEqual(status, 1)
        self.assertIn(f"cuda file {CUDA_HEADER} was not published by any installed package",
                      output)

        prefix = _prefix(self.root / "elsewhere")
        outside = _write(self.root / "toolkit/bin/nvcc", "#!/bin/sh\necho 'V13.4.48'\n", 0o755)
        status, output = self.run_tool("--cuda-compiler", str(outside), candidate=prefix)
        self.assertEqual(status, 1)
        self.assertIn(f"cuda file {outside.resolve()} is not a file under {prefix.resolve()}",
                      output)

    def test_a_patched_package_file_is_refused(self) -> None:
        prefix = _prefix(self.root)
        header = prefix / "include/cudf/column/column_device_view.cuh"
        _write(header, "class column_device_view;\nvoid create(rmm::device_async_resource_ref);\n")
        library = prefix / "lib/libcudf.so"
        _write(library, "patched libcudf bytes\n")
        status, output = self.run_tool(candidate=prefix)
        self.assertEqual(status, 1)
        self.assertIn("package libcudf files differ from the published package", output)
        self.assertIn("include/cudf/column/column_device_view.cuh", output)
        self.assertIn("lib/libcudf.so", output)
        self.assertFalse((self.root / "out/evidence/phase0-candidate-manifest.json").exists())

    def test_a_missing_package_file_or_digest_list_is_refused(self) -> None:
        prefix = _prefix(self.root)
        (prefix / "include/cudf/version_config.hpp").unlink()
        status, output = self.run_tool(candidate=prefix)
        self.assertEqual(status, 1)
        self.assertIn("package libcudf files are missing", output)

        prefix = _prefix(self.root / "bare")
        record = next((prefix / "conda-meta").glob("librmm-*.json"))
        document = json.loads(record.read_text(encoding="utf-8"))
        del document["paths_data"]
        record.write_text(json.dumps(document), encoding="utf-8")
        status, output = self.run_tool(candidate=prefix)
        self.assertEqual(status, 1)
        self.assertIn("package librmm record lists no installed file digests", output)

    def test_a_file_another_installed_package_overwrote_is_accepted(self) -> None:
        prefix = _prefix(self.root)
        shared = "lib/cmake/rmm/rmm-config-version.cmake"
        _write(prefix / shared, 'set(PACKAGE_VERSION "26.08.00")\n# other package\n')
        _conda_record(prefix, "libkvikio", "26.08.00", "4" * 64, (shared,))
        status, output = self.run_tool(candidate=prefix)
        self.assertEqual(status, 0, output)

        lock = _lock(self.root / "env.lock", PACKAGES + (("libkvikio", "26.08.00", "4" * 64),))
        status, output = self.run_tool("--lock", str(lock), candidate=prefix)
        self.assertEqual(status, 0, output)

        _lock(lock)
        status, output = self.run_tool("--lock", str(lock), candidate=prefix)
        self.assertEqual(status, 1)
        self.assertIn(f"package librmm files differ from the published package under "
                      f"{prefix.resolve()}: {shared}", output)

        _write(prefix / shared, 'set(PACKAGE_VERSION "26.08.00")\n# neither package\n')
        status, output = self.run_tool(candidate=prefix)
        self.assertEqual(status, 1)
        self.assertIn(f"package librmm files differ from the published package under "
                      f"{prefix.resolve()}: {shared}", output)

    def test_separate_runtime_root_is_inventoried_and_searched(self) -> None:
        candidate = _prefix(self.root / "c", rmm=False)
        runtime = _prefix(self.root / "r", cudf=False)
        status, output = self.run_tool(candidate=candidate, runtime=runtime)
        self.assertEqual(status, 0, output)
        manifest = self.manifest()
        runtime_files = manifest["dependencies"]["runtime_and_transitive"]["installed_prefix"]
        self.assertEqual(runtime_files["root"], str(runtime.resolve()))
        self.assertIn("lib/librmm.so", runtime_files["files"])
        self.assertNotIn("lib/librmm.so", manifest["build_and_install"]["candidate_install"]["files"])
        self.assertEqual(manifest["toolchain"]["selected_artifacts"]["rmm"]["path"],
                         str(runtime.resolve() / "lib/librmm.so"))

    def test_artifacts_outside_their_roots_are_rejected(self) -> None:
        prefix = _prefix(self.root)
        outside = _write(self.root / "elsewhere/libcudf.so", "other\n")
        status, output = self.run_tool("--candidate-library", str(outside), candidate=prefix)
        self.assertEqual(status, 1)
        self.assertIn("inside the candidate root", output)

    def test_duplicate_install_records_are_rejected(self) -> None:
        prefix = _prefix(self.root)
        _conda_record(prefix, "libcudf", "26.08.02", "3" * 64)
        status, output = self.run_tool(candidate=prefix)
        self.assertEqual(status, 1)
        self.assertIn("more than one install record", output)

    def test_config_version_forms(self) -> None:
        literal = _write(self.root / "a.cmake", 'set(PACKAGE_VERSION "26.12.0")\n')
        self.assertEqual(prebuilt.config_version(literal), "26.12.0")
        components = _write(self.root / "b.cmake",
                            "set(CCCL_VERSION_MAJOR 3)\nset(CCCL_VERSION_MINOR 6)\n"
                            "set(CCCL_VERSION_PATCH 0)\nset(CCCL_VERSION_TWEAK 0)\n")
        self.assertEqual(prebuilt.config_version(components), "3.6.0.0")
        with self.assertRaises(ValueError):
            prebuilt.config_version(_write(self.root / "c.cmake", "# nothing\n"))

    def test_config_version_command_prints_the_version_and_refuses_what_declares_none(self) -> None:
        components = _write(self.root / "b.cmake",
                            "set(CCCL_VERSION_MAJOR 3)\nset(CCCL_VERSION_MINOR 6)\n"
                            "set(CCCL_VERSION_PATCH 0)\nset(CCCL_VERSION_TWEAK 0)\n")
        for argv, status, stream, text in (
                (["config-version", str(components)], 0, "out", "3.6.0.0\n"),
                (["config-version", str(_write(self.root / "c.cmake", "# nothing\n"))], 1, "err", "no package version"),
                (["config-version", str(self.root / "absent.cmake")], 1, "err", "absent.cmake"),
                (["config-version"], 2, "err", "usage:")):
            with self.subTest(argv=argv[1:]):
                out, err = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    self.assertEqual(prebuilt.main(argv), status)
                self.assertIn(text, (out if stream == "out" else err).getvalue())

    def wheel_manifest(self) -> tuple[Path, Path, Path]:
        prefix, environment = _wheel_prefix(self.root)
        status, output = self.run_tool("--python-environment", str(environment), candidate=prefix)
        self.assertEqual(status, 0, output)
        return prefix, environment, self.root / "out/evidence/phase0-candidate-manifest.json"

    def rebind_record(self, manifest_path: Path, change) -> tuple[bytes, bytes]:
        """Apply *change* to the package record, bind the manifest to it; return both originals."""
        manifest_bytes = manifest_path.read_bytes()
        manifest = json.loads(manifest_bytes)
        record_path = Path(manifest["sources_and_patches"]["package_record"]["path"])
        record_bytes = record_path.read_bytes()
        record = json.loads(record_bytes)
        change(record)
        record_path.write_text(json.dumps(record))
        digest = hashlib.sha256(record_path.read_bytes()).hexdigest()
        manifest["sources_and_patches"]["package_record"]["sha256"] = digest
        manifest["candidate"]["package_record_sha256"] = digest
        manifest_path.write_text(json.dumps(manifest))
        return manifest_bytes, record_bytes

    def restore_record(self, manifest_path: Path, originals: tuple[bytes, bytes]) -> None:
        manifest_path.write_bytes(originals[0])
        record_path = Path(json.loads(originals[0])["sources_and_patches"]["package_record"]["path"])
        record_path.write_bytes(originals[1])

    def test_a_prefix_staged_from_wheels_is_admitted_by_its_wheel_record_proof(self) -> None:
        prefix, environment, manifest_path = self.wheel_manifest()
        record = json.loads(Path(self.manifest()["sources_and_patches"]["package_record"]["path"])
                            .read_text(encoding="utf-8"))
        self.assertEqual((record["packages"], record["lock"], record["provenance"]), ([], None, {}))
        self.assertEqual(record["wheels"]["environment"], str(environment.resolve()))
        self.assertEqual(record["wheels"]["mapping"], sorted([list(rule) for rule in STAGING]))
        self.assertEqual(
            [(item["name"], item["version"], item["record"], item["files"])
             for item in record["wheels"]["distributions"]],
            [(name, WHEELS[name][0],
              {"path": str((_dist_info(environment, name) / "RECORD").resolve()),
               "sha256": hashlib.sha256((_dist_info(environment, name) / "RECORD").read_bytes()).hexdigest()},
              _staged(name))
             for name in ("libcudf-cu13", "librmm-cu13")])
        self.check_runtime_origins(manifest_path, True)

    def test_a_runtime_without_conda_or_wheel_proof_is_refused(self) -> None:
        prefix, environment, manifest_path = self.wheel_manifest()
        self.check_runtime_origins(manifest_path, True)
        package = {"name": "librmm", "version": "26.08.00", "build": "b", "channel": "c", "url": "u",
                   "sha256": "2" * 64, "md5": "0" * 32, "record": {"path": "/r", "sha256": "0" * 64},
                   "files": {}}
        origins = "runtime source origins rejected"
        for name, change, cause, rejection in (
            ("neither", lambda record: record.update(wheels=None),
             "runtime package origins have no package proof", origins),
            ("no distributions", lambda record: record["wheels"].update(distributions=[]),
             "runtime package origins have no wheel RECORD proof", origins),
            ("both", lambda record: record.update(packages=[package]),
             "runtime package record lists both conda and wheel proofs",
             "trusted Phase-0 librmm install record is missing"),
        ):
            with self.subTest(proof=name):
                originals = self.rebind_record(manifest_path, change)
                try:
                    self.check_runtime_origins(manifest_path, False, rejection, cause)
                finally:
                    self.restore_record(manifest_path, originals)
                self.check_runtime_origins(manifest_path, True)

    def test_a_staged_file_that_differs_from_its_wheel_record_is_refused(self) -> None:
        prefix, environment, manifest_path = self.wheel_manifest()
        for relative in ("lib/cmake/rmm/rmm-config-version.cmake",
                         "lib/rapids/cmake/cccl/cccl-config.cmake",
                         "lib/rapids/cmake/cccl/cccl-config-version.cmake"):
            with self.subTest(staged_file=relative):
                path = prefix / relative
                original = path.read_bytes()
                try:
                    path.write_bytes(original + b"# changed\n")
                    self.check_runtime_origins(
                        manifest_path, False,
                        cause=f"wheel librmm-cu13 staged files differ from its RECORD under "
                              f"{prefix.resolve()}: {relative}")
                finally:
                    path.write_bytes(original)
                self.check_runtime_origins(manifest_path, True)

        header = prefix / "include/cudf/version_config.hpp"
        header.write_text("#define CUDF_VERSION_MAJOR 27\n")
        status, output = self.run_tool("--python-environment", str(environment), "--output-root",
                                      str(self.root / "changed"), candidate=prefix)
        self.assertEqual(status, 1, output)
        self.assertIn(f"wheel libcudf-cu13 staged files differ from its RECORD under "
                      f"{prefix.resolve()}: include/cudf/version_config.hpp", output)

    def test_a_wheel_record_whose_digest_differs_is_refused(self) -> None:
        prefix, environment, manifest_path = self.wheel_manifest()
        record_file = _dist_info(environment, "librmm-cu13") / "RECORD"
        original = record_file.read_bytes()
        config = "lib/rapids/cmake/cccl/cccl-config.cmake"
        wheel_config = "librmm/lib64/rapids/cmake/cccl/cccl-config.cmake"
        config_bytes = (prefix / config).read_bytes()
        replaced = b"# CCCL package, replaced with a RECORD to match\n"

        def unrelated_row() -> None:
            record_file.write_bytes(original + b"librmm/extra.py,sha256=AAAA,0\r\n")

        def consistent_replacement() -> None:
            (prefix / config).write_bytes(replaced)
            record_file.write_bytes(original.replace(
                _record_digest(config_bytes).encode(), _record_digest(replaced).encode()))
            self.assertIn(f"{wheel_config},{_record_digest(replaced)}".encode(), record_file.read_bytes())

        for name, plant in (("unrelated row", unrelated_row), ("consistent replacement", consistent_replacement)):
            with self.subTest(record=name):
                try:
                    plant()
                    self.check_runtime_origins(manifest_path, False,
                                               cause="runtime wheel RECORD digest differs")
                finally:
                    record_file.write_bytes(original)
                    (prefix / config).write_bytes(config_bytes)
                self.check_runtime_origins(manifest_path, True)

    def test_the_wheel_environment_and_mapping_are_bound_inputs(self) -> None:
        prefix, environment, manifest_path = self.wheel_manifest()
        other_prefix, other = _wheel_prefix(self.root / "other")
        for name, change, cause in (
            ("unknown rule", lambda record: record["wheels"]["mapping"].__setitem__(0, ["libcudf/include", "lib"]),
             "is not <top>/lib64 -> lib, <top>/include -> include or <name>.libs -> lib"),
            ("environment", lambda record: record["wheels"].update(environment=str(other.resolve())),
             "runtime wheel RECORD path differs"),
            ("lock", lambda record: record.update(lock={"path": "/lock", "sha256": "0" * 64}),
             "runtime wheel proof names a conda lock"),
            ("files type", lambda record: record["wheels"]["distributions"][1].update(files=[]),
             "runtime wheel proof files is not an object"),
        ):
            with self.subTest(input=name):
                originals = self.rebind_record(manifest_path, change)
                try:
                    self.check_runtime_origins(manifest_path, False, cause=cause)
                finally:
                    self.restore_record(manifest_path, originals)
                self.check_runtime_origins(manifest_path, True)

        lock = _lock(self.root / "environment.lock")
        for extra, cause in (
            (("--lock", str(lock)), "the wheel form has none"),
            (("--runtime-root", str(other_prefix)), "the wheel form requires one staged prefix"),
        ):
            with self.subTest(generator=extra[0]):
                status, output = self.run_tool("--python-environment", str(environment), *extra,
                                              "--output-root", str(self.root / "refused"), candidate=prefix)
                self.assertEqual(status, 1, output)
                self.assertIn(cause, output)

    def wheel_case(self, name: str) -> tuple[Path, Path, Path, Path]:
        """A fresh wheel-staged prefix under *name*: prefix, environment, site-packages, output root."""
        prefix, environment = _wheel_prefix(self.root / name)
        return prefix, environment, environment.resolve() / "lib/python3.12/site-packages", self.root / name / "out"

    def drop_rows(self, environment: Path, name: str, *prefixes: str) -> None:
        record = _dist_info(environment, name) / "RECORD"
        record.write_bytes(b"".join(line for line in record.read_bytes().splitlines(keepends=True)
                                    if not line.startswith(tuple(prefix.encode() for prefix in prefixes))))

    def test_an_installed_wheel_file_its_record_omits_is_refused(self) -> None:
        unlisted = "wheel libcudf-cu13 installs files its RECORD lists without a digest or not at all: "

        def library_row_removed(prefix, environment, site):
            (prefix / "lib/libcudf.so").write_text("altered libcudf bytes\n")
            self.drop_rows(environment, "libcudf-cu13", "libcudf/lib64/libcudf.so,")

        def direct_header_row_removed(prefix, environment, site):
            (prefix / "include/cudf.hpp").write_text("#define CUDF_ALTERED 1\n")
            self.drop_rows(environment, "libcudf-cu13", "libcudf/include/cudf.hpp,")

        def header_rows_removed_detail_rows_remain(prefix, environment, site):
            (prefix / "include/cudf/version_config.hpp").write_text("#define CUDF_VERSION_MAJOR 27\n")
            self.drop_rows(environment, "libcudf-cu13", "libcudf/include/cudf/version_config.hpp,",
                           "libcudf/include/cudf/types.hpp,")

        def library_row_without_digest(prefix, environment, site):
            (prefix / "lib/libcudf.so").write_text("altered libcudf bytes\n")
            record = _dist_info(environment, "libcudf-cu13") / "RECORD"
            record.write_bytes(re.sub(rb"(?m)^libcudf/lib64/libcudf\.so,[^\r\n]*",
                                      b"libcudf/lib64/libcudf.so,,", record.read_bytes()))

        def include_rows_removed(prefix, environment, site):
            self.drop_rows(environment, "libcudf-cu13", "libcudf/include/")

        def bundled_rows_removed(prefix, environment, site):
            self.drop_rows(environment, "librmm-cu13", "librmm_cu13.libs/")

        for name, plant, cause in (
            ("library row removed", library_row_removed, unlisted + "libcudf/lib64/libcudf.so\n"),
            ("direct header row removed", direct_header_row_removed, unlisted + "libcudf/include/cudf.hpp\n"),
            ("header rows removed, detail rows remain", header_rows_removed_detail_rows_remain,
             unlisted + "libcudf/include/cudf/types.hpp, libcudf/include/cudf/version_config.hpp\n"),
            ("library row without digest", library_row_without_digest,
             unlisted + "libcudf/lib64/libcudf.so\n"),
            ("include rows removed", include_rows_removed,
             "wheel libcudf-cu13 installs libcudf/include under {site}, which no staging rule stages"),
            ("bundled library rows removed", bundled_rows_removed,
             "wheel librmm-cu13 installs librmm_cu13.libs under {site}, which no staging rule stages"),
        ):
            with self.subTest(case=name):
                prefix, environment, site, output = self.wheel_case(name)
                status, text = self.run_tool("--python-environment", str(environment), "--output-root",
                                            str(output), candidate=prefix)
                self.assertEqual(status, 0, text)
                plant(prefix, environment, site)
                status, text = self.run_tool("--python-environment", str(environment), "--output-root",
                                            str(output / "planted"), candidate=prefix)
                self.assertEqual(status, 1, text)
                self.assertIn(cause.format(site=site), text)

        prefix, environment, site, output = self.wheel_case("bytecode")
        _write(site / "libcudf/lib64/__pycache__/load.cpython-312.pyc", "bytecode\n")
        status, text = self.run_tool("--python-environment", str(environment), "--output-root", str(output),
                                    candidate=prefix)
        self.assertEqual(status, 0, text)

    def test_a_wheel_record_that_lists_a_path_twice_is_refused(self) -> None:
        prefix, environment, site, output = self.wheel_case("duplicate")
        record = _dist_info(environment, "libcudf-cu13") / "RECORD"
        record.write_bytes(record.read_bytes() + b"libcudf/lib64/libcudf.so,,\r\n")
        status, text = self.run_tool("--python-environment", str(environment), "--output-root", str(output),
                                    candidate=prefix)
        self.assertEqual(status, 1, text)
        self.assertIn("wheel libcudf-cu13 RECORD lists libcudf/lib64/libcudf.so more than once", text)

    def test_a_staged_package_file_no_wheel_record_lists_is_refused(self) -> None:
        def header_omitted_detail_rows_remain(prefix, environment, site):
            (prefix / "include/cudf/version_config.hpp").write_text("#define CUDF_VERSION_MAJOR 27\n")
            self.drop_rows(environment, "libcudf-cu13", "libcudf/include/cudf/version_config.hpp,",
                           "libcudf/include/cudf/types.hpp,")
            (site / "libcudf/include/cudf/version_config.hpp").unlink()
            (site / "libcudf/include/cudf/types.hpp").unlink()

        for name, plant, unrecorded in (
            ("headers omitted from RECORD and environment, detail rows remain",
             header_omitted_detail_rows_remain, "include/cudf/types.hpp, include/cudf/version_config.hpp"),
            ("extra header", lambda prefix, *_: _write(prefix / "include/cudf/extra.hpp", "#pragma once\n"),
             "include/cudf/extra.hpp"),
            ("extra header in a new directory",
             lambda prefix, *_: _write(prefix / "include/cudf/io/extra.hpp", "#pragma once\n"),
             "include/cudf/io/extra.hpp"),
            ("extra file in a wheel's CMake package",
             lambda prefix, *_: _write(prefix / "lib/cmake/cudf/extra.cmake", "# extra\n"),
             "lib/cmake/cudf/extra.cmake"),
            ("extra file in a wheel's lib directory",
             lambda prefix, *_: _write(prefix / "lib/rapids/cmake/extra.cmake", "# extra\n"),
             "lib/rapids/cmake/extra.cmake"),
        ):
            with self.subTest(case=name):
                prefix, environment, site, output = self.wheel_case(name)
                plant(prefix, environment, site)
                status, text = self.run_tool("--python-environment", str(environment), "--output-root",
                                            str(output), candidate=prefix)
                self.assertEqual(status, 1, text)
                self.assertIn(f"files under wheel-staged directories of {prefix.resolve()} are listed by "
                              f"no wheel RECORD: {unrecorded}\n", text)

        prefix, environment, site, output = self.wheel_case("shared")
        for shared in ("lib/libcudart.so", "include/cuda_runtime.h", "include/cub/cub.cuh",
                       "lib/cmake/CUDAToolkit/CUDAToolkitConfig.cmake", "lib/cmake/README"):
            _write(prefix / shared, "toolkit\n")
        status, text = self.run_tool("--python-environment", str(environment), "--output-root", str(output),
                                    candidate=prefix)
        self.assertEqual(status, 0, text)

    def test_different_wheel_files_staged_to_one_identical_prefix_file_are_admitted(self) -> None:
        prefix, environment, manifest_path = self.wheel_manifest()
        shared = "lib/rapids/cmake/rapids-version.cmake"
        record = json.loads(Path(self.manifest()["sources_and_patches"]["package_record"]["path"])
                            .read_text(encoding="utf-8"))
        digest = hashlib.sha256((prefix / shared).read_bytes()).hexdigest()
        self.assertEqual([item["files"].get(shared) for item in record["wheels"]["distributions"]],
                         [digest, digest])
        self.check_runtime_origins(manifest_path, True)

    def test_a_site_packages_path_two_wheel_records_list_is_refused(self) -> None:
        prefix, environment, site, output = self.wheel_case("cross-listed")
        row = next(line for line in (_dist_info(environment, "libcudf-cu13") / "RECORD").read_bytes()
                   .splitlines(keepends=True) if line.startswith(b"libcudf/include/cudf/types.hpp,"))
        record = _dist_info(environment, "librmm-cu13") / "RECORD"
        record.write_bytes(record.read_bytes() + row)
        status, text = self.run_tool("--python-environment", str(environment), "--output-root", str(output),
                                    candidate=prefix)
        self.assertEqual(status, 1, text)
        self.assertIn("site-packages paths are listed by more than one wheel RECORD: "
                      "libcudf/include/cudf/types.hpp (libcudf-cu13, librmm-cu13)\n", text)

    def test_a_nested_package_layout_is_refused(self) -> None:
        def nested(prefix, environment, site):
            (site / "vendor").mkdir()
            (site / "libcudf").rename(site / "vendor/libcudf")
            record = _dist_info(environment, "libcudf-cu13") / "RECORD"
            record.write_bytes(re.sub(rb"(?m)^libcudf/", b"vendor/libcudf/", record.read_bytes()))

        def nested_without_include_rows(prefix, environment, site):
            nested(prefix, environment, site)
            (prefix / "include/cudf/version_config.hpp").write_text("#define CUDF_VERSION_MAJOR 27\n")
            self.drop_rows(environment, "libcudf-cu13", "vendor/libcudf/include/")

        for name, plant in (("nested", nested), ("nested without include rows", nested_without_include_rows)):
            with self.subTest(case=name):
                prefix, environment, site, output = self.wheel_case(name)
                plant(prefix, environment, site)
                status, text = self.run_tool("--python-environment", str(environment), "--output-root",
                                            str(output), candidate=prefix)
                self.assertEqual(status, 1, text)
                self.assertIn("wheel staging rule vendor/libcudf/", text)
                self.assertIn(" is not <top>/lib64 -> lib, <top>/include -> include or <name>.libs -> lib, "
                              "with <top> one top-level site-packages directory", text)

    def test_a_marker_no_wheel_record_reaches_is_refused(self) -> None:
        prefix, environment, manifest_path = self.wheel_manifest()
        other = prefix.resolve() / "lib/cmake/cccl-other"
        for name in ("cccl-config.cmake", "cccl-config-version.cmake"):
            _write(other / name, (prefix / "lib/rapids/cmake/cccl" / name).read_text())
        status, output = self.run_tool("--python-environment", str(environment), "--cccl-dir", str(other),
                                      "--output-root", str(self.root / "other-cccl"), candidate=prefix)
        self.assertEqual(status, 1, output)
        self.assertIn(f"the wheel RECORDs do not cover runtime markers: {other}/cccl-config.cmake, "
                      f"{other}/cccl-config-version.cmake\n", output)

        manifest_bytes = manifest_path.read_bytes()
        manifest = json.loads(manifest_bytes)
        lock = Path(manifest["dependencies"]["runtime_and_transitive"]["lock"]["path"])
        lock_bytes = lock.read_bytes()
        runtime = json.loads(lock_bytes)
        runtime["cccl"]["package"] = str(other)
        lock.write_text(json.dumps(runtime))
        manifest["dependencies"]["runtime_and_transitive"]["lock"]["sha256"] = (
            hashlib.sha256(lock.read_bytes()).hexdigest())
        manifest["toolchain"]["cmake_cache_values"]["CCCL_DIR"] = str(other)
        manifest_path.write_text(json.dumps(manifest))
        try:
            self.check_runtime_origins(manifest_path, False, cause="runtime wheel proof does not cover its markers")
        finally:
            lock.write_bytes(lock_bytes)
            manifest_path.write_bytes(manifest_bytes)
        self.check_runtime_origins(manifest_path, True)

    def test_wheel_proof_paths_stay_inside_their_roots(self) -> None:
        prefix, environment = _wheel_prefix(self.root)
        linked = self.root / "linked-env"
        (linked / "lib").mkdir(parents=True)
        (linked / "lib/python3.12").symlink_to(environment.resolve() / "lib/python3.12", target_is_directory=True)
        status, output = self.run_tool("--python-environment", str(linked), candidate=prefix)
        self.assertEqual(status, 1, output)
        self.assertIn(f"site-packages {linked.resolve()}/lib/python3.12/site-packages resolves outside "
                      f"the environment", output)

        header = prefix / "include/cudf/types.hpp"
        outside = _write(self.root / "outside/types.hpp", header.read_text())
        header.unlink()
        header.symlink_to(outside)
        status, output = self.run_tool("--python-environment", str(environment), candidate=prefix)
        self.assertEqual(status, 1, output)
        self.assertIn(f"wheel libcudf-cu13 staged file include/cudf/types.hpp resolves outside "
                      f"{prefix.resolve()}", output)
        header.unlink()
        header.write_text(outside.read_text())

        record = _dist_info(environment, "librmm-cu13") / "RECORD"
        record_bytes = record.read_bytes()
        outside_record = self.root / "outside/RECORD"
        outside_record.write_bytes(record_bytes)
        record.unlink()
        record.symlink_to(outside_record)
        status, output = self.run_tool("--python-environment", str(environment), candidate=prefix)
        self.assertEqual(status, 1, output)
        self.assertIn(f"wheel librmm-cu13 RECORD {outside_record.resolve()} resolves outside the environment",
                      output)
        record.unlink()

        record.write_bytes(record_bytes
                           + f"librmm/lib64/../../escape.txt,{_record_digest(b'escape')},6\r\n".encode())
        status, output = self.run_tool("--python-environment", str(environment), candidate=prefix)
        self.assertEqual(status, 1, output)
        self.assertIn("RECORD path librmm/lib64/../../escape.txt is not a canonical path below librmm/lib64",
                      output)
        record.write_bytes(record_bytes)
        status, output = self.run_tool("--python-environment", str(environment), candidate=prefix)
        self.assertEqual(status, 0, output)


if __name__ == "__main__":
    unittest.main()
