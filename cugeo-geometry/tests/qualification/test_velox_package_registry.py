# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real CMake package discovery across the adapter, Arrow, and dependency configures."""

from pathlib import Path
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
HELPER = ROOT / "backends/velox/tools/configure-cudf.sh"
PATCH = ROOT / "backends/velox/patches/velox-arrow-package-registry.patch"
CMAKE = shutil.which("cmake") or "cmake"
PACKAGE = "CuGeoRegistryIsolationProbe"


class VeloxPackageRegistryTests(unittest.TestCase):
    def setUp(self) -> None:
        scratch_root = ROOT.parent / "scratch"
        scratch_root.mkdir(exist_ok=True)
        work = tempfile.TemporaryDirectory(prefix="registry-probe-", dir=scratch_root)
        self.addCleanup(work.cleanup)
        self.work = Path(work.name)
        self.home = self.work / "home"
        registry = self.home / ".cmake/packages" / PACKAGE
        registry.mkdir(parents=True)
        self.foreign = self.work / "foreign"
        self.package(self.foreign)
        (registry / "entry").write_text(str(self.foreign) + "\n")

        self.repo = self.work / "repo"
        tools = self.repo / "backends/velox/tools"
        tools.mkdir(parents=True)
        shutil.copy2(HELPER, tools / HELPER.name)
        venv = self.repo / ".venv/bin"
        venv.mkdir(parents=True)
        (venv / "cmake").symlink_to(CMAKE)
        (venv / "python").symlink_to(sys.executable)
        self.source = self.repo / "backends/velox"
        child = self.source / "child"
        child.mkdir()
        grandchild = self.source / "grandchild"
        grandchild.mkdir()
        self.bundled = child / "bundled"
        self.dependency_bundled = grandchild / "bundled"
        self.package(self.bundled)
        self.package(self.dependency_bundled)
        self.scratch = self.work / "scratch"
        self.scratch.mkdir()
        self.provider_prefix = self.scratch / "deps/usr"
        self.provider = self.provider_prefix / "lib/cmake" / PACKAGE
        self.rapids = self.work / "rapids"
        self.rapids.mkdir()
        self.sdk = self.work / "sdk"
        self.sdk.mkdir()

        (grandchild / "CMakeLists.txt").write_text(f"""\
cmake_minimum_required(VERSION 3.5)
project(dependency_fixture NONE)
find_package({PACKAGE} CONFIG QUIET)
if(NOT {PACKAGE}_FOUND)
  find_package({PACKAGE} CONFIG REQUIRED PATHS "${{CMAKE_CURRENT_SOURCE_DIR}}/bundled" NO_DEFAULT_PATH)
endif()
file(WRITE "${{CMAKE_BINARY_DIR}}/selected.txt" "${{{PACKAGE}_DIR}}")
export(PACKAGE {PACKAGE})
""")
        (child / "CMakeLists.txt").write_text(f"""\
cmake_minimum_required(VERSION 3.5)
project(arrow_fixture NONE)
find_package({PACKAGE} CONFIG QUIET)
if(NOT {PACKAGE}_FOUND)
  find_package({PACKAGE} CONFIG REQUIRED PATHS "${{CMAKE_CURRENT_SOURCE_DIR}}/bundled" NO_DEFAULT_PATH)
endif()
file(WRITE "${{CMAKE_BINARY_DIR}}/selected.txt" "${{{PACKAGE}_DIR}}")
include(ExternalProject)
ExternalProject_Add(dependency_ep
    SOURCE_DIR "${{CMAKE_CURRENT_SOURCE_DIR}}/../grandchild"
    BINARY_DIR "${{CMAKE_BINARY_DIR}}/dependency-build"
    DOWNLOAD_COMMAND "" UPDATE_COMMAND "" PATCH_COMMAND ""
    BUILD_COMMAND "" INSTALL_COMMAND ""
    CMAKE_ARGS
      -DCMAKE_FIND_PACKAGE_NO_PACKAGE_REGISTRY=${{CMAKE_FIND_PACKAGE_NO_PACKAGE_REGISTRY}}
      -DCMAKE_EXPORT_NO_PACKAGE_REGISTRY=${{CMAKE_EXPORT_NO_PACKAGE_REGISTRY}}
      -DCMAKE_PREFIX_PATH=${{CMAKE_PREFIX_PATH}}
      -DCMAKE_POLICY_VERSION_MINIMUM=3.5)
""")

    @staticmethod
    def package(path: Path) -> None:
        path.mkdir(parents=True)
        (path / f"{PACKAGE}Config.cmake").write_text(f"set({PACKAGE}_FOUND TRUE)\n")

    @staticmethod
    def arrow_args() -> list[str]:
        args = re.findall(
            r"^\+\s*(-DCMAKE_(?:FIND_USE_PACKAGE_REGISTRY|FIND_PACKAGE_NO_PACKAGE_REGISTRY|EXPORT_NO_PACKAGE_REGISTRY)=[^\s]+)$",
            PATCH.read_text(), re.MULTILINE)
        if len(args) != 3:
            raise AssertionError("the pinned Arrow patch must pass all three registry controls")
        return args

    def project(self, arrow_args: list[str]) -> None:
        args = "\n    ".join(arrow_args)
        (self.source / "CMakeLists.txt").write_text(f"""\
cmake_minimum_required(VERSION 3.5)
project(velox_fixture NONE)
find_package({PACKAGE} CONFIG QUIET)
file(WRITE "${{CMAKE_BINARY_DIR}}/selected.txt" "${{{PACKAGE}_DIR}}")
export(PACKAGE {PACKAGE})
include(ExternalProject)
ExternalProject_Add(arrow_ep
    SOURCE_DIR "${{CMAKE_CURRENT_SOURCE_DIR}}/child"
    BINARY_DIR "${{CMAKE_BINARY_DIR}}/arrow-build"
    DOWNLOAD_COMMAND "" UPDATE_COMMAND "" PATCH_COMMAND ""
    BUILD_COMMAND "" INSTALL_COMMAND ""
    CMAKE_ARGS
    {args}
    -DCMAKE_PREFIX_PATH=${{CMAKE_PREFIX_PATH}}
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5)
ExternalProject_Add(adapter_dependency_ep
    SOURCE_DIR "${{CMAKE_CURRENT_SOURCE_DIR}}/grandchild"
    BINARY_DIR "${{CMAKE_BINARY_DIR}}/adapter-dependency-build"
    DOWNLOAD_COMMAND "" UPDATE_COMMAND "" PATCH_COMMAND ""
    BUILD_COMMAND "" INSTALL_COMMAND ""
    CMAKE_ARGS
      -DCMAKE_FIND_PACKAGE_NO_PACKAGE_REGISTRY=${{CMAKE_FIND_PACKAGE_NO_PACKAGE_REGISTRY}}
      -DCMAKE_EXPORT_NO_PACKAGE_REGISTRY=${{CMAKE_EXPORT_NO_PACKAGE_REGISTRY}}
      -DCMAKE_PREFIX_PATH=${{CMAKE_PREFIX_PATH}}
      -DCMAKE_POLICY_VERSION_MINIMUM=3.5)
""")

    def environment(self) -> dict[str, str]:
        env = os.environ.copy()
        for key in ("CMAKE_PREFIX_PATH", "CMAKE_FRAMEWORK_PATH", "CMAKE_APPBUNDLE_PATH",
                    f"{PACKAGE}_DIR", f"{PACKAGE}_ROOT", f"{PACKAGE.upper()}_ROOT"):
            env.pop(key, None)
        env["HOME"] = str(self.home)
        return env

    def registry_state(self) -> dict[str, str]:
        root = self.home / ".cmake"
        state = {}
        for path in root.rglob("*"):
            name = str(path.relative_to(root))
            if path.is_symlink():
                state[name] = "link:" + os.readlink(path)
            elif path.is_dir():
                state[name] = "directory"
            else:
                state[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        return state

    def run_cmake(self, build: Path, *, helper: bool) -> dict[str, Path]:
        env = self.environment()
        if helper:
            command = ["bash", str(self.repo / "backends/velox/tools/configure-cudf.sh"),
                       str(self.scratch), str(self.rapids), str(self.sdk), "103"]
            build = self.scratch / "adapter-build"
        else:
            command = [CMAKE, "-S", str(self.source), "-B", str(build), "-G", "Ninja",
                       "-DCMAKE_POLICY_VERSION_MINIMUM=3.5"]
        configured = subprocess.run(command, env=env, capture_output=True, text=True)
        self.assertEqual(configured.returncode, 0, configured.stdout + configured.stderr)
        for directory, target in ((build, "arrow_ep"), (build / "arrow-build", "dependency_ep"),
                                  (build, "adapter_dependency_ep")):
            built = subprocess.run([CMAKE, "--build", str(directory), "--target", target],
                                   env=env, capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
        return {"parent": build / "selected.txt", "arrow": build / "arrow-build/selected.txt",
                "dependency": build / "arrow-build/dependency-build/selected.txt",
                "adapter_dependency": build / "adapter-dependency-build/selected.txt"}

    def test_private_registry_is_ignored_by_parent_and_nested_arrow(self) -> None:
        self.project([])
        control = self.run_cmake(self.work / "control", helper=False)
        for path in control.values():
            self.assertEqual(path.read_text(), str(self.foreign))

        self.project(self.arrow_args())
        original = self.registry_state()
        selected = self.run_cmake(self.work / "unused", helper=True)
        self.assertEqual(selected["parent"].read_text(), f"{PACKAGE}_DIR-NOTFOUND")
        self.assertEqual(selected["arrow"].read_text(), str(self.bundled))
        self.assertEqual(selected["dependency"].read_text(), str(self.dependency_bundled))
        self.assertEqual(selected["adapter_dependency"].read_text(), str(self.dependency_bundled))
        self.assertEqual(self.registry_state(), original)

    def test_declared_provider_remains_available_to_nested_arrow(self) -> None:
        self.package(self.provider)
        self.project(self.arrow_args())
        original = self.registry_state()
        selected = self.run_cmake(self.work / "unused", helper=True)
        for path in selected.values():
            self.assertEqual(path.read_text(), str(self.provider))
        self.assertEqual(self.registry_state(), original)

    def test_nested_configure_without_forwarded_controls_reads_registry(self) -> None:
        self.project([])
        selected = self.run_cmake(self.work / "unused", helper=True)
        self.assertEqual(selected["parent"].read_text(), f"{PACKAGE}_DIR-NOTFOUND")
        self.assertEqual(selected["adapter_dependency"].read_text(), str(self.dependency_bundled))
        self.assertEqual(selected["arrow"].read_text(), str(self.foreign))
        self.assertEqual(selected["dependency"].read_text(), str(self.foreign))


if __name__ == "__main__":
    unittest.main()
