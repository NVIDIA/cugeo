# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier imported link-artifact identity against CMake and ELF metadata, and the cugeo-proj capability
(CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ and the imported cugeo::proj package) in the architecture component and the complete
identity."""

import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest


BACKEND = Path(__file__).resolve().parents[2] / "backends/cudf"


class DependencyArtifactIdentityTests(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory(prefix="cugeo-2055-artifacts-")
        self.addCleanup(self.scratch.cleanup)
        self.root = Path(self.scratch.name)
        self.source = self.root / "source"
        self.source.mkdir()
        shutil.copytree(BACKEND / "cmake", self.source / "cmake")
        self.artifacts = []
        for index in (1, 2):
            artifact = self.root / f"libdriver{index}.so"
            subprocess.run(
                ["cc", "-shared", "-fPIC", "-x", "c", "-",
                 f"-Wl,-soname,libdriver{index}.so", "-o", str(artifact)],
                input=f"int driver(void) {{ return {index}; }}\n", text=True, check=True,
                capture_output=True,
            )
            self.artifacts.append(artifact)
        self.link = self.root / "libdriver.so"
        self.link.symlink_to(self.artifacts[0])
        (self.source / "CMakeLists.txt").write_text('''\
cmake_minimum_required(VERSION 3.28)
project(dependency_artifact_identity C)
include(cmake/IdentityInputs.cmake)
set(CUGEO_GEOMETRY_CUDF_DESCRIPTOR_VALIDATION_ONLY ON)
include("${CMAKE_CURRENT_SOURCE_DIR}/proj.cmake" OPTIONAL)
include(cmake/DependencyIdentity.cmake)
include(cmake/GenerateBuildIdentity.cmake)
add_library(driver SHARED IMPORTED)
include("${CMAKE_CURRENT_SOURCE_DIR}/target.cmake")
_cugeo_geometry_cudf_imported_location(driver CUGEO_GEOMETRY_CUDF_ID_CUDA_DRIVER_REALPATH)
_cugeo_geometry_cudf_artifact("${CUGEO_GEOMETRY_CUDF_ID_CUDA_DRIVER_REALPATH}"
  CUGEO_GEOMETRY_CUDF_ID_CUDA_DRIVER_SHA256 CUGEO_GEOMETRY_CUDF_ID_CUDA_DRIVER_SONAME)
cugeo_geometry_cudf_generate_build_identity()
file(WRITE "${CMAKE_BINARY_DIR}/identity.json"
  "{\\"digest\\":\\"${CUGEO_GEOMETRY_CUDF_BUILD_IDENTITY_SHA256}\\",\\"components\\":[${CUGEO_GEOMETRY_CUDF_BUILD_COMPONENTS_JSON}]}")
file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/selected.txt"
  CONTENT "$<TARGET_LINKER_FILE:driver>\\n")
add_custom_target(identity_product ALL)
''')

    def configure(self, properties, config="Release", build_name="build", extra=()):
        (self.source / "target.cmake").write_text(
            f"set_target_properties(driver PROPERTIES {properties})\n"
        )
        build = self.root / build_name
        self.run_command("cmake", "-G", "Ninja", "-S", str(self.source), "-B", str(build),
                         f"-DCMAKE_BUILD_TYPE={config}", *extra)
        return build

    def fake_proj(self):
        """Two cugeo-proj stand-ins of distinct bytes and one SONAME, and the include tree of the package."""
        libraries = []
        for index in (1, 2):
            library = self.root / f"proj{index}/libcugeo_proj.so"
            library.parent.mkdir()
            subprocess.run(
                ["cc", "-shared", "-fPIC", "-x", "c", "-", "-Wl,-soname,libcugeo_proj.so", "-o", str(library)],
                input=f"int cugeo_proj_stand_in(void) {{ return {index}; }}\n", text=True, check=True,
                capture_output=True,
            )
            libraries.append(library)
        include = self.root / "proj-include/cugeo_proj"
        include.mkdir(parents=True)
        (include / "cugeo_proj.h").write_text("int cugeo_proj_stand_in(void);\n")
        return libraries, include.parent

    def proj_identity(self, build_name, library=None, include=None):
        """Configures the fixture with CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ on and an imported cugeo::proj at
        ``library``, or off with no package when ``library`` is None, and returns the complete digest and the
        architecture component's digest and properties."""
        if library is None:
            (self.source / "proj.cmake").unlink(missing_ok=True)
            extra = ("-DCUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ=OFF",)
        else:
            (self.source / "proj.cmake").write_text(
                "add_library(cugeo::proj SHARED IMPORTED)\n"
                f'set_target_properties(cugeo::proj PROPERTIES IMPORTED_LOCATION "{library}"\n'
                f'  INTERFACE_INCLUDE_DIRECTORIES "{include}")\n'
                "set(cugeo_proj_VERSION 0.1.0)\n"
            )
            extra = ("-DCUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ=ON",)
        build = self.configure(f'IMPORTED_LOCATION "{self.link}"', build_name=build_name, extra=extra)
        identity = json.loads((build / "identity.json").read_text())
        architecture = next(c for c in identity["components"] if c["name"] == "architecture")
        return (identity["digest"], architecture["digest_sha256"],
                {p["key"]: p["value"] for p in architecture["properties"]})

    def run_command(self, *command):
        done = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        return done.stdout

    def read_identity(self, build):
        identity = json.loads((build / "identity.json").read_text())
        runtime = next(c for c in identity["components"] if c["name"] == "cuda-runtime")
        properties = {p["key"]: p["value"] for p in runtime["properties"]}
        return identity["digest"], runtime["digest_sha256"], properties

    def assert_artifact_identity(self, build):
        identity = json.loads((build / "identity.json").read_text())
        vectors = json.loads((BACKEND / "tests/identity-fixtures.json").read_text())
        for actual, expected in zip(identity["components"][6:], vectors["fixtures"][0]["components"][6:], strict=True):
            self.assertEqual(actual["version"], expected["version"])
        selected = Path((build / "selected.txt").read_text().strip())
        if selected.is_file():
            dynamic = self.run_command("readelf", "-d", str(selected))
            soname = re.search(r"\(SONAME\).*\[([^]]+)\]", dynamic).group(1)
            expected = (str(selected.resolve()), soname,
                        hashlib.sha256(selected.read_bytes()).hexdigest())
        else:
            expected = ("unavailable",) * 3
        _, _, properties = self.read_identity(build)
        self.assertEqual(
            tuple(properties[f"cuda_driver_link.{key}"] for key in ("realpath", "soname", "sha256")),
            expected,
        )

    def test_selected_link_artifact_matches_cmake(self):
        first, second = self.artifacts
        for properties, config in (
            (f'IMPORTED_LOCATION "{self.link}"', "Release"),
            (f'IMPORTED_IMPLIB "{self.link}"', "Release"),
            (f'IMPORTED_LOCATION "{first}" IMPORTED_LOCATION_RELEASE "{second}"', "Release"),
            (f'IMPORTED_IMPLIB "{first}" IMPORTED_IMPLIB_RELEASE "{second}"', "Release"),
            (f'IMPORTED_LOCATION_RELEASE "{first}" IMPORTED_LOCATION_DEBUG "{second}"', "Debug"),
            (f'IMPORTED_CONFIGURATIONS RELEASE IMPORTED_IMPLIB_RELEASE "{second}" '
             'MAP_IMPORTED_CONFIG_RELWITHDEBINFO RELEASE', "RelWithDebInfo"),
            (f'IMPORTED_CONFIGURATIONS RELEASE IMPORTED_LOCATION_RELEASE "{second}"', "Debug"),
            (f'IMPORTED_IMPLIB "{self.root / "missing.so"}"', "Release"),
            (f'IMPORTED_LOCATION "{self.root / "missing.so"}"', "Release"),
        ):
            with self.subTest(properties=properties, config=config):
                build = self.configure(properties, config)
                self.assert_artifact_identity(build)

    def test_changed_stub_regenerates_driver_and_complete_identity(self):
        build = self.configure(f'IMPORTED_IMPLIB "{self.link}"')
        self.assert_artifact_identity(build)
        before = self.read_identity(build)
        artifact = self.artifacts[0]
        shutil.copyfile(self.artifacts[1], artifact)
        self.run_command("cmake", "--build", str(build), "--parallel", "2")
        self.assert_artifact_identity(build)
        after = self.read_identity(build)
        self.assertNotEqual(before[0], after[0], "complete identity must track stub bytes")
        self.assertNotEqual(before[1], after[1], "CUDA runtime component must track stub bytes")
        self.assertNotEqual(before[2]["cuda_driver_link.sha256"], after[2]["cuda_driver_link.sha256"])

    def test_cugeo_proj_capability_and_artifact_enter_the_identity(self):
        (first, second), include = self.fake_proj()
        off = self.proj_identity("off")
        on = self.proj_identity("on-first", first, include)
        changed = self.proj_identity("on-second", second, include)
        self.assertEqual(off[2]["option.with_cugeo_proj"], "OFF")
        for key in ("cugeo_proj.version", "cugeo_proj.library.realpath", "cugeo_proj.library.soname",
                    "cugeo_proj.library.sha256", "cugeo_proj.include.tree_sha256"):
            self.assertEqual(off[2][key], "unavailable", key)
        self.assertEqual(off[2]["cugeo_proj.include.file_count"], "0")
        for (_, _, properties), library in ((on, first), (changed, second)):
            self.assertEqual(properties["option.with_cugeo_proj"], "ON")
            self.assertEqual(properties["cugeo_proj.version"], "0.1.0")
            self.assertEqual(properties["cugeo_proj.library.realpath"], str(library.resolve()))
            self.assertEqual(properties["cugeo_proj.library.soname"], "libcugeo_proj.so")
            self.assertEqual(properties["cugeo_proj.library.sha256"],
                             hashlib.sha256(library.read_bytes()).hexdigest())
            self.assertEqual(properties["cugeo_proj.include.file_count"], "1")
        self.assertNotEqual(off[2]["option.with_cugeo_proj"], on[2]["option.with_cugeo_proj"])
        self.assertNotEqual(on[2]["cugeo_proj.library.sha256"], changed[2]["cugeo_proj.library.sha256"])
        self.assertNotEqual(off[0], on[0], "the complete identity must track the cugeo-proj option")
        self.assertNotEqual(on[0], changed[0], "the complete identity must track the cugeo-proj library bytes")
        self.assertNotEqual(off[1], on[1], "the architecture component must track the cugeo-proj option")
        self.assertNotEqual(on[1], changed[1], "the architecture component must track the cugeo-proj library")


if __name__ == "__main__":
    unittest.main()
