# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ast
import glob
import json
import pathlib
import re
import tomllib
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]


class PythonPackagingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())

    def test_cuda_extras_are_major_specific(self) -> None:
        extras = self.pyproject["project"]["optional-dependencies"]
        self.assertNotIn("cuda", extras)
        self.assertEqual(extras["cu12"], ["cupy-cuda12x>=14.0.1,<15"])
        self.assertEqual(extras["cu13"], ["cupy-cuda13x>=14.0.1,<15"])

    def test_cuda_extras_are_declared_conflicting_for_uv(self) -> None:
        conflicts = self.pyproject["tool"]["uv"]["conflicts"]
        normalized = {
            frozenset(item["extra"] for item in conflict) for conflict in conflicts
        }
        self.assertIn(frozenset(("cu12", "cu13")), normalized)

    def test_uv_cache_tracks_native_build_selection(self) -> None:
        keys = self.pyproject["tool"]["uv"]["cache-keys"]
        environment = {key["env"] for key in keys if "env" in key}
        contract = json.loads((ROOT / "config/cuda-build-contract.json").read_text())
        required = {
            "CUGEO_PROJ_BUILD_CUDA", "CUGEO_PROJ_CUDA_MAJOR",
            "CUGEO_PROJ_PREBUILT_LIBRARY", "CUGEO_PROJ_PREBUILT_CUDA12_LIBRARY",
            "CUGEO_PROJ_PREBUILT_CUDA13_LIBRARY", "CARGO", "RUSTC", "RUSTFLAGS",
            "CC", "PROJ_LIB_DIR", "PROJ_LIB_NAME", "TIFF_LIB_DIR",
            contract["compiler"]["environment_override"],
            *contract["compiler"]["toolkit_environment_roots"],
            contract["architectures"]["environment_override"],
        }
        setup = ast.parse((ROOT / "setup.py").read_text())
        required.update(
            node.args[0].value for node in ast.walk(setup)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and ast.unparse(node.func) == "os.environ.get"
            and node.args and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
            and node.args[0].value not in {"CARGO_TARGET_DIR", "CUGEO_PROJ_CARGO_OFFLINE"}
        )
        required.update(re.findall(
            r"rerun-if-env-changed=([A-Z][A-Z_0-9]+)",
            (ROOT / "build.rs").read_text(),
        ))
        self.assertFalse(required - environment, required - environment)

    def test_uv_cache_tracks_wheel_sources(self) -> None:
        keys = self.pyproject["tool"]["uv"]["cache-keys"]
        tracked = {
            pathlib.Path(path).relative_to(ROOT)
            for key in keys if "file" in key
            for path in glob.glob(str(ROOT / key["file"]), recursive=True)
            if pathlib.Path(path).is_file()
        }
        required = {pathlib.Path(name) for name in (
            "pyproject.toml", "setup.py", "MANIFEST.in", "Cargo.toml", "Cargo.lock",
            "build.rs", "rust-toolchain.toml", "README.md", "LICENSE", "NOTICE",
            "THIRD_PARTY_NOTICES.md",
        )}
        roots = {"src", "kernels", "include", "registry", "config", "cugeo/proj", "tools/cugeo_proj_dev"}
        found = set()
        for line in (ROOT / "MANIFEST.in").read_text().splitlines():
            parts = line.split()
            if len(parts) < 3 or parts[0] != "recursive-include" or parts[1] not in roots:
                continue
            found.add(parts[1])
            directory = ROOT / parts[1]
            files = {
                path.relative_to(ROOT) for pattern in parts[2:]
                for path in directory.rglob(pattern) if path.is_file()
            }
            self.assertTrue(files, parts[1])
            required.update(files)
        self.assertEqual(found, roots)
        self.assertFalse(required - tracked, sorted(required - tracked))

    def test_base_install_has_no_cuda_or_usd_python_dependency(self) -> None:
        dependencies = self.pyproject["project"]["dependencies"]
        lowered = "\n".join(dependencies).lower()
        self.assertNotIn("cuda", lowered)
        self.assertNotIn("cupy", lowered)
        self.assertNotIn("usd", lowered)
        self.assertNotIn("pxr", lowered)

    def test_build_metadata_uses_modern_setuptools_and_pep639_license(self) -> None:
        self.assertEqual(
            self.pyproject["build-system"]["requires"], ["setuptools>=77"]
        )
        project = self.pyproject["project"]
        self.assertEqual(project["license"], "Apache-2.0")
        self.assertEqual(
            project["license-files"], ["LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md"]
        )
        self.assertNotIn("license-files", self.pyproject["tool"]["setuptools"])

    def test_uv_lock_contains_both_extra_resolutions(self) -> None:
        lock = (ROOT / "uv.lock").read_text()
        self.assertIn('name = "cupy-cuda12x"', lock)
        self.assertIn('name = "cupy-cuda13x"', lock)
        self.assertIn("extra == 'cu12'", lock)
        self.assertIn("extra == 'cu13'", lock)

    def test_wheel_declares_host_and_internal_cuda_payloads(self) -> None:
        package_data = self.pyproject["tool"]["setuptools"]["package-data"]["cugeo.proj"]
        self.assertEqual(
            package_data,
            [
                "libcugeo_proj.so",
                "libcugeo_proj_cuda12.so",
                "libcugeo_proj_cuda13.so",
            ],
        )


if __name__ == "__main__":
    unittest.main()
