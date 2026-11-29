# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import io
import json
import pathlib
import tarfile
import tempfile
import unittest
import zipfile

from tools import artifact_inventory


class ArtifactInventoryTests(unittest.TestCase):
    def test_aot_dependency_check_rejects_runtime_compilation(self) -> None:
        valid = """
0x0001 (NEEDED) Shared library: [libcuda.so.1]
0x0001 (NEEDED) Shared library: [libcudart.so.13]
"""
        artifact_inventory._validate_cuda_dependencies(valid)
        with self.assertRaisesRegex(ValueError, r"libcudart\.so\.12"):
            artifact_inventory._validate_cuda_dependencies(valid, 12)
        artifact_inventory._validate_cuda_dependencies(valid, 13)
        with self.assertRaisesRegex(ValueError, "compiler dependency"):
            artifact_inventory._validate_cuda_dependencies(
                valid + "0x0001 (NEEDED) Shared library: [libnvrtc.so.13]\n"
            )

    def test_multi_backend_wheel_requires_both_cuda_majors(self) -> None:
        members = {
            "cugeo/proj/libcugeo_proj.so": b"host",
            "cugeo/proj/libcugeo_proj_cuda13.so": b"cuda13",
        }
        with self.assertRaisesRegex(ValueError, "missing CUDA payloads: CUDA 12"):
            artifact_inventory.validate_aot_cuda_wheel(members, "89")

    def test_wheel_requires_both_notices_and_relates_every_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            wheel = pathlib.Path(directory) / "cugeo_proj-0.1.0-py3-none-any.whl"
            with zipfile.ZipFile(wheel, "w") as archive:
                archive.writestr("cugeo/proj/__init__.py", "")
                archive.writestr(
                    "cugeo_proj-0.1.0.dist-info/licenses/LICENSE", "Apache-2.0"
                )
                archive.writestr(
                    "cugeo_proj-0.1.0.dist-info/licenses/NOTICE", "notice"
                )
                archive.writestr(
                    "cugeo_proj-0.1.0.dist-info/licenses/THIRD_PARTY_NOTICES.md",
                    "notices",
                )
            kind, members = artifact_inventory.read_archive(wheel)
            artifact_inventory.validate_distribution(kind, members)
            document = artifact_inventory.create_inventory(wheel, members)

            self.assertEqual(len(document["files"]), len(members))
            contains = [
                item
                for item in document["relationships"]
                if item["relationshipType"] == "CONTAINS"
            ]
            self.assertEqual(len(contains), len(members))
            self.assertFalse(document["packages"][0]["filesAnalyzed"])

            del members["cugeo_proj-0.1.0.dist-info/licenses/THIRD_PARTY_NOTICES.md"]
            with self.assertRaisesRegex(ValueError, "THIRD_PARTY_NOTICES"):
                artifact_inventory.validate_distribution(kind, members)

    def test_sdist_requires_complete_source_build_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            sdist = pathlib.Path(directory) / "cugeo_proj-0.1.0.tar.gz"
            root = pathlib.Path(__file__).resolve().parents[1]
            contract_path = root / "config/cuda-build-contract.json"
            contract_bytes = contract_path.read_bytes()
            contract = json.loads(contract_bytes)
            required = (set(artifact_inventory.SDIST_REQUIRED_FILES)
                        | set(contract["sources"]) | set(contract["common_inputs"]))
            with tarfile.open(sdist, "w:gz") as archive:
                for name in required:
                    if name in ("config/cuda-build-contract.json", "registry/cuda_argument_layouts.json"):
                        data = (root / name).read_bytes()
                    else:
                        data = name.encode()
                    info = tarfile.TarInfo(f"cugeo_proj-0.1.0/{name}")
                    info.size = len(data)
                    archive.addfile(info, io.BytesIO(data))
            kind, members = artifact_inventory.read_archive(sdist)
            artifact_inventory.validate_distribution(kind, members)

            critical_inputs = (
                "kernels/cuda/operations/route.cu",
                "include/cugeo/proj/resolution.h",
                "build.rs",
                "config/cuda-build-contract.json",
                "cugeo/proj/_core.py",
                "include/cugeo/proj/proj.h",
                "include/cugeo/proj/arrow.h",
                "kernels/cuda/common/qualification_telemetry.cuh",
                "kernels/cuda/common/runtime.cuh",
                "kernels/cuda/projections/world.cu",
                "registry/operations.json",
                "src/lib.rs",
                "src/proj/crs.rs",
                "src/ffi/crs.rs",
                "include/cugeo/proj/crs.h",
                "cugeo/proj/crs.py",
                "cugeo/proj/_ffi/crs.py",
                "src/qualification_telemetry.rs",
                "schemas/cuda-build-evidence.schema.json",
            )
            for missing in critical_inputs:
                with self.subTest(missing=missing):
                    incomplete = members.copy()
                    del incomplete[f"cugeo_proj-0.1.0/{missing}"]
                    with self.assertRaisesRegex(
                        ValueError, missing.replace(".", r"\.")
                    ):
                        artifact_inventory.validate_distribution(kind, incomplete)

            for bad_version in (True, 999):
                invalid = members.copy()
                invalid["cugeo_proj-0.1.0/registry/cuda_argument_layouts.json"] = json.dumps(
                    {"argument_layout_version": bad_version}
                ).encode()
                with self.subTest(layout_version=bad_version), self.assertRaises(ValueError):
                    artifact_inventory.validate_distribution(kind, invalid)

    def test_sdist_rejects_invalid_cuda_contract(self) -> None:
        root = pathlib.Path(__file__).resolve().parents[1]
        contract = json.loads((root / "config/cuda-build-contract.json").read_bytes())
        invalid = [
            None,
            {},
            {**contract, "schema": "invalid"},
            {**contract, "sources": []},
            {**contract, "sources": "kernels/cuda/utm.cu"},
            {**contract, "sources": ["../outside.cu"]},
            {**contract, "common_inputs": ["/absolute.h"]},
            {**contract, "common_inputs": ["kernels//header.h"]},
            {**contract, "argument_layout": {"path": "../layout.json", "version": 3}},
            {**contract, "argument_layout": {"path": "registry/cuda_argument_layouts.json", "version": True}},
        ]
        for record in invalid:
            with self.subTest(record=record), self.assertRaises(ValueError):
                artifact_inventory.source_build_inputs(json.dumps(record).encode())


if __name__ == "__main__":
    unittest.main()
