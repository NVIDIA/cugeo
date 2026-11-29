# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import pathlib
import unittest

import jsonschema


ROOT = pathlib.Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT / "integrations/usd/adapter-cuda-manifest.json"
SCHEMA_PATH = ROOT / "integrations/usd/adapter-cuda-manifest-schema.json"


class TestUsdAdapterCudaManifest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads(MANIFEST_PATH.read_text())
        cls.schema = json.loads(SCHEMA_PATH.read_text())
        jsonschema.Draft202012Validator.check_schema(cls.schema)
        cls.validator = jsonschema.Draft202012Validator(
            cls.schema,
            format_checker=jsonschema.Draft202012Validator.FORMAT_CHECKER,
        )

    def test_manifest_is_source_only(self):
        self.validator.validate(self.manifest)
        self.assertEqual(
            "cugeo.proj.usd.adapter-cuda-source-manifest.v2",
            self.manifest["schema"],
        )
        self.assertEqual("source-only", self.manifest["status"])
        self.assertNotIn("qualification", self.manifest)
        self.assertNotIn("inspection", self.manifest)

    def test_recorded_source_digests_match_worktree(self):
        recorded_paths = set()
        for source in self.manifest["source_state"]["sources"]:
            path = ROOT / source["path"]
            self.assertTrue(path.is_file(), source["path"])
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(source["sha256"], digest, source["path"])
            recorded_paths.add(source["path"])

        expected = {
            *(
                path.relative_to(ROOT).as_posix()
                for pattern in ("*.cpp", "*.cu", "*.h")
                for path in (ROOT / "integrations/usd/src").rglob(pattern)
            ),
            *(
                path.relative_to(ROOT).as_posix()
                for path in (ROOT / "integrations/usd/include").rglob("*.h")
            ),
            *(
                path.relative_to(ROOT).as_posix()
                for path in (ROOT / "integrations/usd").glob("*.json")
                if path.name != "adapter-cuda-manifest.json"
            ),
            *(
                path.relative_to(ROOT).as_posix()
                for path in (ROOT / "integrations/usd/cmake").glob("*.cmake")
            ),
            *(
                path.relative_to(ROOT).as_posix()
                for path in (ROOT / "integrations/usd/cmake").glob("*.cmake.in")
            ),
            "config/cuda-build-contract.json",
            "integrations/usd/CMakeLists.txt",
            "integrations/usd/VERSION",
            "integrations/usd/dependency-lock.json",
        }
        self.assertEqual(expected, recorded_paths)

    def test_build_contract_binds_canonical_contract(self):
        binding = self.manifest["build_contract"]
        contract_path = ROOT / binding["path"]
        self.assertEqual(
            binding["sha256"],
            hashlib.sha256(contract_path.read_bytes()).hexdigest(),
        )
        contract = json.loads(contract_path.read_text())
        expected = [
            *(f"{value.removeprefix('sm_')}-real" for value in contract["architectures"]["default_sass"]),
            *(f"{value.removeprefix('compute_')}-virtual" for value in contract["architectures"]["default_ptx"]),
        ]
        self.assertEqual(expected, binding["cmake_cuda_architectures"])


if __name__ == "__main__":
    unittest.main()
