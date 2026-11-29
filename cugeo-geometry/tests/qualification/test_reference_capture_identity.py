# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The frozen fixture identity probe, the sentinel schema identities and the applied-patch controls; merge tier."""

import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SDK = ROOT / "backends/cuda"
sys.path.insert(0, str(ROOT / "tools"))


class ReferenceCaptureIdentityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="cugeo-fixture-identity-")
        cls.addClassCleanup(cls.temporary.cleanup)
        root = Path(cls.temporary.name)
        source = root / "source"
        source.mkdir()
        (source / "CMakeLists.txt").write_text(
            'cmake_minimum_required(VERSION 3.28)\nproject(fixture_identity LANGUAGES CXX)\n'
            f'include("{SDK / "tests/classification/FixtureIdentity.cmake"}")\n'
            f'cugeo_geometry_cuda_fixture_identity_target("{SDK}" "${{CMAKE_CURRENT_BINARY_DIR}}/generated")\n'
            f'add_executable(probe "{SDK / "tests/classification/fixture_identity_test.cpp"}")\n'
            'target_link_libraries(probe PRIVATE cugeo_geometry_cuda_fixture_identity)\n'
        )
        for command in (["cmake", "-S", str(source), "-B", str(root / "build"), "-G", "Ninja",
                         "-DCMAKE_CXX_FLAGS=-fsanitize=address,undefined -fno-omit-frame-pointer",
                         "-DCMAKE_EXE_LINKER_FLAGS=-fsanitize=address,undefined"],
                        ["cmake", "--build", str(root / "build"), "-j", "4"]):
            result = subprocess.run(command, capture_output=True, text=True)
            if result.returncode:
                raise AssertionError(result.stdout + result.stderr)
        cls.probe = root / "build/probe"

    def test_sentinel_schema_has_an_independent_byte_stream(self):
        relative = "backends/cudf/tests/run_rust_public_dso_test.py"
        spec = importlib.util.spec_from_file_location("run_rust_public_dso_test", ROOT / relative)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        stream = b"cugeo/evidence-schema\n"
        for path in (relative, "tools/native/source_closure_identity.py"):
            raw = (ROOT / path).read_bytes().replace(b"\r\n", b"\n")
            digest = subprocess.check_output(["sha256sum"], input=raw).decode().split()[0]
            stream += f"file={path}:{digest}\n".encode()
        expected = subprocess.check_output(["sha256sum"], input=stream).decode().split()[0]
        self.assertEqual(module.RECEIPT_SCHEMA, expected)

    def test_public_sentinel_readers_reject_identity_before_payload(self):
        script = ROOT / "backends/cudf/tests/run_rust_public_dso_test.py"
        spec = importlib.util.spec_from_file_location("public_sentinel", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        from native.source_closure_identity import BUILD_METADATA_SCHEMA
        from native.source_inventory import MANIFEST_IDENTITIES, MANIFEST_DEFINITIONS
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            public = root / "public.so"
            public.write_bytes(b"host metadata registration boundary")
            build = root / "build.json"
            digest = "a" * 64
            for identity in (None, "unknown", "0" * 64):
                build.write_text(json.dumps({"schema": identity}))
                with self.assertRaisesRegex(ValueError, "metadata schema identity"):
                    module.logic_registration_inputs(public, digest, build)
                with self.assertRaisesRegex(ValueError, "phase0 schema identity"):
                    module.candidate_provenance({"schema": identity})
            build.write_text(json.dumps({"schema": BUILD_METADATA_SCHEMA, "build_identity_sha256": digest}))
            self.assertEqual(module.logic_registration_inputs(public, digest, build)[2], digest)
            with self.assertRaisesRegex(ValueError, "explicit backend digest"):
                module.logic_registration_inputs(public, "b" * 64, build)
            for kind, field in (("source", "candidate"), ("package", "package_record")):
                provenance = root / (kind + ".json")
                candidate = {"schema": MANIFEST_IDENTITIES["phase0"], "kind": MANIFEST_DEFINITIONS["phase0"]["kind"],
                             "sources_and_patches": {field: {"path": str(provenance)}}}
                for identity in (None, "unknown", "0" * 64):
                    provenance.write_text(json.dumps({"schema": identity}))
                    candidate["sources_and_patches"][field]["sha256"] = hashlib.sha256(provenance.read_bytes()).hexdigest()
                    with self.assertRaisesRegex(ValueError, kind + " schema identity"):
                        module.candidate_provenance(candidate)
                provenance.write_text(json.dumps({"schema": MANIFEST_IDENTITIES[kind], "kind": MANIFEST_DEFINITIONS[kind]["kind"]}))
                candidate["sources_and_patches"][field]["sha256"] = hashlib.sha256(provenance.read_bytes()).hexdigest()
                self.assertEqual(module.candidate_provenance(candidate)[1]["sha256"], hashlib.sha256(provenance.read_bytes()).hexdigest())

    def test_current_patch_index_fixture_preserves_applied_patch_controls(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(["cmake", "-DWORK_DIR=" + directory,
                            "-DREPOSITORY_PATCH_DIRECTORY=" + str(ROOT / "backends/cudf/patches"),
                            "-DVERIFY_MODULE=" + str(ROOT / "backends/cudf/cmake/VerifyNativeDependencies.cmake"),
                            "-DSOURCE_INVENTORY_VERIFIER=" + str(ROOT / "tools/native/source_inventory.py"),
                            "-DPYTHON=" + sys.executable, "-P",
                            str(ROOT / "backends/cudf/tests/installed-client/CheckAppliedPatches.cmake")],
                           capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_native_guard_controls_include_every_frozen_fixture(self):
        result = subprocess.run([str(self.probe)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
