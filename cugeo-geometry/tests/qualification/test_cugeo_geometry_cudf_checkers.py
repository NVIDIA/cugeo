# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Negative controls of the cugeo-geometry-cudf source checkers that ctest runs (backends/cudf/tests/check_*.py).

Each checker passes on a copy of the files it reads and fails, with a status other than the skip code 77, when
one planted violation is added to that copy.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
CUGEO_GEOMETRY_CUDF = ROOT / "backends/cudf"
CHECKERS = CUGEO_GEOMETRY_CUDF / "tests"
SKIP = 77
ABSENT_COMMIT = "0" * 40
# Configure selections a build's cache holds beyond the toolchain: a dependency package, the source archives,
# a link library, the CUDA architectures and options. A replay of that configure passes each one on.
SELECTIONS = {"kvikio_DIR:UNINITIALIZED": "/selected/kvikio", "CUGEO_GEOMETRY_CUDF_SOURCE_ARCHIVE_DIR:PATH": "/selected/archives",
              "CMAKE_CXX_STANDARD_LIBRARIES:STRING": "-lcurl", "CMAKE_CUDA_ARCHITECTURES:STRING": "103",
              "CUGEO_GEOMETRY_CUDF_BUILD_PROBES:BOOL": "OFF"}
SELECTED = ("missing = [a for a in " + repr([f"-D{k.split(':')[0]}={v}" for k, v in SELECTIONS.items()]) +
            " if a not in sys.argv]\n"
            "if missing:\n"
            "    print('CMake Error: Could not find a package configuration file provided by \"kvikio\"', missing)\n"
            "    sys.exit(1)\n")


def with_selections(cache: Path) -> None:
    cache.write_text(cache.read_text() + "".join(f"{key}={value}\n" for key, value in SELECTIONS.items()))


def commit_all(checkout: Path, message: str) -> str:
    git = ["git", "-C", str(checkout), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    if not (checkout / ".git").exists():
        subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", message], check=True)
    return subprocess.run([*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()


def run(checker: str, *arguments: object) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(CHECKERS / checker), *map(str, arguments)],
                          capture_output=True, text=True, timeout=120)


class CheckerCase(unittest.TestCase):
    FILES: tuple[str, ...] = ()

    def setUp(self) -> None:
        self.work = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.work)
        self.root = self.work / "cugeo-geometry-cudf"
        for relative in self.FILES:
            (self.root / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(CUGEO_GEOMETRY_CUDF / relative, self.root / relative)

    def append(self, relative: str, text: str) -> None:
        with (self.root / relative).open("a", encoding="utf-8") as handle:
            handle.write("\n" + text + "\n")

    def replace(self, relative: str, old: str, new: str) -> None:
        path = self.root / relative
        content = path.read_text(encoding="utf-8")
        self.assertIn(old, content)
        path.write_text(content.replace(old, new, 1), encoding="utf-8")

    def assertRejected(self, done: subprocess.CompletedProcess, expected: str) -> None:
        self.assertNotIn(done.returncode, (0, SKIP), done.stdout + done.stderr)
        self.assertIn(expected, done.stdout + done.stderr)


class HashJoinPolicyTests(CheckerCase):
    def test_the_tree_passes(self) -> None:
        self.assertEqual(run("check_hash_join_policy.py", CUGEO_GEOMETRY_CUDF).returncode, 0)

    def test_a_hash_join_size_outside_cudf_compat_fails(self) -> None:
        (self.root / "src").mkdir(parents=True)
        (self.root / "src/planted.cpp").write_text("auto n = join->inner_join_size(probe, stream);\n")
        self.assertRejected(run("check_hash_join_policy.py", self.root), "src/planted.cpp:1")


class TableMaterializationPolicyTests(CheckerCase):
    FILES = ("src/native_table_state.cpp", "src/table_materialization_ops.cpp", "src/table_validity.cu",
             "src/native_result_state.cpp")

    def test_the_tree_passes(self) -> None:
        self.assertEqual(run("check_table_materialization_policy.py", self.root).returncode, 0)

    def test_the_process_wide_resource_fails(self) -> None:
        self.append("src/table_validity.cu", "auto* mr = rmm::mr::get_current_device_resource();")
        self.assertRejected(run("check_table_materialization_policy.py", self.root), "get_current_device_resource")

    def test_a_default_device_buffer_fails(self) -> None:
        self.append("src/native_result_state.cpp", "rmm::device_buffer{}")
        self.assertRejected(run("check_table_materialization_policy.py", self.root), "default device_buffer")


GATHER_HEADER = """
std::unique_ptr<table> gather(table_view const& source_table, column_view const& gather_map,
                              out_of_bounds_policy bounds_policy, negative_index_policy neg_indices,
                              cuda::stream_ref stream, cudf::memory_resources resources);
"""


class CheckedGatherPolicyTests(CheckerCase):
    FILES = ("src/checked_gather.cpp", "src/checked_gather_native.cpp", "src/checked_gather.cu",
             "src/native_runtime.cpp", "src/stage_plan/stage_knn_group_bound_fast.cpp", "src/cudf_compat.hpp")

    def setUp(self) -> None:
        super().setUp()
        self.checkout = self.work / "cudf"
        (self.checkout / "cpp/include/cudf").mkdir(parents=True)
        (self.checkout / "cpp/include/cudf/copying.hpp").write_text(GATHER_HEADER)
        self.commit = commit_all(self.checkout, "pinned")

    def check(self, commit: str | None = None) -> subprocess.CompletedProcess:
        return run("check_checked_gather_policy.py", self.root, self.checkout, commit or self.commit)

    def test_the_tree_and_a_checkout_with_the_seam_pass(self) -> None:
        done = self.check()
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    def test_a_nullifying_gather_fails_before_the_checkout_is_read(self) -> None:
        self.append("src/checked_gather.cu", "auto policy = cudf::out_of_bounds_policy::NULLIFY;")
        shutil.rmtree(self.checkout)
        self.assertRejected(self.check(), "out_of_bounds_policy::NULLIFY")

    def test_the_runtime_calling_the_private_gather_fails(self) -> None:
        self.append("src/native_runtime.cpp", "execute_checked_gather(request);")
        self.assertRejected(self.check(), "bypasses its stage wrapper")

    def test_a_pinned_commit_without_the_seam_fails(self) -> None:
        (self.checkout / "cpp/include/cudf/copying.hpp").write_text("// gather removed\n")
        self.assertRejected(self.check(commit_all(self.checkout, "seam removed")),
                            "gather negative-policy/stream/resource seam")

    def test_a_checkout_moved_past_the_pinned_commit_still_reads_the_pinned_commit(self) -> None:
        (self.checkout / "cpp/include/cudf/copying.hpp").write_text("// gather removed\n")
        commit_all(self.checkout, "seam removed")
        (self.checkout / "cpp/include/cudf/copying.hpp").unlink()
        done = self.check()
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    def test_a_pinned_commit_missing_from_the_checkout_fails(self) -> None:
        self.assertRejected(self.check(ABSENT_COMMIT), f"pinned cuDF commit {ABSENT_COMMIT}")


class ForwardPortContractTests(unittest.TestCase):
    COLUMN = ("column_view(data_type type, size_type size, void const* data,\n"
              "            bitmask_type const* null_mask, size_type null_count, size_type offset = 0);\n")
    TABLE = "table_view_base(std::vector<ColumnView> const& cols, size_type num_rows);\n"

    def setUp(self) -> None:
        self.checkout = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.checkout)
        include = self.checkout / "cpp/include/cudf"
        for directory in ("column", "table", "utilities"):
            (include / directory).mkdir(parents=True)
        (self.checkout / "VERSION").write_text("26.12.00\n")
        (include / "column/column_view.hpp").write_text(self.COLUMN)
        (include / "table/table_view.hpp").write_text(self.TABLE)
        (include / "utilities/default_stream.hpp").write_text("cuda::stream_ref get_default_stream();\n")
        self.commit = commit_all(self.checkout, "pinned")

    def check(self, commit: str | None = None) -> subprocess.CompletedProcess:
        return run("check_cudf_forward_port_contract.py", self.checkout, commit or self.commit)

    def test_a_checkout_with_every_seam_passes(self) -> None:
        done = self.check()
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    def test_a_column_view_without_the_null_count_seam_fails(self) -> None:
        (self.checkout / "cpp/include/cudf/column/column_view.hpp").write_text(
            "column_view(data_type type, size_type size, void const* data);\n")
        self.assertRejected(self.check(commit_all(self.checkout, "seam removed")), "null-count/offset seam")

    def test_another_cudf_series_fails(self) -> None:
        (self.checkout / "VERSION").write_text("26.08.00\n")
        self.assertRejected(self.check(commit_all(self.checkout, "26.08")), "expected cuDF 26.12")

    def test_a_checkout_moved_past_the_pinned_commit_still_reads_the_pinned_commit(self) -> None:
        (self.checkout / "VERSION").write_text("26.14.00\n")
        commit_all(self.checkout, "next series")
        (self.checkout / "cpp/include/cudf/table/table_view.hpp").unlink()
        done = self.check()
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    def test_a_pinned_commit_missing_from_the_checkout_fails(self) -> None:
        self.assertRejected(self.check(ABSENT_COMMIT), f"pinned cuDF commit {ABSENT_COMMIT}")

    def test_a_replace_ref_does_not_substitute_another_commits_files(self) -> None:
        (self.checkout / "cpp/include/cudf/column/column_view.hpp").write_text(
            "column_view(data_type type, size_type size, void const* data);\n")
        pinned = commit_all(self.checkout, "seam removed")
        subprocess.run(["git", "-C", str(self.checkout), "replace", pinned, self.commit], check=True)
        self.assertRejected(self.check(pinned), "null-count/offset seam")

    def test_a_partial_clone_fails_on_a_missing_blob_or_commit_without_fetching(self) -> None:
        subprocess.run(["git", "-C", str(self.checkout), "config", "uploadpack.allowFilter", "true"], check=True)
        subprocess.run(["git", "-C", str(self.checkout), "config", "uploadpack.allowAnySHA1InWant", "true"],
                       check=True)
        clone = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, clone)
        subprocess.run(["git", "clone", "-q", "--filter=blob:none", "--no-checkout", self.checkout.as_uri(),
                        str(clone / "cudf")], check=True)
        (self.checkout / "LATER").write_text("later\n")
        later = commit_all(self.checkout, "after the clone")
        objects = clone / "cudf/.git/objects"
        before = sorted(path.relative_to(objects) for path in objects.rglob("*"))
        self.assertRejected(run("check_cudf_forward_port_contract.py", clone / "cudf", self.commit),
                            "VERSION is not a file at cuDF")
        self.assertRejected(run("check_cudf_forward_port_contract.py", clone / "cudf", later),
                            f"pinned cuDF commit {later}")
        self.assertEqual(sorted(path.relative_to(objects) for path in objects.rglob("*")), before)

    assertRejected = CheckerCase.assertRejected


class PrebuiltProvenanceConfigureTests(unittest.TestCase):
    """check_prebuilt_provenance_configure.py passes only when configure refuses every changed package record
    for that change's cause. The configure it reruns is a stand-in that accepts, refuses with every expected
    cause, or refuses for another reason; the real configure runs in cugeo_geometry_cudf_prebuilt_provenance_configure
    on prebuilt-package trees. A source-built candidate skips (77), as that entry does on such a tree."""

    REFUSAL = ("runtime source origins rejected: runtime CCCL package provenance differs; does not name "
               "bin/nvcc, which configure resolved; does not name libcudart.so, which configure resolved; "
               "does not name cuda_runtime.h, which configure resolved; lists package librmm more than once; "
               "names no lock")

    def setUp(self) -> None:
        self.work = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.work)
        record = {
            "provenance": {
                "cccl": {"files": {"lib/rapids/cmake/cccl/cccl-config.cmake": "1" * 64}},
                "cuda": {"files": {"bin/nvcc": "2" * 64, "lib/libcudart.so.13": "3" * 64,
                                   "include/cuda_runtime.h": "4" * 64}},
            },
            "packages": [{"name": "librmm", "build": "h0", "sha256": "5" * 64, "files": {}}],
            "lock": {"path": "env.lock", "sha256": "6" * 64},
        }
        record_path = self.work / "record.json"
        record_path.write_text(json.dumps(record))
        self.manifest = {"candidate_origin": "prebuilt-package", "candidate": {},
                         "sources_and_patches": {"package_record": {"path": str(record_path)}}}
        manifest_path = self.work / "manifest.json"
        self.manifest_path = manifest_path
        manifest_path.write_text(json.dumps(self.manifest))
        self.cache = self.work / "CMakeCache.txt"
        self.cache.write_text(f"CUGEO_GEOMETRY_CUDF_PHASE0_CANDIDATE_MANIFEST:FILEPATH={manifest_path}\n"
                              "CMAKE_GENERATOR:INTERNAL=Ninja\nCUGEO_GEOMETRY_CUDF_STOCK_CUDF:BOOL=ON\n")

    def check(self, exit_status: int, output: str, body: str | None = None) -> subprocess.CompletedProcess:
        cmake = self.work / "cmake"
        cmake.write_text(f"#!{sys.executable}\nimport sys\n" +
                         (body if body is not None else f"print({output!r})\nsys.exit({exit_status})\n"))
        cmake.chmod(0o755)
        return run("check_prebuilt_provenance_configure.py", "--cache", self.cache, "--source", CUGEO_GEOMETRY_CUDF,
                   "--work-dir", self.work / "cases", "--cmake", cmake)

    def test_a_configure_that_refuses_each_change_for_its_cause_passes(self) -> None:
        done = self.check(1, self.REFUSAL)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    def test_explicit_cuda_host_compiler_overrides_ambient_selection(self) -> None:
        self.cache.write_text(self.cache.read_text() + "CMAKE_CUDA_HOST_COMPILER:FILEPATH=/selected/compiler\n")
        body = ("import os\n"
                "if 'CUDAHOSTCXX' in os.environ or '-DCMAKE_CUDA_HOST_COMPILER=/selected/compiler' not in sys.argv:\n"
                "    print('CMake Error: CUDA host compiler differs from the original build')\n"
                "    sys.exit(1)\n"
                f"print({self.REFUSAL!r})\n"
                "sys.exit(1)\n")
        with mock.patch.dict(os.environ, {"CUDAHOSTCXX": "/ambient/compiler"}):
            done = self.check(1, "", body)
            self.assertEqual(os.environ["CUDAHOSTCXX"], "/ambient/compiler")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    def test_without_explicit_cuda_host_compiler_preserves_ambient_selection(self) -> None:
        body = ("import os\n"
                "if os.environ.get('CUDAHOSTCXX') != '/ambient/compiler':\n"
                "    print('CMake Error: ambient CUDA host compiler missing')\n"
                "    sys.exit(1)\n"
                f"print({self.REFUSAL!r})\n"
                "sys.exit(1)\n")
        with mock.patch.dict(os.environ, {"CUDAHOSTCXX": "/ambient/compiler"}):
            done = self.check(1, "", body)
            self.assertEqual(os.environ["CUDAHOSTCXX"], "/ambient/compiler")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    def test_every_configure_selection_of_the_build_is_replayed(self) -> None:
        with_selections(self.cache)
        done = self.check(0, "", SELECTED + f"print({self.REFUSAL!r})\nsys.exit(1)\n")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    def test_a_configure_that_accepts_a_changed_record_fails(self) -> None:
        self.assertRejected(self.check(0, ""), "configure accepted the changed record")

    def test_a_configure_that_refuses_for_another_reason_fails(self) -> None:
        self.assertRejected(self.check(1, "CMake Error: the compiler is missing"), "refused for another reason")

    def test_a_source_built_candidate_skips_without_running_configure(self) -> None:
        del self.manifest["candidate_origin"]
        self.manifest_path.write_text(json.dumps(self.manifest))
        done = self.check(0, "")
        self.assertEqual(done.returncode, SKIP, done.stdout + done.stderr)
        self.assertTrue(done.stdout.startswith("SKIP "), done.stdout)

    def test_a_record_without_packages_skips_without_running_configure(self) -> None:
        record_path = Path(self.manifest["sources_and_patches"]["package_record"]["path"])
        record = json.loads(record_path.read_text())
        record["packages"] = []
        record_path.write_text(json.dumps(record))
        done = self.check(0, "")
        self.assertEqual(done.returncode, SKIP, done.stdout + done.stderr)
        self.assertTrue(done.stdout.startswith("SKIP "), done.stdout)

    assertRejected = CheckerCase.assertRejected


class AppliedPatchesConfigureTests(unittest.TestCase):
    """The configure stand-in reads its manifest; cugeo_geometry_cudf_applied_patches_configure runs the real configure."""

    VERIFYING = """
manifest = next(a.split("=", 1)[1] for a in sys.argv if a.startswith("-DCUGEO_GEOMETRY_CUDF_PHASE0_CANDIDATE_MANIFEST="))
record = json.load(open(manifest))["sources_and_patches"]["applied_patches"][-1]
if record["id"] != "fixture_patch":
    print("candidate patch verification failed: Phase-0 applied patches name patch IDs that the patch set of x does not hold: " + record["id"] + "; rebuild the dependency closure from the current patch set")
    sys.exit(1)
if record["sha256"] != "1" * 64:
    print("candidate patch verification failed: patch fixture_patch digest " + record["sha256"] + " differs from x")
    sys.exit(1)
print("-- cugeo-geometry-cudf: applied patch fixture_patch: x")
"""

    def setUp(self) -> None:
        self.work = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.work)
        self.manifest = {"sources_and_patches": {"applied_patches": [
            {"id": "fixture_patch", "order": 1, "path": "/absent/fixture.patch", "sha256": "1" * 64}]}}
        self.manifest_path = self.work / "manifest.json"
        self.manifest_path.write_text(json.dumps(self.manifest))
        self.cache = self.work / "CMakeCache.txt"
        self.cache.write_text(f"CUGEO_GEOMETRY_CUDF_PHASE0_CANDIDATE_MANIFEST:FILEPATH={self.manifest_path}\n"
                              "CMAKE_GENERATOR:INTERNAL=Ninja\n")

    def check(self, body: str) -> subprocess.CompletedProcess:
        cmake = self.work / "cmake"
        cmake.write_text(f"#!{sys.executable}\nimport json, sys\n{body}\n")
        cmake.chmod(0o755)
        return run("check_applied_patches_configure.py", "--cache", self.cache, "--source", CUGEO_GEOMETRY_CUDF,
                   "--work-dir", self.work / "cases", "--cmake", cmake)

    def test_a_configure_that_verifies_applied_patches_passes(self) -> None:
        done = self.check(self.VERIFYING)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    def test_explicit_cuda_host_compiler_overrides_ambient_selection(self) -> None:
        self.cache.write_text(self.cache.read_text() + "CMAKE_CUDA_HOST_COMPILER:FILEPATH=/selected/compiler\n")
        body = ("import os\n"
                "if 'CUDAHOSTCXX' in os.environ or '-DCMAKE_CUDA_HOST_COMPILER=/selected/compiler' not in sys.argv:\n"
                "    print('CMake Error: CUDA host compiler differs from the original build')\n"
                "    sys.exit(1)\n"
                "if os.environ.get('CUGEO_REPLAY_SENTINEL') != 'retained':\n"
                "    print('CMake Error: caller environment was lost')\n"
                "    sys.exit(1)\n" + self.VERIFYING)
        with mock.patch.dict(os.environ, {"CUDAHOSTCXX": "/ambient/compiler", "CUGEO_REPLAY_SENTINEL": "retained"}):
            done = self.check(body)
            self.assertEqual(os.environ["CUDAHOSTCXX"], "/ambient/compiler")
            self.assertEqual(os.environ["CUGEO_REPLAY_SENTINEL"], "retained")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        for name in ("unchanged", "unknown ID", "digest mismatch"):
            self.assertIn(f"[{name}] ok", done.stdout)

    def test_without_explicit_cuda_host_compiler_preserves_ambient_selection(self) -> None:
        body = ("import os\n"
                "if os.environ.get('CUDAHOSTCXX') != '/ambient/compiler':\n"
                "    print('CMake Error: ambient CUDA host compiler missing')\n"
                "    sys.exit(1)\n" + self.VERIFYING)
        with mock.patch.dict(os.environ, {"CUDAHOSTCXX": "/ambient/compiler"}):
            done = self.check(body)
            self.assertEqual(os.environ["CUDAHOSTCXX"], "/ambient/compiler")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    def test_every_configure_selection_of_the_build_is_replayed(self) -> None:
        with_selections(self.cache)
        done = self.check(SELECTED + self.VERIFYING)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        for name in ("unchanged", "unknown ID", "digest mismatch"):
            self.assertIn(f"[{name}] ok", done.stdout)

    def test_a_configure_that_skips_patch_verification_fails(self) -> None:
        self.assertRejected(self.check('print("-- cugeo-geometry-cudf: applied patch x")'),
                            "configure accepted the changed manifest")

    def test_a_configure_that_refuses_for_another_reason_fails(self) -> None:
        self.assertRejected(self.check('print("CMake Error: the compiler is missing"); sys.exit(1)'),
                            "refused for another reason")

    def test_a_configure_that_refuses_the_unchanged_manifest_fails(self) -> None:
        self.assertRejected(self.check('print("CMake Error"); sys.exit(1)'), "[unchanged] configure failed")

    def test_a_candidate_without_applied_patches_skips_without_running_configure(self) -> None:
        self.manifest["sources_and_patches"]["applied_patches"] = []
        self.manifest_path.write_text(json.dumps(self.manifest))
        done = self.check("sys.exit(1)")
        self.assertEqual(done.returncode, SKIP, done.stdout + done.stderr)
        self.assertTrue(done.stdout.startswith("SKIP "), done.stdout)

    def test_a_malformed_applied_patches_value_fails_without_skipping(self) -> None:
        for value in (None, {}, "", False, 0, {"kind": "velox-cudf", "patches": []},
                      {"kind": "velox-cudf", "patches": None}):
            with self.subTest(value=value):
                self.manifest["sources_and_patches"]["applied_patches"] = value
                self.manifest_path.write_text(json.dumps(self.manifest))
                self.assertRejected(self.check("sys.exit(1)"), "unknown profile")

    def test_real_native_candidate_replay_accepts_both_profiles_and_intended_negatives(self) -> None:
        from tests.qualification.test_prepare_native_dev_manifest import PrepareNativeDevManifestTests
        builder = PrepareNativeDevManifestTests()
        named, authority, _, _ = builder.velox_fixture(self.work / "inputs")
        arguments = builder.generator_arguments[1:].copy()
        for flag in ("--velox-manifest", "--cudf-identity"):
            offset = arguments.index(flag)
            del arguments[offset:offset + 2]
        closure = self.work / "id-profile"
        arguments[arguments.index("--closure-root") + 1] = str(closure)
        arguments.extend(("--patch", f"fixture_patch={builder.patch_directory / 'change.patch'}",
                          "--patch-dir", str(builder.patch_directory)))
        generated = subprocess.run([sys.executable,
            str(CUGEO_GEOMETRY_CUDF / "tools/generate_phase0_manifest.py"), *arguments],
            capture_output=True, text=True)
        self.assertEqual(generated.returncode, 0, generated.stderr)
        source = self.work / "project"
        source.mkdir()
        (source / "CMakeLists.txt").write_text(
            'cmake_minimum_required(VERSION 3.28)\nproject(replay NONE)\n'
            f'set(CUGEO_GEOMETRY_CUDF_SOURCE_INVENTORY_VERIFIER "{ROOT / "tools/native/source_inventory.py"}")\n'
            f'set(CUGEO_GEOMETRY_CUDF_PATCH_DIRECTORY "{builder.patch_directory}")\n'
            f'set(CUGEO_GEOMETRY_CUDF_VELOX_PATCH_MANIFEST "{authority}")\n'
            f'set(Python3_EXECUTABLE "{sys.executable}")\n'
            'set(CUGEO_GEOMETRY_CUDF_STRICT_ROUTING_PATCH_IDS arrow_bool_explicit_temporary_resource)\n'
            f'include("{CUGEO_GEOMETRY_CUDF / "cmake/IdentityInputs.cmake"}")\n'
            f'include("{CUGEO_GEOMETRY_CUDF / "cmake/NativeCandidate.cmake"}")\n')
        for profile, manifest in (("id", closure / "evidence/phase0-candidate-manifest.json"),
                                  ("named", named)):
            with self.subTest(profile=profile):
                self.cache.write_text(f'CUGEO_GEOMETRY_CUDF_PHASE0_CANDIDATE_MANIFEST:FILEPATH={manifest}\n'
                                      'CMAKE_GENERATOR:INTERNAL=Ninja\n')
                result = run("check_applied_patches_configure.py", "--cache", self.cache,
                             "--source", source, "--work-dir", self.work / profile,
                             "--cmake", shutil.which("cmake"))
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                for case in ("unchanged", "unknown ID", "digest mismatch"):
                    self.assertIn(f"[{case}] ok", result.stdout)

    assertRejected = CheckerCase.assertRejected


if __name__ == "__main__":
    unittest.main()
