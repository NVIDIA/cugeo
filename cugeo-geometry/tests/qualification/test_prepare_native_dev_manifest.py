# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import contextlib
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

from tools.native import prepare_native_dev_manifest as prepare
from tools.native import source_inventory
from tests.qualification.test_cugeo_geometry_cudf_checkers import commit_all

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
TEST_SUPPORT_FILES = {
    "share/cugeo-geometry-cuda/test-support/include/stream_gate.hpp": b"gate",
    "share/cugeo-geometry-cuda/test-support/cmake/cugeo_geometry_cudaTestSupportTargets.cmake": b"targets",
    "share/cugeo-geometry-cuda/test-support/cmake/cugeo_geometry_cudaTestSupportHeaders.cmake": b"headers",
}


def load_phase0_generator():
    path = REPOSITORY_ROOT / "backends/cudf/tools/generate_phase0_manifest.py"
    spec = importlib.util.spec_from_file_location("generate_phase0_manifest", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PrepareNativeDevManifestTests(unittest.TestCase):
    def generate_into(self, output: Path, **changes):
        arguments = self.generator_arguments[1:].copy()
        changes = {"closure-root": str(output), **changes}
        for name, value in changes.items():
            flag = "--" + name.replace("_", "-")
            if flag in arguments:
                arguments[arguments.index(flag) + 1] = str(value)
            else:
                arguments.extend((flag, str(value)))
        return subprocess.run([sys.executable, str(REPOSITORY_ROOT /
            "backends/cudf/tools/generate_phase0_manifest.py"), *arguments],
            capture_output=True, text=True)

    def test_generator_refuses_inconsistent_provenance_before_publication(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            retained, authority, identity, _ = self.velox_fixture(root)
            original = identity.read_bytes()
            good = json.loads(original)
            for index, (field, value) in enumerate((
                ("commit", "0" * 40), ("base_patch_ids", ["unknown-base"]),
                ("patches", good["patches"][::-1]), ("patches", []))):
                with self.subTest(field=field, value=value):
                    self.write_json(identity, {**good, field: value})
                    output = root / f"identity-{index}"
                    failed = self.generate_into(output)
                    self.assertEqual(failed.returncode, 2, failed.stderr)
                    self.assertIn("Velox cuDF provenance rejected", failed.stderr)
                    self.assertFalse((output / "evidence").exists())
                    identity.write_bytes(original)
                    restored = self.generate_into(output)
                    self.assertEqual(restored.returncode, 0, restored.stderr)
            other = root / "other-origin"
            other.mkdir()
            (other / "different.txt").write_text("different commit\n")
            commit_all(other, "other")
            for name, changes, diagnostic in (
                ("origin", {"cudf_origin": other}, "origin commit differs"),
                ("exclusive", {"patch": f"fixture_patch={self.patch_directory / 'change.patch'}"},
                 "without --patch")):
                output = root / f"provenance-{name}"
                failed = self.generate_into(output, **changes)
                self.assertEqual(failed.returncode, 2, failed.stderr)
                self.assertIn(diagnostic, failed.stderr)
                self.assertFalse((output / "evidence").exists())
                self.assertEqual(self.generate_into(output).returncode, 0)
            document = json.loads(retained.read_bytes())
            retained_bytes = retained.read_bytes()
            source_path = Path(document["sources_and_patches"]["candidate"]["path"])
            source_bytes = source_path.read_bytes()
            changed = json.loads(source_bytes)
            changed["origin"]["commit"] = "0" * 40
            self.write_json(source_path, changed)
            digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
            document["candidate"]["source_manifest_sha256"] = digest
            document["sources_and_patches"]["candidate"]["sha256"] = digest
            self.write_json(retained, document)
            with self.assertRaisesRegex(ValueError, "origin differs from Velox base"):
                prepare.prepare(retained, root / "rejected-origin", velox_manifest=authority)
            self.assertFalse((root / "rejected-origin").exists())
            source_path.write_bytes(source_bytes)
            retained.write_bytes(retained_bytes)
            self.assertEqual(prepare.prepare(retained, root / "rebound", velox_manifest=authority)
                             ["cugeo_geometry_cuda_sdk_root"], str(root / "retained/install/spatial"))
            for index in range(2):
                malformed = json.loads(retained_bytes)
                if index == 0:
                    del malformed["sources_and_patches"]["candidate"]
                else:
                    malformed["sources_and_patches"]["candidate"]["path"] = str(root / "absent.json")
                broken = root / f"missing-source-{index}.json"
                self.write_json(broken, malformed)
                result = subprocess.run([sys.executable, source_inventory.__file__, "resolve-patches",
                    "--manifest", str(broken), "--patch-dir", str(self.patch_directory),
                    "--velox-manifest", str(authority)], capture_output=True, text=True)
                self.assertEqual(result.returncode, 1)
                self.assertIn("applied patches rejected", result.stderr)
                self.assertNotIn("Traceback", result.stderr)

    def test_generator_protects_declared_input_directories_and_aliases(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.velox_fixture(root)
            for flag in ("--cudf-source", "--cudf-origin", "--candidate-root", "--runtime-root",
                         "--spatial-root", "--velox-manifest", "--cudf-identity", "--cmake-cache"):
                path = Path(self.generator_arguments[self.generator_arguments.index(flag) + 1])
                protected = path if path.is_dir() else path.parent
                before = source_inventory.inventory(protected)
                output = protected / "publication"
                refused = self.generate_into(output)
                self.assertEqual(refused.returncode, 2, refused.stderr)
                self.assertIn("protected retained input", refused.stderr)
                self.assertFalse(output.exists())
                self.assertEqual(source_inventory.inventory(protected), before)
            alias = root / "origin-alias"
            alias.symlink_to(root / "origin", target_is_directory=True)
            refused = self.generate_into(alias / "publication")
            self.assertEqual(refused.returncode, 2, refused.stderr)
            self.assertFalse((root / "origin/publication").exists())
            restored = self.generate_into(root / "disjoint")
            self.assertEqual(restored.returncode, 0, restored.stderr)

    def test_snapshot_origins_verify_bytes_under_an_unrelated_repository(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            enclosing = root / "unrelated"
            enclosing.mkdir()
            (enclosing / "unrelated.txt").write_text("unrelated repository\n")
            commit_all(enclosing, "unrelated")
            self.velox_fixture(enclosing)
            origin = root / "original"
            origin.mkdir()
            (origin / "a.txt").write_text("one\n")
            commit = commit_all(origin, "original")
            tree = subprocess.check_output(["git", "-C", str(origin), "rev-parse", "HEAD^{tree}"],
                                           text=True).strip()
            base = root / "base"
            base.mkdir()
            (base / "a.txt").write_text("one\n")
            files = {"a.txt": hashlib.sha256(b"one\n").hexdigest()}
            digest = hashlib.sha256(f'a.txt={files["a.txt"]}\n'.encode()).hexdigest()
            records = root / "records"
            records.mkdir()
            base_record = records / "base.json"
            self.write_json(base_record, {"source": str(base), "files": files,
                                         "file_count": len(files), "inventory_sha256": digest})
            patches = root / "series"
            patches.mkdir()
            patch = patches / "edit.patch"
            patch.write_text("--- a/a.txt\n+++ b/a.txt\n@@ -1 +1 @@\n-one\n+two\n")
            authority = patches / "manifest.json"
            cudf = {"commit": commit, "base_patch_ids": ["fixture-base"],
                    "base_inventory_sha256": digest, "patches": [
                        {"file": patch.name, "sha256": hashlib.sha256(patch.read_bytes()).hexdigest()}]}
            self.write_json(authority, {"velox": {"commit": commit, "patches": []}, "cudf": cudf})
            identity = records / "cudf.identity.json"
            self.write_json(identity, {**{key: cudf[key] for key in
                ("commit", "base_patch_ids", "base_inventory_sha256")}, "patches": [
                    {"name": patch.name, "sha256": cudf["patches"][0]["sha256"]}]})
            source = enclosing / "prepared-source"
            source.mkdir()
            (source / "a.txt").write_text("two\n")
            snapshots = []
            roots = {"cudf": base, "rmm": enclosing / "rmm", "cccl": enclosing / "cccl"}
            archive = subprocess.check_output(["git", "-C", str(origin), "archive", "HEAD"])
            for name, path in roots.items():
                if name != "cudf":
                    path.mkdir()
                    (path / "a.txt").write_text("one\n")
                snapshots.append({"name": name, "source": str(path), "commit": commit, "tree": tree,
                    "archive_sha256": hashlib.sha256(archive).hexdigest(),
                    "file_count": len(files), "inventory_sha256": digest})
            records_path = records / "snapshots.json"
            self.write_json(records_path, {"snapshots": snapshots})
            arguments = {"cudf_source": source, "cudf_origin": source, "rmm_origin": roots["rmm"],
                         "cccl_origin": roots["cccl"], "velox_manifest": authority,
                         "cudf_identity": identity, "origin_records": records_path,
                         "cudf_base_inventory": base_record}
            generated = root / "snapshot-closure"
            done = self.generate_into(generated, **arguments)
            self.assertEqual(done.returncode, 0, done.stderr)
            manifest = generated / "evidence/phase0-candidate-manifest.json"
            prepare.prepare(manifest, root / "snapshot-dev", velox_manifest=authority)
            with contextlib.chdir(enclosing):
                relative = Path(os.path.relpath(authority, enclosing))
                prepare.prepare(manifest, root / "relative-authority-dev", velox_manifest=relative)
            source_record = generated / "evidence/cudf-candidate-source-manifest.json"
            runtime_record = generated / "evidence/runtime-lock.json"
            checker = root / "verify-source.cmake"
            checker.write_text(
                f'set(Python3_EXECUTABLE "{sys.executable}")\n'
                f'set(CUGEO_GEOMETRY_CUDF_SOURCE_INVENTORY_VERIFIER "{source_inventory.__file__}")\n'
                f'set(CUGEO_GEOMETRY_CUDF_VELOX_PATCH_MANIFEST "{authority}")\n'
                f'set(_CUGEO_GEOMETRY_CUDF_FORBIDDEN_CUDF_ROOT "{root / "forbidden"}")\n'
                f'include("{REPOSITORY_ROOT / "backends/cudf/cmake/VerifyNativeDependencies.cmake"}")\n'
                f'_cugeo_geometry_cudf_verify_candidate_source_manifest("{source_record}")\n')

            def check_readers(expected):
                output = Path(tempfile.mkdtemp(dir=root)) / "output"
                for command in (
                    [sys.executable, source_inventory.__file__, "verify", "--manifest", str(source_record),
                     "--velox-manifest", str(authority)],
                    [sys.executable, source_inventory.__file__, "verify-origins", "--runtime-lock", str(runtime_record)],
                    ["cmake", "-P", str(checker)],
                    [sys.executable, prepare.__file__, "--retained-manifest", str(manifest),
                     "--output-dir", str(output), "--velox-manifest", str(authority)],
                ):
                    result = subprocess.run(command, capture_output=True, text=True)
                    with self.subTest(reader=command, expected_status=expected):
                        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)

            check_readers(0)
            retained = {path: path.read_bytes() for path in
                        (source_record, runtime_record, manifest, records_path,
                         source / "a.txt", roots["rmm"] / "a.txt", roots["cccl"] / "a.txt")}
            for changed in (False, True):
                with self.subTest(rehashed_missing_snapshot_proof=changed):
                    if changed:
                        for path in (source / "a.txt", roots["rmm"] / "a.txt", roots["cccl"] / "a.txt"):
                            path.write_text("changed source\n")
                        records_path.write_text("{}\n")
                    document = json.loads(source_record.read_bytes())
                    del document["origin"]["snapshot"]
                    document["files"] = source_inventory.inventory(source)
                    document["file_count"] = len(document["files"])
                    document["inventory_sha256"] = source_inventory.inventory_digest(document["files"])
                    self.write_json(source_record, document)
                    runtime = json.loads(runtime_record.read_bytes())
                    for name in ("rmm", "cccl"):
                        del runtime[name]["snapshot"]
                    self.write_json(runtime_record, runtime)
                    phase0 = json.loads(manifest.read_bytes())
                    source_sha = hashlib.sha256(source_record.read_bytes()).hexdigest()
                    phase0["candidate"]["source_manifest_sha256"] = source_sha
                    phase0["sources_and_patches"]["candidate"]["sha256"] = source_sha
                    phase0["dependencies"]["runtime_and_transitive"]["lock"]["sha256"] = hashlib.sha256(runtime_record.read_bytes()).hexdigest()
                    self.write_json(manifest, phase0)
                    check_readers(1)
                    for path, data in retained.items():
                        path.write_bytes(data)
                    check_readers(0)
            for protected in (base, source, records, patches, roots["rmm"], roots["cccl"]):
                before = source_inventory.inventory(protected)
                failed = self.generate_into(protected / "generated-output", **arguments)
                self.assertEqual(failed.returncode, 2, failed.stderr)
                self.assertIn("protected retained input", failed.stderr)
                self.assertEqual(source_inventory.inventory(protected), before)
            alias = root / "records-alias"
            alias.symlink_to(records, target_is_directory=True)
            failed = self.generate_into(alias / "output", **arguments)
            self.assertEqual(failed.returncode, 2, failed.stderr)
            collision = root / "collision"
            (collision / "evidence").mkdir(parents=True)
            original_record = collision / "evidence/runtime-lock.json"
            original_record.write_bytes(records_path.read_bytes())
            failed = self.generate_into(collision, **{**arguments, "origin_records": original_record})
            self.assertEqual(failed.returncode, 2, failed.stderr)
            self.assertEqual(list((collision / "evidence").iterdir()), [original_record])
            self.assertEqual(original_record.read_bytes(), records_path.read_bytes())
            links = root / "proof-links"
            links.mkdir()
            proof_alias = links / "record.json"
            proof_alias.symlink_to(original_record)
            failed = self.generate_into(collision, **{**arguments, "origin_records": proof_alias})
            self.assertEqual(failed.returncode, 2, failed.stderr)
            self.assertEqual(original_record.read_bytes(), records_path.read_bytes())
            self.assertEqual(list((collision / "evidence").iterdir()), [original_record])
            self.assertEqual(self.generate_into(root / "disjoint-restored", **arguments).returncode, 0)
            for protected in (base, roots["rmm"], roots["cccl"], records):
                with self.assertRaisesRegex(ValueError, "inside protected retained input"):
                    prepare.prepare(manifest, protected / "output", velox_manifest=authority)
            runtime_check = [sys.executable, source_inventory.__file__, "verify-origins",
                             "--runtime-lock", str(generated / "evidence/runtime-lock.json")]
            self.assertEqual(subprocess.run(runtime_check, capture_output=True).returncode, 0)
            for index, path in enumerate((source / "a.txt", roots["rmm"] / "a.txt",
                                          roots["cccl"] / "a.txt", base / "a.txt", records_path)):
                original = path.read_bytes()
                path.write_bytes(b"{}" if path == records_path else b"wrong bytes\n")
                failed = self.generate_into(root / f"invalid-snapshot-{index}", **arguments)
                self.assertEqual(failed.returncode, 2, failed.stderr)
                self.assertFalse((root / f"invalid-snapshot-{index}/evidence").exists())
                if path == records_path:
                    check_readers(1)
                if index in (1, 2):
                    refused = subprocess.run(runtime_check, capture_output=True, text=True)
                    self.assertEqual(refused.returncode, 1)
                    self.assertIn("runtime source origins rejected", refused.stderr)
                path.write_bytes(original)
                if path == records_path:
                    check_readers(0)
                restored = self.generate_into(root / f"invalid-snapshot-{index}", **arguments)
                self.assertEqual(restored.returncode, 0, restored.stderr)
                self.assertEqual(subprocess.run(runtime_check, capture_output=True).returncode, 0)
            without_records = arguments.copy()
            for index, change in enumerate(("commit", "inventory", "missing", "duplicate")):
                document = {"snapshots": copy.deepcopy(snapshots)}
                if change == "commit":
                    document["snapshots"][0]["commit"] = "0" * 40
                elif change == "inventory":
                    document["snapshots"][1]["inventory_sha256"] = "0" * 64
                elif change == "missing":
                    document["snapshots"].pop()
                else:
                    document["snapshots"].append(document["snapshots"][1])
                self.write_json(records_path, document)
                output = root / f"invalid-record-{index}"
                failed = self.generate_into(output, **arguments)
                self.assertEqual(failed.returncode, 2, failed.stderr)
                self.assertFalse((output / "evidence").exists())
                self.write_json(records_path, {"snapshots": snapshots})
                self.assertEqual(self.generate_into(output, **arguments).returncode, 0)
            del without_records["origin_records"]
            del without_records["cudf_base_inventory"]
            failed = self.generate_into(root / "inherited-origin", **without_records)
            self.assertEqual(failed.returncode, 2, failed.stderr)
            self.assertIn("no own Git metadata", failed.stderr)

    def test_generator_protects_each_resolved_publication_target(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, authority, identity, _ = self.velox_fixture(root)
            original = identity.read_bytes()
            outputs = ("cudf-candidate-source-manifest.json", "runtime-lock.json",
                       "runtime-installation.json", "phase0-candidate-manifest.json")
            for name in (*outputs, "evidence-directory"):
                with self.subTest(alias=name):
                    closure = root / f"alias-{name}"
                    closure.mkdir()
                    if name == "evidence-directory":
                        (closure / "evidence").symlink_to(identity.parent, target_is_directory=True)
                    else:
                        (closure / "evidence").mkdir()
                        (closure / "evidence" / name).symlink_to(identity)
                    before = source_inventory.inventory(identity.parent)
                    try:
                        refused = self.generate_into(closure)
                        self.assertEqual(refused.returncode, 2, refused.stderr)
                        self.assertEqual(identity.read_bytes(), original)
                        self.assertEqual(source_inventory.inventory(identity.parent), before)
                        if name != "evidence-directory":
                            self.assertEqual([path.name for path in (closure / "evidence").iterdir()], [name])
                    finally:
                        identity.write_bytes(original)
                        for path in identity.parent.iterdir():
                            if path.name not in before:
                                path.unlink()
                    restored = root / f"restored-{name}"
                    result = self.generate_into(restored)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    prepare.prepare(restored / "evidence/phase0-candidate-manifest.json",
                                    root / f"dev-{name}", velox_manifest=authority)
            shared_parent = self.generate_into(root)
            self.assertEqual(shared_parent.returncode, 0, shared_parent.stderr)
            disjoint = root / "disjoint-evidence"
            disjoint.mkdir()
            closure = root / "disjoint-alias"
            closure.mkdir()
            (closure / "evidence").symlink_to(disjoint, target_is_directory=True)
            result = self.generate_into(closure)
            self.assertEqual(result.returncode, 0, result.stderr)
            prepare.prepare(disjoint / "phase0-candidate-manifest.json", root / "alias-dev", velox_manifest=authority)

    def test_rebinding_protects_distinct_authenticated_origin_roots(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, authority, _, _ = self.velox_fixture(root)
            origins = {"cudf": root / "origin"}
            for component in ("rmm", "cccl"):
                origin = root / f"{component}-origin"
                origin.mkdir()
                (origin / "source.txt").write_text(f"{component} source\n")
                commit_all(origin, component)
                origins[component] = origin
            (origins["cudf"] / "source.txt").write_text("captured dirty source\n")
            generated = root / "distinct-generated"
            result = self.generate_into(generated, rmm_origin=origins["rmm"], cccl_origin=origins["cccl"])
            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = generated / "evidence/phase0-candidate-manifest.json"
            for component, origin in origins.items():
                with self.subTest(component=component):
                    before = source_inventory.inventory(origin)
                    output = origin / "generated-output"
                    refused = subprocess.run([sys.executable, prepare.__file__, "--retained-manifest", str(manifest),
                        "--output-dir", str(output), "--velox-manifest", str(authority)], capture_output=True, text=True)
                    self.assertEqual(refused.returncode, 1, refused.stderr)
                    self.assertFalse(output.exists())
                    self.assertEqual(source_inventory.inventory(origin), before)
            prepare.prepare(manifest, root / "distinct-dev", velox_manifest=authority)

    def test_generator_rejects_hardlinked_protected_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, authority, identity, _ = self.velox_fixture(root)
            original = identity.read_bytes()
            for name in ("cudf-candidate-source-manifest.json", "runtime-lock.json",
                         "runtime-installation.json", "phase0-candidate-manifest.json"):
                with self.subTest(target=name):
                    closure = root / f"hardlink-{name}"
                    evidence = closure / "evidence"
                    evidence.mkdir(parents=True)
                    os.link(identity, evidence / name)
                    before = source_inventory.inventory(identity.parent)
                    try:
                        refused = self.generate_into(closure)
                        self.assertEqual(refused.returncode, 2, refused.stdout + refused.stderr)
                        self.assertEqual(identity.read_bytes(), original)
                        self.assertEqual(source_inventory.inventory(identity.parent), before)
                        self.assertEqual([path.name for path in evidence.iterdir()], [name])
                    finally:
                        identity.write_bytes(original)
                    restored = root / f"hardlink-restored-{name}"
                    result = self.generate_into(restored)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    prepare.prepare(restored / "evidence/phase0-candidate-manifest.json",
                                    root / f"hardlink-dev-{name}", velox_manifest=authority)
            reused = root / "unrelated-reuse"
            self.assertEqual(self.generate_into(reused).returncode, 0)
            unrelated = root / "unrelated-hardlink"
            os.link(reused / "evidence/runtime-lock.json", unrelated)
            result = self.generate_into(reused)
            self.assertEqual(result.returncode, 0, result.stderr)
            prepare.prepare(reused / "evidence/phase0-candidate-manifest.json",
                            root / "unrelated-hardlink-dev", velox_manifest=authority)

    def test_gitfile_origins_protect_git_and_common_directories(self):
        for form in ("separate", "linked-worktree"):
            with self.subTest(form=form), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                _, authority, _, _ = self.velox_fixture(root)
                origins = {"cudf": root / "origin"}
                for component in ("rmm", "cccl"):
                    origin = root / f"{component}-origin"
                    origin.mkdir()
                    (origin / "source.txt").write_text(f"{component} source\n")
                    commit_all(origin, component)
                    origins[component] = origin
                metadata = {}
                for component, origin in origins.items():
                    if form == "separate":
                        subprocess.run(["git", "-C", str(origin), "init", "-q", "--separate-git-dir",
                            str(root / f"{component}-git-metadata")], check=True, capture_output=True, text=True)
                    else:
                        linked = root / f"{component}-linked"
                        subprocess.run(["git", "-C", str(origin), "worktree", "add", "--detach", str(linked), "HEAD"],
                                       check=True, capture_output=True, text=True)
                        origins[component] = origin = linked
                    self.assertTrue((origin / ".git").is_file())
                    (origin / "source.txt").write_text(f"{component} captured dirty bytes\n")
                    git_dir = subprocess.check_output(["git", "-C", str(origin), "rev-parse", "--absolute-git-dir"], text=True).strip()
                    common = subprocess.check_output(["git", "-C", str(origin), "rev-parse", "--git-common-dir"], text=True).strip()
                    metadata[component] = {"git-dir": Path(git_dir).resolve(), "common-dir": (origin / common).resolve()}
                arguments = {f"{component}_origin": path for component, path in origins.items()}
                generated = root / "gitfile-generated"
                result = self.generate_into(generated, **arguments)
                self.assertEqual(result.returncode, 0, result.stderr)
                manifest = generated / "evidence/phase0-candidate-manifest.json"
                prepare.prepare(manifest, root / "gitfile-dev", velox_manifest=authority)
                for component, directories in metadata.items():
                    for kind, directory in directories.items():
                        with self.subTest(component=component, directory=kind):
                            alias = root / f"{component}-{kind}-alias"
                            alias.symlink_to(directory, target_is_directory=True)
                            before = source_inventory.inventory(directory)
                            for base in (directory, alias):
                                output = base / "rebinding-publication"
                                refused = subprocess.run([sys.executable, prepare.__file__, "--retained-manifest", str(manifest),
                                    "--output-dir", str(output), "--velox-manifest", str(authority)], capture_output=True, text=True)
                                self.assertEqual(refused.returncode, 1, refused.stdout + refused.stderr)
                                self.assertFalse(output.exists())
                                self.assertEqual(source_inventory.inventory(directory), before)
                            head = directory / "HEAD"
                            original = head.read_bytes()
                            closure = root / f"{component}-{kind}-generator-alias"
                            evidence = closure / "evidence"
                            evidence.mkdir(parents=True)
                            (evidence / "phase0-candidate-manifest.json").symlink_to(head)
                            try:
                                refused = self.generate_into(closure, **arguments)
                                self.assertEqual(refused.returncode, 2, refused.stdout + refused.stderr)
                                self.assertEqual(head.read_bytes(), original)
                                self.assertEqual(source_inventory.inventory(directory), before)
                                self.assertEqual([path.name for path in evidence.iterdir()], ["phase0-candidate-manifest.json"])
                            finally:
                                head.write_bytes(original)
                            restored = root / f"{component}-{kind}-restored"
                            result = self.generate_into(restored, **arguments)
                            self.assertEqual(result.returncode, 0, result.stderr)
                            prepare.prepare(restored / "evidence/phase0-candidate-manifest.json",
                                            root / f"{component}-{kind}-dev", velox_manifest=authority)

    def velox_fixture(self, root: Path) -> tuple[Path, Path, Path, dict]:
        retained, paths = self.fixture(root)
        origin = root / "origin"
        commit = source_inventory.source_origin(origin, "cudf")["commit"]
        patches = root / "velox-patches"
        shutil.copytree(source_inventory.VELOX_PATCH_MANIFEST.parent, patches)
        authority = patches / "manifest.json"
        manifest = json.loads(authority.read_bytes())
        manifest["cudf"]["commit"] = commit
        self.write_json(authority, manifest)
        base = {key: manifest["cudf"][key] for key in
                ("commit", "base_patch_ids", "base_inventory_sha256")}
        ordered = [{"name": entry["file"],
                    "sha256": hashlib.sha256((patches / entry["file"]).read_bytes()).hexdigest()}
                   for entry in manifest["cudf"]["patches"]]
        identity = root / "prepared/cudf.identity.json"
        identity.parent.mkdir()
        self.write_json(identity, {**base, "patches": ordered})
        cache = root / "retained/build/CMakeCache.txt"
        cache.write_text(f'CMAKE_CUDA_HOST_COMPILER:FILEPATH={paths["runtime"] / "c++"}\n')
        generator = load_phase0_generator()
        closure = root / "generated"
        arguments = ["generate_phase0_manifest.py", "--closure-root", str(closure),
            "--cudf-source", str(paths["source"]), "--cudf-origin", str(origin),
            "--rmm-origin", str(origin), "--cccl-origin", str(origin),
            "--candidate-root", str(paths["candidate"]), "--runtime-root", str(paths["runtime"]),
            "--spatial-root", str(paths["spatial"]),
            "--candidate-library", str(paths["candidate"] / "libcudf.so"),
            "--rmm-library", str(paths["runtime"] / "librmm.so"), "--cmake-cache", str(cache),
            "--cccl-dir", str(paths["runtime"]), "--cuda-compiler", str(paths["runtime"] / "nvcc"),
            "--cxx-compiler", str(paths["runtime"] / "c++"), "--cuda-version", "13.0",
            "--velox-manifest", str(authority), "--cudf-identity", str(identity)]
        self.generator_arguments = arguments
        with mock.patch.object(sys, "argv", arguments), mock.patch("builtins.print"):
            generator.main()
        expected = {"kind": "velox-cudf", "base": base, "patches": ordered,
                    "authority": {"path": str(authority),
                                  "sha256": hashlib.sha256(authority.read_bytes()).hexdigest()},
                    "prepared_identity": {"path": str(identity),
                                          "sha256": hashlib.sha256(identity.read_bytes()).hexdigest()}}
        return closure / "evidence/phase0-candidate-manifest.json", authority, identity, expected

    def velox_cmake(self, root: Path, manifest: Path, authority: Path, stock: bool = False):
        component = REPOSITORY_ROOT / "backends/cudf"
        source = root / "cmake-source"
        source.mkdir(parents=True, exist_ok=True)
        (source / "CMakeLists.txt").write_text(
            'cmake_minimum_required(VERSION 3.25)\nproject(provenance NONE)\n'
            f'set(Python3_EXECUTABLE "{sys.executable}")\n'
            f'set(CUGEO_GEOMETRY_CUDF_SOURCE_INVENTORY_VERIFIER "{REPOSITORY_ROOT / "tools/native/source_inventory.py"}")\n'
            f'set(CUGEO_GEOMETRY_CUDF_PATCH_DIRECTORY "{self.patch_directory}")\n'
            f'set(CUGEO_GEOMETRY_CUDF_VELOX_PATCH_MANIFEST "{authority}")\n'
            f'set(CUGEO_GEOMETRY_CUDF_PHASE0_CANDIDATE_MANIFEST "{manifest}")\n'
            f'set(CUGEO_GEOMETRY_CUDF_STOCK_CUDF {"ON" if stock else "OFF"})\n'
            'set(CUGEO_GEOMETRY_CUDF_STRICT_ROUTING_PATCH_IDS arrow_bool_explicit_temporary_resource)\n'
            f'include("{component / "cmake/IdentityInputs.cmake"}")\n'
            f'include("{component / "cmake/NativeCandidate.cmake"}")\n'
            'if(CUGEO_GEOMETRY_CUDF_STRICT_TEMPORARY_ROUTING OR CUGEO_GEOMETRY_CUDF_ARROW_BOOL_PATCH_AUTHORIZED)\n'
            '  message(FATAL_ERROR "named patches cannot grant ID resource capabilities")\nendif()\n'
            'file(WRITE "${CMAKE_BINARY_DIR}/resolved.json" "${CUGEO_GEOMETRY_CUDF_RESOLVED_PATCHES}")\n')
        return subprocess.run(["cmake", "-S", str(source), "-B", str(root / "cmake-build")],
                              text=True, capture_output=True)

    def test_velox_generation_rebinding_and_native_selection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            retained, authority, _, expected = self.velox_fixture(root)
            original = json.loads(retained.read_bytes())
            self.assertEqual(original["sources_and_patches"]["applied_patches"], expected)
            result = prepare.prepare(retained, root / "dev", velox_manifest=authority)
            rebound = json.loads(Path(result["phase0_candidate_manifest"]).read_bytes())
            self.assertEqual(rebound["sources_and_patches"]["applied_patches"], expected)
            source = json.loads(Path(result["candidate_source_manifest"]).read_bytes())
            self.assertEqual(source["patches"], expected)
            configured = self.velox_cmake(root, retained, authority)
            self.assertEqual(configured.returncode, 0, configured.stdout + configured.stderr)
            resolved = json.loads((root / "cmake-build/resolved.json").read_bytes())["patches"]
            self.assertEqual([(p["name"], p["sha256"]) for p in resolved],
                             [(p["name"], p["sha256"]) for p in expected["patches"]])
            stock = self.velox_cmake(root / "stock", retained, authority, stock=True)
            self.assertNotEqual(stock.returncode, 0)
            self.assertRegex(stock.stderr, r"requires an unpatched\s+libcudf")

    def test_velox_inputs_reject_mutations_and_accept_exact_restores(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            retained, authority, identity, expected = self.velox_fixture(root)
            good_identity = json.loads(identity.read_bytes())
            good_authority = json.loads(authority.read_bytes())
            cases = [("missing authority", authority, None), ("missing identity", identity, None)]
            foreign = copy.deepcopy(good_authority)
            foreign["velox"]["commit"] = "0" * 40
            cases.append(("wrong authority with identical cuDF", authority, json.dumps(foreign).encode()))
            for field in ("commit", "base_patch_ids", "base_inventory_sha256", "patches"):
                for target, good in ((authority, good_authority), (identity, good_identity)):
                    document = copy.deepcopy(good)
                    del (document["cudf"] if target == authority else document)[field]
                    cases.append((f"missing {target.name} {field}", target, json.dumps(document).encode()))
            for field, value in (("commit", "0" * 40), ("base_inventory_sha256", "0" * 64),
                                 ("base_patch_ids", ["unknown-base-id"]),
                                 ("base_patch_ids", list(reversed(good_identity["base_patch_ids"]))),
                                 ("patches", good_identity["patches"][1:]),
                                 ("patches", good_identity["patches"][::-1]),
                                 ("patches", [*good_identity["patches"], good_identity["patches"][0]])):
                cases.append((f"identity {field} {value}", identity,
                              json.dumps({**good_identity, field: value}).encode()))
            for operation in ("reverse", "duplicate", "remove", "digest"):
                document = copy.deepcopy(good_authority)
                patches = document["cudf"]["patches"]
                if operation == "reverse":
                    patches.reverse()
                elif operation == "duplicate":
                    patches.append(patches[0])
                elif operation == "remove":
                    patches.pop()
                else:
                    patches[0]["sha256"] = "0" * 64
                cases.append((f"authority {operation}", authority, json.dumps(document).encode()))
            patch = authority.parent / expected["patches"][0]["name"]
            cases.extend((("missing patch", patch, None), ("changed patch", patch, b"changed\n")))
            for index, (name, target, payload) in enumerate(cases):
                with self.subTest(name=name):
                    original = target.read_bytes()
                    try:
                        if payload is None:
                            target.unlink()
                        else:
                            target.write_bytes(payload)
                        with self.assertRaises((ValueError, OSError)):
                            prepare.prepare(retained, root / "rejected", velox_manifest=authority)
                        self.assertFalse((root / "rejected").exists())
                        configured = self.velox_cmake(root / f"case-{index}", retained, authority)
                        self.assertNotEqual(configured.returncode, 0)
                        self.assertIn("candidate patch verification failed", configured.stderr)
                    finally:
                        target.write_bytes(original)
                    restored = prepare.prepare(retained, root / f"restore-{index}", velox_manifest=authority)
                    self.assertTrue(Path(restored["phase0_candidate_manifest"]).is_file())
                    configured = self.velox_cmake(root / f"case-{index}", retained, authority)
                    self.assertEqual(configured.returncode, 0, configured.stdout + configured.stderr)

    def test_velox_retained_provenance_fails_closed_after_rehashing(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            retained, authority, _, expected = self.velox_fixture(root)
            document = json.loads(retained.read_bytes())
            source_path = Path(document["sources_and_patches"]["candidate"]["path"])
            source = json.loads(source_path.read_bytes())
            cases = []
            for field in expected:
                changed = copy.deepcopy(expected)
                del changed[field]
                cases.append(changed)
            for field in ("authority", "prepared_identity"):
                changed = copy.deepcopy(expected)
                changed[field]["sha256"] = "0" * 64
                cases.append(changed)
            for field, value in (("kind", "unknown"), ("base", {}), ("patches", []),
                                 ("patches", expected["patches"][::-1])):
                cases.append({**expected, field: value})
            for index, changed in enumerate(cases):
                with self.subTest(provenance=changed):
                    invalid_source = {**source, "patches": changed}
                    self.write_json(source_path, invalid_source)
                    invalid = copy.deepcopy(document)
                    digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
                    invalid["candidate"]["source_manifest_sha256"] = digest
                    invalid["sources_and_patches"]["candidate"]["sha256"] = digest
                    invalid["sources_and_patches"]["applied_patches"] = changed
                    self.write_json(retained, invalid)
                    with self.assertRaises(ValueError):
                        prepare.prepare(retained, root / "rejected", velox_manifest=authority)
                    configured = self.velox_cmake(root / f"invalid-{index}", retained, authority)
                    self.assertNotEqual(configured.returncode, 0)
                    self.assertIn("candidate patch verification failed", configured.stderr)
            self.write_json(source_path, source)
            self.write_json(retained, document)
            concealed = copy.deepcopy(document)
            concealed["sources_and_patches"]["applied_patches"] = []
            self.write_json(retained, concealed)
            with self.assertRaises(ValueError):
                prepare.prepare(retained, root / "concealed-dev", velox_manifest=authority)
            concealed_result = self.velox_cmake(root / "concealed", retained, authority, stock=True)
            self.assertNotEqual(concealed_result.returncode, 0)
            self.assertIn("patch records differ", concealed_result.stderr)
            self.write_json(retained, document)
            restored = self.velox_cmake(root / "restored", retained, authority)
            self.assertEqual(restored.returncode, 0, restored.stdout + restored.stderr)
            prepare.prepare(retained, root / "restored-dev", velox_manifest=authority)

    def fixture(self, root: Path) -> tuple[Path, dict[str, Path]]:
        retained_root = root / "retained"
        evidence = retained_root / "evidence"
        evidence.mkdir(parents=True)
        source = retained_root / "source"
        source.mkdir()
        (source / "source.cpp").write_text("int value = 1;\n")
        patch = retained_root / "patches" / "change.patch"
        patch.parent.mkdir()
        patch.write_text("patch bytes\n")
        self.write_json(
            patch.parent / source_inventory.PATCH_SET_INDEX,
            {
                "kind": source_inventory.PATCH_SET_KIND,
                "schema": source_inventory.PATCH_SET_SCHEMA,
                "patches": [{"id": "fixture_patch", "file": patch.name}],
            },
        )
        self.patch_directory = patch.parent
        origin = root / "origin"
        origin.mkdir()
        (origin / "source.txt").write_text("original source\n")
        commit_all(origin, "source")
        origin_record = source_inventory.source_origin(origin, "cudf")
        source_document = source_inventory.source_manifest(
            source,
            origin=origin_record,
            patches=[
                {
                    "id": "fixture_patch",
                    "order": 1,
                    "path": str(patch.resolve()),
                    "sha256": source_inventory.sha256(patch),
                }
            ],
        )
        source_manifest = evidence / "retained-source-manifest.json"
        self.write_json(source_manifest, source_document)

        candidate = retained_root / "install" / "candidate"
        runtime = retained_root / "install" / "runtime"
        spatial = retained_root / "install" / "spatial"
        for directory in (candidate, runtime, spatial):
            directory.mkdir(parents=True)
        candidate_library = candidate / "libcudf.so"
        candidate_library.write_bytes(b"cudf")
        rmm_library = runtime / "librmm.so"
        rmm_library.write_bytes(b"rmm")
        cuda_compiler = runtime / "nvcc"
        cuda_compiler.write_bytes(b"nvcc")
        cxx_compiler = runtime / "c++"
        cxx_compiler.write_bytes(b"cxx")
        for relative, contents in {
            "include/cugeo/geometry/cuda/api.h": b"old-api",
            "lib/libcugeo_geometry_cuda.so": b"spatial",
            "lib/cmake/cugeo_geometry_cuda/cugeo_geometry_cudaConfig.cmake": b"old-config",
        }.items():
            path = spatial / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(contents)
        spatial_manifest = spatial / "share/cugeo-geometry-cuda/build-manifest.json"
        spatial_manifest.parent.mkdir(parents=True)
        self.write_json(spatial_manifest, {"contract_digest": "a" * 64, "identity": "retained"})

        cache = retained_root / "build" / "CMakeCache.txt"
        cache.parent.mkdir()
        cache.write_text("cache\n")
        runtime_lock = evidence / "runtime-lock.json"
        self.write_json(runtime_lock, {"schema": source_inventory.MANIFEST_IDENTITIES["runtime-lock"],
                                      "kind": "spatial-cudf-runtime-lock",
                                      "rmm": origin_record, "cccl": origin_record})
        runtime_installation = evidence / "runtime-installation.json"
        runtime_installation.write_text("{}\n")

        candidate_files = source_inventory.inventory(candidate)
        runtime_files = source_inventory.inventory(runtime)
        spatial_files = source_inventory.inventory(spatial)
        source_sha = source_inventory.sha256(source_manifest)
        patch_records = copy.deepcopy(source_document["patches"])
        document = {
            "schema": source_inventory.MANIFEST_IDENTITIES["phase0"],
            "kind": "spatial-cudf-phase0-candidate-manifest",
            "phase0_status": "complete",
            "candidate": {
                "library_sha256": source_inventory.sha256(candidate_library),
                "source_manifest_sha256": source_sha,
            },
            "sources_and_patches": {
                "candidate": {"path": str(source_manifest), "sha256": source_sha},
                "applied_patches": patch_records,
            },
            "build_and_install": {
                "candidate_library": {
                    "path": str(candidate_library),
                    "sha256": source_inventory.sha256(candidate_library),
                },
                "candidate_install": {
                    "root": str(candidate),
                    "files": candidate_files,
                },
                "cmake_cache": {
                    "path": str(cache),
                    "sha256": source_inventory.sha256(cache),
                },
            },
            "dependencies": {
                "runtime_and_transitive": {
                    "installed_prefix": {
                        "root": str(runtime),
                        "files": runtime_files,
                    },
                    "lock": {
                        "path": str(runtime_lock),
                        "sha256": source_inventory.sha256(runtime_lock),
                    },
                    "installation": {
                        "path": str(runtime_installation),
                        "sha256": source_inventory.sha256(runtime_installation),
                    },
                }
            },
            "cugeo_geometry_cuda_sdk": {"root": str(spatial), "files": spatial_files},
            "toolchain": {
                "cmake_cache_values": {},
                "selected_artifacts": {
                    "rmm": {
                        "path": str(rmm_library),
                        "sha256": source_inventory.sha256(rmm_library),
                    },
                    "cuda_compiler": {
                        "path": str(cuda_compiler),
                        "sha256": source_inventory.sha256(cuda_compiler),
                    },
                    "cxx_compiler": {
                        "path": str(cxx_compiler),
                        "sha256": source_inventory.sha256(cxx_compiler),
                    },
                },
            },
            "inventory": {
                "candidate_file_count": len(candidate_files),
                "candidate_sha256": source_inventory.inventory_digest(candidate_files),
                "runtime_file_count": len(runtime_files),
                "runtime_sha256": source_inventory.inventory_digest(runtime_files),
                "cugeo_geometry_cuda_file_count": len(spatial_files),
                "cugeo_geometry_cuda_sha256": source_inventory.inventory_digest(spatial_files),
            },
        }
        retained = evidence / "phase0-candidate-manifest.json"
        self.write_json(retained, document)
        return retained, {
            "source": source,
            "patch": patch,
            "candidate": candidate,
            "runtime": runtime,
            "spatial": spatial,
            "evidence": evidence,
        }

    def run_prepare(
        self, retained: Path, output: Path, sdk: Path | None = None
    ) -> dict[str, str]:
        """Prepare against the patch set of the last fixture."""
        return prepare.prepare(
            retained, output, sdk, patch_directory=self.patch_directory
        )

    @staticmethod
    def write_json(path: Path, value: object) -> None:
        path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")

    def replacement_sdk(self, root: Path) -> Path:
        sdk = root / "current-cugeo-geometry-cuda"
        for relative, contents in {
            "include/cugeo/geometry/cuda/api.h": b"api",
            "lib/libcugeo_geometry_cuda.so": b"library",
            "lib/cmake/cugeo_geometry_cuda/cugeo_geometry_cudaConfig.cmake": b"config",
        }.items():
            path = sdk / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(contents)
        manifest = sdk / "share/cugeo-geometry-cuda/build-manifest.json"
        manifest.parent.mkdir(parents=True)
        self.write_json(manifest, {"contract_digest": "b" * 64, "identity": "current"})
        return sdk

    @staticmethod
    def add_test_support(sdk: Path) -> None:
        for relative, contents in TEST_SUPPORT_FILES.items():
            path = sdk / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(contents)

    def test_rebinds_only_source_manifest_records_and_validates_current_schema(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            retained, _ = self.fixture(root)
            original = json.loads(retained.read_text())
            retained_sha = source_inventory.sha256(retained)
            retained_source = Path(original["sources_and_patches"]["candidate"]["path"])
            retained_source_sha = source_inventory.sha256(retained_source)
            result = self.run_prepare(retained, root / "dev")

            source_path = Path(result["candidate_source_manifest"])
            source_document, replay = (
                source_inventory.load_and_validate_candidate_source_manifest(
                    source_path
                )
            )
            self.assertEqual(source_document["schema"], source_inventory.SOURCE_MANIFEST_SCHEMA)
            self.assertEqual(
                source_document["inventory_policy"], source_inventory.INVENTORY_POLICY
            )
            self.assertEqual(replay["file_count"], 1)

            rebound = json.loads(Path(result["phase0_candidate_manifest"]).read_text())
            expected = copy.deepcopy(original)
            expected["candidate"]["source_manifest_sha256"] = result[
                "candidate_source_manifest_sha256"
            ]
            expected["sources_and_patches"]["candidate"] = {
                "path": str(source_path),
                "sha256": result["candidate_source_manifest_sha256"],
            }
            self.assertEqual(rebound, expected)
            self.assertEqual(source_inventory.sha256(retained), retained_sha)
            self.assertEqual(
                source_inventory.sha256(retained_source), retained_source_sha
            )

    def test_cmake_rejects_unknown_manifest_schema_before_candidate_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.json"
            script = root / "check.cmake"
            component = REPOSITORY_ROOT / "backends/cudf"
            script.write_text(
                f'set(Python3_EXECUTABLE "{sys.executable}")\n'
                f'set(CUGEO_GEOMETRY_CUDF_SOURCE_INVENTORY_VERIFIER "{REPOSITORY_ROOT / "tools/native/source_inventory.py"}")\n'
                f'set(CUGEO_GEOMETRY_CUDF_PHASE0_CANDIDATE_MANIFEST "{manifest}")\n'
                f'include("{component / "cmake/NativeCandidate.cmake"}")\n'
            )
            for schema in (None, 2, "unknown", "0" * 64):
                with self.subTest(schema=schema):
                    manifest.write_text(json.dumps({} if schema is None else {"schema": schema}))
                    result = subprocess.run(["cmake", "-P", str(script)], capture_output=True, text=True)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("schema identity rejected", result.stderr)
                    self.assertNotIn("sources_and_patches", result.stderr)

    def test_rejects_old_and_unknown_source_schemas_without_conversion(self):
        for identity in (None, 1, 2, "unknown", "0" * 64):
            with self.subTest(identity=identity), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                retained, _ = self.fixture(root)
                manifest = json.loads(retained.read_bytes())
                source = Path(manifest["sources_and_patches"]["candidate"]["path"])
                document = json.loads(source.read_bytes())
                if identity is None:
                    del document["schema"]
                else:
                    document["schema"] = identity
                self.write_json(source, document)
                digest = source_inventory.sha256(source)
                manifest["candidate"]["source_manifest_sha256"] = digest
                manifest["sources_and_patches"]["candidate"]["sha256"] = digest
                self.write_json(retained, manifest)
                original = retained.read_bytes(), source.read_bytes()
                with self.assertRaises(ValueError):
                    self.run_prepare(retained, root / "dev")
                self.assertFalse((root / "dev").exists())
                self.assertEqual((retained.read_bytes(), source.read_bytes()), original)

    def test_rejects_retained_source_drift_before_writing(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            retained, paths = self.fixture(root)
            (paths["source"] / "source.cpp").write_text("changed\n")
            output = root / "dev"
            with self.assertRaisesRegex(ValueError, "source replay"):
                self.run_prepare(retained, output)
            self.assertFalse(output.exists())

    def test_rejects_source_drift_during_current_recapture(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            retained, paths = self.fixture(root)
            producer = prepare.source_manifest

            def capture_changed_source(*arguments, **keywords):
                (paths["source"] / "source.cpp").write_text("changed after retained validation\n")
                return producer(*arguments, **keywords)

            with mock.patch.object(prepare, "source_manifest", side_effect=capture_changed_source):
                with self.assertRaisesRegex(ValueError, "current source capture differs"):
                    self.run_prepare(retained, root / "dev")
            self.assertFalse((root / "dev").exists())

    def test_rejects_installed_artifact_drift_before_writing(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            retained, paths = self.fixture(root)
            (paths["spatial"] / "libcugeo_geometry_cuda.so").write_bytes(b"changed")
            output = root / "dev"
            with self.assertRaisesRegex(
                ValueError, "cugeo-geometry-cuda install files differ"
            ):
                self.run_prepare(retained, output)
            self.assertFalse(output.exists())

    def test_rejects_disagreement_between_source_and_phase0_patch_records(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            retained, _ = self.fixture(root)
            document = json.loads(retained.read_text())
            document["sources_and_patches"]["applied_patches"][0]["id"] = "other"
            self.write_json(retained, document)
            with self.assertRaisesRegex(ValueError, "patch records differ"):
                self.run_prepare(retained, root / "dev")

    def test_rejects_candidate_library_outside_declared_install(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            retained, _ = self.fixture(root)
            document = json.loads(retained.read_text())
            external = root / "external-libcudf.so"
            external.write_bytes(b"cudf")
            document["build_and_install"]["candidate_library"]["path"] = str(
                external
            )
            self.write_json(retained, document)
            with self.assertRaisesRegex(ValueError, "outside its installed root"):
                self.run_prepare(retained, root / "dev")
            self.assertFalse((root / "dev").exists())

    def test_rejects_noncanonical_and_symlinked_artifact_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            retained, _ = self.fixture(root)
            document = json.loads(retained.read_text())
            library = Path(document["build_and_install"]["candidate_library"]["path"])
            alias = root / "library-alias.so"
            alias.symlink_to(library)
            document["build_and_install"]["candidate_library"]["path"] = str(alias)
            self.write_json(retained, document)
            with self.assertRaisesRegex(ValueError, "path is not canonical"):
                self.run_prepare(retained, root / "dev")
            self.assertFalse((root / "dev").exists())

    def test_rejects_output_inside_retained_inputs_without_mutation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            retained, paths = self.fixture(root)
            retained_sha = source_inventory.sha256(retained)
            output = paths["source"] / "dev-manifest"
            with self.assertRaisesRegex(ValueError, "protected retained input"):
                self.run_prepare(retained, output)
            self.assertFalse(output.exists())
            self.assertEqual(source_inventory.sha256(retained), retained_sha)

    def test_rejects_existing_or_symlinked_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            retained, _ = self.fixture(root)
            output = root / "dev"
            output.mkdir()
            marker = output / "keep"
            marker.write_text("unchanged")
            with self.assertRaisesRegex(ValueError, "already exists"):
                self.run_prepare(retained, output)
            self.assertEqual(marker.read_text(), "unchanged")

            alias = root / "dev-alias"
            alias.symlink_to(output, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "not canonical"):
                self.run_prepare(retained, alias)
            self.assertEqual(marker.read_text(), "unchanged")

            broken = root / "broken-output"
            broken.symlink_to(root / "missing-output", target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "not canonical"):
                self.run_prepare(retained, broken)
            self.assertFalse((root / "missing-output").exists())

    def test_output_publication_is_atomic_on_second_write_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            retained, _ = self.fixture(root)
            output = root / "dev"
            original_write = prepare._write_json
            calls = 0

            def fail_second(path: Path, value: object) -> None:
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise OSError("fixture write failure")
                original_write(path, value)

            with mock.patch.object(prepare, "_write_json", side_effect=fail_second):
                with self.assertRaisesRegex(OSError, "fixture write failure"):
                    self.run_prepare(retained, output)
            self.assertFalse(output.exists())
            self.assertEqual(list(root.glob(".dev.tmp-*")), [])

    def test_explicit_cugeo_geometry_cuda_replacement_changes_only_sdk_records(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            retained, _ = self.fixture(root)
            original = json.loads(retained.read_text())
            replacement = self.replacement_sdk(root)
            result = self.run_prepare(retained, root / "dev", replacement)
            rebound = json.loads(Path(result["phase0_candidate_manifest"]).read_text())
            replacement_files = source_inventory.inventory(replacement)

            expected = copy.deepcopy(original)
            expected["candidate"]["source_manifest_sha256"] = result[
                "candidate_source_manifest_sha256"
            ]
            expected["sources_and_patches"]["candidate"] = {
                "path": result["candidate_source_manifest"],
                "sha256": result["candidate_source_manifest_sha256"],
            }
            expected["cugeo_geometry_cuda_sdk"] = {
                "root": str(replacement.resolve()),
                "files": replacement_files,
            }
            expected["inventory"]["cugeo_geometry_cuda_file_count"] = len(replacement_files)
            expected["inventory"]["cugeo_geometry_cuda_sha256"] = (
                source_inventory.inventory_digest(replacement_files)
            )
            self.assertEqual(rebound, expected)
            self.assertEqual(result["cugeo_geometry_cuda_sdk_root"], str(replacement))

    def test_replacement_sdk_identity_excludes_test_support(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            retained, _ = self.fixture(root)
            plain = self.replacement_sdk(root / "plain")
            testing = self.replacement_sdk(root / "testing")
            self.add_test_support(testing)
            plain_result = self.run_prepare(retained, root / "dev-plain", plain)
            testing_result = self.run_prepare(retained, root / "dev-testing", testing)
            plain_document = json.loads(
                Path(plain_result["phase0_candidate_manifest"]).read_text()
            )
            testing_document = json.loads(
                Path(testing_result["phase0_candidate_manifest"]).read_text()
            )
            self.assertEqual(
                testing_document["inventory"], plain_document["inventory"]
            )
            self.assertEqual(
                testing_document["cugeo_geometry_cuda_sdk"]["files"],
                plain_document["cugeo_geometry_cuda_sdk"]["files"],
            )
            self.assertNotEqual(
                source_inventory.inventory(testing), source_inventory.inventory(plain)
            )

            revalidated = self.run_prepare(
                Path(testing_result["phase0_candidate_manifest"]), root / "dev-again"
            )
            self.assertEqual(revalidated["cugeo_geometry_cuda_sdk_root"], str(testing.resolve()))

    def test_generated_manifest_identity_excludes_sdk_test_support(self):
        generator = load_phase0_generator()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, paths = self.fixture(root)
            plain = self.replacement_sdk(root / "plain")
            testing = self.replacement_sdk(root / "testing")
            self.add_test_support(testing)
            origin = root / "origin"
            patch = paths["patch"]

            def generate(sdk: Path, closure: Path) -> Path:
                runtime = paths["runtime"]
                arguments = [
                    "generate_phase0_manifest.py",
                    "--closure-root", str(closure),
                    "--cudf-source", str(paths["source"]),
                    "--cudf-origin", str(origin),
                    "--rmm-origin", str(origin),
                    "--cccl-origin", str(origin),
                    "--candidate-root", str(paths["candidate"]),
                    "--runtime-root", str(runtime),
                    "--spatial-root", str(sdk),
                    "--candidate-library", str(paths["candidate"] / "libcudf.so"),
                    "--rmm-library", str(runtime / "librmm.so"),
                    "--cmake-cache", str(root / "retained/build/CMakeCache.txt"),
                    "--cccl-dir", str(origin),
                    "--cuda-compiler", str(runtime / "nvcc"),
                    "--cxx-compiler", str(runtime / "c++"),
                    "--cuda-version", "13.0",
                    "--patch", f"fixture_patch={patch}",
                    "--patch-dir", str(patch.parent),
                ]
                with mock.patch.object(sys, "argv", arguments), mock.patch("builtins.print"):
                    generator.main()
                return closure / "evidence/phase0-candidate-manifest.json"

            plain_manifest = generate(plain, root / "closure-plain")
            testing_manifest = generate(testing, root / "closure-testing")
            plain_document = json.loads(plain_manifest.read_text())
            self.assertEqual(set(plain_document), set(source_inventory.MANIFEST_DEFINITIONS["phase0"]["fields"]))
            testing_document = json.loads(testing_manifest.read_text())
            self.assertEqual(
                plain_document["sources_and_patches"]["applied_patches"],
                [
                    {
                        "id": "fixture_patch",
                        "order": 1,
                        "path": str(patch.resolve()),
                        "sha256": source_inventory.sha256(patch),
                    }
                ],
            )
            self.assertEqual(
                testing_document["inventory"]["cugeo_geometry_cuda_sha256"],
                plain_document["inventory"]["cugeo_geometry_cuda_sha256"],
            )
            self.assertEqual(
                testing_document["cugeo_geometry_cuda_sdk"]["files"],
                plain_document["cugeo_geometry_cuda_sdk"]["files"],
            )

            result = self.run_prepare(testing_manifest, root / "dev")
            self.assertEqual(result["cugeo_geometry_cuda_sdk_root"], str(testing.resolve()))

    def test_finds_patches_by_id_when_recorded_paths_do_not_exist(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            retained, paths = self.fixture(root)
            recorded = paths["patch"].parent
            self.patch_directory = recorded.rename(root / "moved-patches")
            self.assertFalse(recorded.exists())
            result = self.run_prepare(retained, root / "dev")
            rebound = json.loads(Path(result["phase0_candidate_manifest"]).read_text())
            self.assertEqual(
                rebound["sources_and_patches"]["applied_patches"][0]["path"],
                str(recorded / "change.patch"),
            )

            (self.patch_directory / "change.patch").write_text("planted\n")
            with self.assertRaisesRegex(ValueError, "patch fixture_patch digest"):
                self.run_prepare(retained, root / "dev-mismatch")
            self.assertFalse((root / "dev-mismatch").exists())

    def test_rejects_patch_id_missing_from_patch_set(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            retained, paths = self.fixture(root)
            self.write_json(
                paths["patch"].parent / source_inventory.PATCH_SET_INDEX,
                {
                    "kind": source_inventory.PATCH_SET_KIND,
                    "schema": source_inventory.PATCH_SET_SCHEMA,
                    "patches": [{"id": "other_patch", "file": "change.patch"}],
                },
            )
            with self.assertRaisesRegex(ValueError, "does not hold: fixture_patch; rebuild the dependency closure"):
                self.run_prepare(retained, root / "dev")
            self.assertFalse((root / "dev").exists())

    def test_rejects_incomplete_or_overlapping_cugeo_geometry_cuda_replacement(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            retained, paths = self.fixture(root)
            (root / "empty").mkdir()
            with self.assertRaisesRegex(ValueError, "not a complete installed SDK"):
                self.run_prepare(retained, root / "dev-incomplete", root / "empty")
            self.assertFalse((root / "dev-incomplete").exists())

            with self.assertRaisesRegex(ValueError, "overlaps a retained input"):
                self.run_prepare(retained, root / "dev-overlap", paths["spatial"])
            self.assertFalse((root / "dev-overlap").exists())

    def test_rejects_duplicate_patch_identity_and_schema_extensions(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            retained, _ = self.fixture(root)
            document = json.loads(retained.read_text())
            duplicate = copy.deepcopy(document["sources_and_patches"]["applied_patches"][0])
            duplicate["order"] = 2
            document["sources_and_patches"]["applied_patches"].append(duplicate)
            self.write_json(retained, document)
            with self.assertRaisesRegex(ValueError, "id is duplicated"):
                self.run_prepare(retained, root / "dev-duplicate")

            retained, _ = self.fixture(root / "other")
            document = json.loads(retained.read_text())
            document["candidate"]["unexpected"] = True
            self.write_json(retained, document)
            with self.assertRaisesRegex(ValueError, "candidate fields differ"):
                self.run_prepare(retained, root / "dev-schema")


if __name__ == "__main__":
    unittest.main()
