# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest

from tools.native import source_inventory
from tools.native.source_closure_identity import BUILD_METADATA_SCHEMA, load_build_identity
from tests.qualification.test_cugeo_geometry_cudf_checkers import commit_all


class SourceInventoryTests(unittest.TestCase):
    def fixture(self, root: Path) -> tuple[Path, dict]:
        source = root / "source"
        source.mkdir()
        (source / "keep.txt").write_text("keep\n")
        nested = source / "nested"
        nested.mkdir()
        (nested / "payload.txt").write_text("payload\n")
        (source / "linked.txt").symlink_to("keep.txt")
        (source / "alias").symlink_to("nested", target_is_directory=True)
        (source / ".gitignore").write_text("build/\n")
        github = source / ".github"
        github.mkdir()
        (github / "workflow.yml").write_text("name: fixture\n")
        (source / ".git").write_text("gitdir: elsewhere\n")
        (source / ".hg").mkdir()
        (source / ".hg" / "store").write_text("metadata\n")
        (nested / ".svn").mkdir()
        (nested / ".svn" / "entries").write_text("metadata\n")
        patch = root / "change.patch"
        patch.write_text("patch\n")
        origin = root / "origin"
        origin.mkdir()
        (origin / "source.txt").write_text("original source\n")
        commit_all(origin, "source")
        document = source_inventory.source_manifest(
            source,
            origin=source_inventory.source_origin(origin, "cudf"),
            patches=[
                {
                    "id": "fixture_patch",
                    "order": 1,
                    "path": str(patch.resolve()),
                    "sha256": source_inventory.sha256(patch),
                }
            ],
        )
        return source, document

    def test_build_metadata_rejects_missing_unknown_and_mismatched_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "build.json"
            for schema in (None, "unknown", "0" * 64):
                with self.subTest(schema=schema):
                    path.write_text(json.dumps({} if schema is None else {"schema": schema}))
                    with self.assertRaisesRegex(ValueError, "schema identity"):
                        load_build_identity(path)
            path.write_text(json.dumps({"schema": BUILD_METADATA_SCHEMA}))
            self.assertEqual(load_build_identity(path), {"schema": BUILD_METADATA_SCHEMA})

    def test_current_manifest_identities_reject_missing_unknown_and_mismatched(self):
        for name, expected in source_inventory.MANIFEST_IDENTITIES.items():
            for identity in (None, "unknown", "0" * 64):
                with self.subTest(name=name, identity=identity):
                    value = {"kind": source_inventory.MANIFEST_DEFINITIONS[name]["kind"]}
                    if identity is not None:
                        value["schema"] = identity
                    with self.assertRaisesRegex(ValueError, "schema identity"):
                        source_inventory.validate_manifest_schema(value, name)
            value["schema"] = expected
            source_inventory.validate_manifest_schema(value, name)

    def test_inventory_skips_excluded_paths_and_everything_under_them(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "keep.txt").write_text("keep\n")
            tests = root / "etc" / "conda" / "test-files"
            tests.mkdir(parents=True)
            (tests / "broken").symlink_to("missing")
            (root / "etc" / "conda" / "kept.txt").write_text("kept\n")
            with self.assertRaisesRegex(ValueError, "escapes its root or is broken"):
                source_inventory.inventory(root)
            self.assertEqual(
                set(source_inventory.inventory(root, ("etc/conda/test-files",))),
                {"keep.txt", "etc/conda/kept.txt"},
            )

    def test_inventory_excludes_vcs_controls_and_defines_symlink_semantics(self):
        with tempfile.TemporaryDirectory() as temporary:
            source, document = self.fixture(Path(temporary))
            self.assertEqual(
                set(document["files"]),
                {
                    ".github/workflow.yml",
                    ".gitignore",
                    "alias/payload.txt",
                    "keep.txt",
                    "linked.txt",
                    "nested/payload.txt",
                },
            )

            self.assertFalse(
                any(
                    part in source_inventory.VCS_CONTROL_NAMES
                    for path in document["files"]
                    for part in path.split("/")
                )
            )
            self.assertEqual(
                document["inventory_policy"]["symlinks"],
                "follow-internal-files-and-acyclic-directories",
            )
            self.assertEqual(
                source_inventory.validate_candidate_source_manifest(document)[
                    "source_root"
                ],
                str(source.resolve()),
            )
            origin = Path(document["origin"]["path"])
            (origin / "source.txt").write_text("uncommitted source\n")
            document["origin"] = source_inventory.source_origin(origin, "cudf")
            self.assertEqual(source_inventory.validate_candidate_source_manifest(document)["source_root"],
                             str(source.resolve()))

    def test_schema_shape_inventory_and_replay_mutations_fail_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            source, document = self.fixture(Path(temporary))
            mutations = []
            old_schema = copy.deepcopy(document)
            old_schema["schema"] = 1
            mutations.append(old_schema)
            float_schema = copy.deepcopy(document)
            float_schema["schema"] = 2.0
            mutations.append(float_schema)
            unknown = copy.deepcopy(document)
            unknown["compatibility"] = "legacy"
            mutations.append(unknown)
            metadata = copy.deepcopy(document)
            metadata["files"][".git/config"] = "0" * 64
            mutations.append(metadata)
            invalid_path = copy.deepcopy(document)
            invalid_path["files"]["bad=name"] = "0" * 64
            mutations.append(invalid_path)
            count = copy.deepcopy(document)
            count["file_count"] += 1
            mutations.append(count)
            digest = copy.deepcopy(document)
            digest["inventory_sha256"] = "0" * 64
            mutations.append(digest)
            patch = copy.deepcopy(document)
            patch["patches"][0]["order"] = 2
            mutations.append(patch)
            policy = copy.deepcopy(document)
            policy["inventory_policy"]["symlinks"] = "ignore"
            mutations.append(policy)
            policy_missing = copy.deepcopy(document)
            del policy_missing["inventory_policy"]["excluded_names"]
            mutations.append(policy_missing)
            policy_extra = copy.deepcopy(document)
            policy_extra["inventory_policy"]["compatibility"] = True
            mutations.append(policy_extra)
            policy_bool_version = copy.deepcopy(document)
            policy_bool_version["inventory_policy"]["version"] = True
            mutations.append(policy_bool_version)
            bool_count = copy.deepcopy(document)
            bool_count["file_count"] = True
            mutations.append(bool_count)
            string_count = copy.deepcopy(document)
            string_count["file_count"] = str(document["file_count"])
            mutations.append(string_count)
            invalid_hash = copy.deepcopy(document)
            invalid_hash["files"]["keep.txt"] = "not-a-hash"
            mutations.append(invalid_hash)
            uppercase_hash = copy.deepcopy(document)
            uppercase_hash["files"]["keep.txt"] = "A" * 64
            mutations.append(uppercase_hash)
            for invalid in (
                "/absolute",
                "back\\slash",
                "./dot",
                "parent/../escape",
                "line\nbreak",
                "carriage\rreturn",
                "nul\0byte",
                "equals=name",
            ):
                invalid_document = copy.deepcopy(document)
                invalid_document["files"][invalid] = "0" * 64
                mutations.append(invalid_document)
            origin_extra = copy.deepcopy(document)
            origin_extra["origin"]["branch"] = "main"
            mutations.append(origin_extra)
            origin_commit = copy.deepcopy(document)
            origin_commit["origin"]["commit"] = "A" * 40
            mutations.append(origin_commit)
            origin_commit = copy.deepcopy(document)
            origin_commit["origin"]["commit"] = "b" * 40
            mutations.append(origin_commit)
            origin_describe = copy.deepcopy(document)
            origin_describe["origin"]["describe"] = ""
            mutations.append(origin_describe)
            patch_fields = copy.deepcopy(document)
            del patch_fields["patches"][0]["path"]
            mutations.append(patch_fields)
            patch_hash = copy.deepcopy(document)
            patch_hash["patches"][0]["sha256"] = "A" * 64
            mutations.append(patch_hash)
            patch_path = copy.deepcopy(document)
            patch_path["patches"][0]["path"] += "/../change.patch"
            mutations.append(patch_path)
            for mutation in mutations:
                with self.subTest(mutation=mutation):
                    with self.assertRaises(ValueError):
                        source_inventory.validate_candidate_source_manifest(mutation)
            (source / "keep.txt").write_text("changed\n")
            with self.assertRaisesRegex(ValueError, "source replay"):
                source_inventory.validate_candidate_source_manifest(document)

    def test_added_dropped_and_rebound_files_fail_replay(self):
        with tempfile.TemporaryDirectory() as temporary:
            source, document = self.fixture(Path(temporary))
            added = source / "added.txt"
            added.write_text("added\n")
            with self.assertRaisesRegex(ValueError, "source replay"):
                source_inventory.validate_candidate_source_manifest(document)
            added.unlink()

            payload = source / "nested" / "payload.txt"
            payload.unlink()
            with self.assertRaisesRegex(ValueError, "source replay"):
                source_inventory.validate_candidate_source_manifest(document)
            payload.write_text("rebound\n")
            with self.assertRaisesRegex(ValueError, "source replay"):
                source_inventory.validate_candidate_source_manifest(document)

    def test_external_and_cyclic_symlinks_fail_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            external = root / "external"
            external.mkdir()
            (external / "payload").write_text("outside\n")
            for directory in (False, True):
                source = root / ("source-dir" if directory else "source-file")
                source.mkdir()
                target = external if directory else external / "payload"
                (source / "escape").symlink_to(target, target_is_directory=directory)
                with self.subTest(directory=directory):
                    with self.assertRaisesRegex(ValueError, "escapes"):
                        source_inventory.inventory(source)
            source = root / "source-cycle"
            nested = source / "nested"
            nested.mkdir(parents=True)
            (nested / "cycle").symlink_to(source, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "cycles"):
                source_inventory.inventory(source)
            direct = root / "source-direct-cycle"
            direct.mkdir()
            (direct / "cycle").symlink_to("cycle")
            with self.assertRaisesRegex(ValueError, "broken"):
                source_inventory.inventory(direct)

        for control_name in sorted(source_inventory.VCS_CONTROL_NAMES):
            for directory_alias in (False, True):
                with (
                    self.subTest(
                        control_name=control_name, directory_alias=directory_alias
                    ),
                    tempfile.TemporaryDirectory() as temporary,
                ):
                    source = Path(temporary) / "source"
                    metadata = source / control_name
                    metadata.mkdir(parents=True)
                    payload = metadata / "payload"
                    payload.write_text("excluded metadata\n")
                    target = metadata if directory_alias else payload
                    (source / "benign-alias").symlink_to(
                        target, target_is_directory=directory_alias
                    )
                    with self.assertRaisesRegex(ValueError, "VCS control metadata"):
                        source_inventory.inventory(source)

    def test_duplicate_json_keys_are_rejected_before_validation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, document = self.fixture(root)
            manifest = root / "manifest.json"
            encoded = json.dumps(document, sort_keys=True)
            manifest.write_text('{"schema": 2,' + encoded[1:])
            with self.assertRaisesRegex(ValueError, "duplicate key"):
                source_inventory.load_and_validate_candidate_source_manifest(manifest)


class PatchSetTests(unittest.TestCase):
    """The patch-set index and applied-patch records fail closed on every malformed shape."""

    def patch_set(self, root: Path, entries: object = None, **document: object) -> Path:
        directory = root / "patches"
        directory.mkdir()
        (directory / "a.patch").write_text("a\n")
        (directory / "b.patch").write_text("b\n")
        index = {
            "kind": source_inventory.PATCH_SET_KIND,
            "schema": source_inventory.PATCH_SET_SCHEMA,
            "patches": [{"id": "a_patch", "file": "a.patch"}, {"id": "b_patch", "file": "b.patch"}]
            if entries is None
            else entries,
        }
        index.update(document)
        (directory / source_inventory.PATCH_SET_INDEX).write_text(json.dumps(index))
        return directory

    def test_well_formed_index_resolves_by_id(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = self.patch_set(Path(temporary))
            patch_set = source_inventory.load_patch_set(directory)
            self.assertEqual(
                {key: [path.name for path in paths] for key, paths in patch_set.items()},
                {"a_patch": ["a.patch"], "b_patch": ["b.patch"]},
            )

    def test_malformed_index_is_rejected(self):
        listed = [{"id": "a_patch", "file": "a.patch"}, {"id": "b_patch", "file": "b.patch"}]
        cases = (
            ("wrong kind", {"kind": "other-kind"}, None, "has mismatched schema identity"),
            ("unsupported schema", {"schema": 2}, None, "has mismatched schema identity"),
            ("boolean schema", {"schema": True}, None, "has mismatched schema identity"),
            ("string schema", {"schema": "1"}, None, "has mismatched schema identity"),
            ("extra key", {"extra": 1}, None, "has mismatched schema identity"),
            ("patches not a list", {"patches": {}}, None, "has mismatched schema identity"),
            ("entry extra key", {}, [{"id": "a_patch", "file": "a.patch", "x": 1}, listed[1]],
             "entry is invalid"),
            ("entry without file", {}, [{"id": "a_patch"}, listed[1]], "entry is invalid"),
            ("entry ID pattern", {}, [{"id": "A-Patch", "file": "a.patch"}, listed[1]],
             "entry is invalid"),
            ("entry ID empty", {}, [{"id": "", "file": "a.patch"}, listed[1]], "entry is invalid"),
            ("parent escape", {}, [*listed, {"id": "c_patch", "file": "../outside.patch"}],
             "not a patch file name"),
            ("subdirectory", {}, [*listed, {"id": "c_patch", "file": "sub/c.patch"}],
             "not a patch file name"),
            ("absolute", {}, [*listed, {"id": "c_patch", "file": "/tmp/c.patch"}],
             "not a patch file name"),
            ("not a patch", {}, [*listed, {"id": "c_patch", "file": "notes.md"}],
             "not a patch file name"),
            ("listed twice", {}, [*listed, {"id": "c_patch", "file": "a.patch"}],
             "lists a.patch twice"),
            ("missing file", {}, [*listed, {"id": "c_patch", "file": "c.patch"}],
             "names a missing patch file"),
        )
        for name, document, entries, message in cases:
            with self.subTest(name), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                (root / "outside.patch").write_text("outside\n")
                directory = self.patch_set(root, entries, **document)
                (directory / "sub").mkdir()
                (directory / "sub" / "c.patch").write_text("c\n")
                with self.assertRaisesRegex(ValueError, message):
                    source_inventory.load_patch_set(directory)

    def test_symlinked_unlisted_and_duplicate_key_indexes_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "outside.patch").write_text("outside\n")
            directory = self.patch_set(
                root,
                [{"id": "a_patch", "file": "a.patch"}, {"id": "b_patch", "file": "b.patch"},
                 {"id": "c_patch", "file": "c.patch"}],
            )
            (directory / "c.patch").symlink_to(root / "outside.patch")
            with self.assertRaisesRegex(ValueError, "c.patch is not a regular file"):
                source_inventory.load_patch_set(directory)
        with tempfile.TemporaryDirectory() as temporary:
            directory = self.patch_set(Path(temporary), [{"id": "a_patch", "file": "a.patch"}])
            with self.assertRaisesRegex(ValueError, "leaves out b.patch"):
                source_inventory.load_patch_set(directory)
        with tempfile.TemporaryDirectory() as temporary:
            directory = self.patch_set(Path(temporary))
            index = directory / source_inventory.PATCH_SET_INDEX
            index.write_text('{"kind": "x", ' + index.read_text()[1:])
            with self.assertRaisesRegex(ValueError, "index is unreadable"):
                source_inventory.load_patch_set(directory)

    def test_same_id_files_with_equal_bytes_are_ambiguous(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = self.patch_set(
                Path(temporary),
                [{"id": "a_patch", "file": "a.patch"}, {"id": "a_patch", "file": "b.patch"}],
            )
            (directory / "b.patch").write_text("a\n")
            patch_set = source_inventory.load_patch_set(directory)
            with self.assertRaisesRegex(ValueError, "content of more than one file"):
                source_inventory.resolve_patch(
                    patch_set, "a_patch", source_inventory.sha256(directory / "a.patch")
                )

    def test_malformed_records_are_rejected(self):
        digest = "a" * 64

        def record(**changes: object) -> dict:
            value = {"id": "a_patch", "order": 1, "path": "backends/x/a.patch", "sha256": digest}
            value.update(changes)
            return value

        accepted = (
            [record()],
            [record(path="/retained/checkout/backends/cudf/patches/a.patch")],
            [record(id="cudf_26.12-a")],
        )
        for records in accepted:
            with self.subTest(accepted=records):
                source_inventory.validate_patch_records(records, "records")
        cases = (
            ("ID pattern", [record(id="A_patch")], "entry 1 identity or order differs"),
            ("ID leading separator", [record(id="_a")], "entry 1 identity or order differs"),
            ("ID not a string", [record(id=1)], "entry 1 identity or order differs"),
            ("order", [record(order=2)], "entry 1 identity or order differs"),
            ("boolean order", [record(order=True)], "entry 1 identity or order differs"),
            ("duplicate", [record(), record(order=2)], "entry 2 id is duplicated"),
            ("missing path", [{"id": "a_patch", "order": 1, "sha256": digest}],
             "entry 1 fields differ"),
            ("parent in relative path", [record(path="backends/../a.patch")],
             "records entry 1 path is non-canonical"),
            ("dot in relative path", [record(path="./a.patch")],
             "records entry 1 path is non-canonical"),
            ("empty segment", [record(path="backends//a.patch")],
             "records entry 1 path is non-canonical"),
            ("trailing slash", [record(path="backends/")],
             "records entry 1 path is non-canonical"),
            ("empty path", [record(path="")], "records entry 1 path is invalid"),
            ("path not a string", [record(path=1)], "records entry 1 path is invalid"),
            ("non-canonical absolute", [record(path="/a/../b.patch")],
             "records entry 1 path is not canonical"),
            ("digest", [record(sha256="A" * 64)], "entry 1 digest is invalid"),
            ("not a list", {}, "records is not an array"),
        )
        for name, records, message in cases:
            with self.subTest(name):
                with self.assertRaisesRegex(ValueError, message):
                    source_inventory.validate_patch_records(records, "records")

    def test_patch_record_requires_the_index_to_list_the_file_under_the_id(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = self.patch_set(root)
            (root / "elsewhere.patch").write_text("a\n")
            for identifier, path in (
                ("b_patch", directory / "a.patch"),
                ("c_patch", directory / "a.patch"),
                ("a_patch", root / "elsewhere.patch"),
            ):
                with self.subTest(identifier=identifier, path=path.name):
                    with self.assertRaisesRegex(ValueError, f"patch {identifier} is not"):
                        source_inventory.patch_record(identifier, 1, path, directory)
            self.assertEqual(
                source_inventory.patch_record("a_patch", 1, directory / "a.patch", directory),
                {
                    "id": "a_patch",
                    "order": 1,
                    "path": str((directory / "a.patch").resolve()),
                    "sha256": source_inventory.sha256(directory / "a.patch"),
                },
            )

    def test_a_manifest_naming_retired_patches_is_refused_with_each_id(self):
        directory = source_inventory.CUGEO_GEOMETRY_CUDF_PATCH_DIRECTORY
        identifier, paths = next(iter(source_inventory.load_patch_set(directory).items()))
        retired = [
            "cudf_26_12_configurable_install_rpath",
            "cudf_26_12_concatenate_initcheck_initialization",
        ]
        self.assertFalse(set(retired) & set(source_inventory.load_patch_set(directory)))
        records = [
            {
                "id": identifier,
                "order": 1,
                "path": f"backends/cudf/patches/{paths[0].name}",
                "sha256": source_inventory.sha256(paths[0]),
            },
            *(
                {"id": name, "order": order, "path": f"backends/cudf/patches/{name}.patch",
                 "sha256": "a" * 64}
                for order, name in enumerate(retired, 2)
            ),
        ]
        with tempfile.TemporaryDirectory() as temporary:
            manifest = Path(temporary) / "manifest.json"
            manifest.write_text(json.dumps({"kind": "spatial-cudf-phase0-candidate-manifest",
                "schema": source_inventory.MANIFEST_IDENTITIES["phase0"],
                "sources_and_patches": {"applied_patches": records}}))
            with self.assertRaises(ValueError) as refused:
                source_inventory.resolve_manifest_patches(manifest, directory)
        message = str(refused.exception)
        named = message.split(" does not hold: ", 1)[1].split("; ", 1)[0].split(", ")
        self.assertEqual(named, retired)
        self.assertTrue(message.endswith("; rebuild the dependency closure from the current patch set"))

    def test_patch_record_in_the_library_is_library_relative(self):
        directory = source_inventory.CUGEO_GEOMETRY_CUDF_PATCH_DIRECTORY
        identifier, paths = next(iter(source_inventory.load_patch_set(directory).items()))
        record = source_inventory.patch_record(identifier, 1, paths[0], directory)
        self.assertEqual(record["path"], f"backends/cudf/patches/{paths[0].name}")


if __name__ == "__main__":
    unittest.main()
