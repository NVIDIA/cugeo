# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier checks of the shared reference fixture model (tools/oracle_manifest.py): a sealed fixture
passes its offline check, and each departure from its manifest is refused by the part it names."""
from __future__ import annotations

import json
import math
import contextlib
import io
import shutil
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pyarrow as pa

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import oracle_manifest  # noqa: E402
import oracle_support  # noqa: E402

RECORDED = json.loads((ROOT / "crates/execution/tests/fixtures/qual-order/manifest.json").read_text())


class OracleManifestTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.fixture = self.root / "fixture"
        self.fixture.mkdir()
        (self.fixture / "case.sql").write_text("SELECT 1\n")
        (self.fixture / "case.tsv").write_text("1\n")
        (self.root / "shared.parquet").write_bytes(b"input")
        patched = mock.patch.object(oracle_manifest, "ROOT", self.root)
        patched.start()
        self.addCleanup(patched.stop)
        self.manifest = self.seal({"generator": "tools/probe_fixture.py"})

    def seal(self, fields: dict, capture: str | None = "SELECT 1\n") -> dict:
        manifest = {**fields, "reference": dict(RECORDED["reference"]),
                    "input_sha256": oracle_manifest.input_digests(["shared.parquet"])}
        return json.loads(oracle_manifest.seal(self.fixture, manifest, capture=capture))

    def check(self, manifest: dict | None = None, **options) -> None:
        options = {"inputs": ["shared.parquet"], "rendered": {"case.sql": b"SELECT 1\n"},
                   "fields": {"generator": "tools/probe_fixture.py"}, "capture": "SELECT 1\n", **options}
        oracle_manifest.check(self.fixture, self.manifest if manifest is None else manifest, **options)

    def refused(self, part: str, manifest: dict | None = None, **options) -> None:
        with self.assertRaises(oracle_manifest.StoredOracleError) as raised:
            self.check(manifest, **options)
        self.assertTrue(str(raised.exception).startswith(part), str(raised.exception))

    def changed(self, edit) -> dict:
        manifest = json.loads(json.dumps(self.manifest))
        edit(manifest)
        return manifest

    def test_a_sealed_fixture_passes_and_records_every_stored_file(self) -> None:
        self.assertEqual(set(self.manifest["sha256"]), {"case.sql", "case.tsv"})
        self.check()

    def test_derived_input_cannot_replace_a_captured_reference(self) -> None:
        manifest = dict(self.manifest)
        manifest.pop("reference")
        manifest["derived_from"] = dict(manifest["input_sha256"])
        manifest = json.loads(oracle_manifest.encode(manifest))
        identity = mock.Mock()
        self.refused("reference identity", manifest, fields=None)
        self.refused("reference identity", manifest, fields=None, identity=identity)
        identity.assert_not_called()

    def test_a_changed_stored_file_or_outside_input_is_refused(self) -> None:
        for path in (self.fixture / "case.sql", self.fixture / "case.tsv", self.root / "shared.parquet"):
            with self.subTest(path=path.name):
                original = path.read_bytes()
                path.write_bytes(original + b" ")
                self.refused("stored files")
                path.write_bytes(original)
                self.check()

    def test_resealed_external_environment_is_refused_by_fixture_check(self) -> None:
        capture = ROOT / 'tests/fixtures/transform-accuracy'
        environment = json.loads((capture / 'capture-environment.json').read_bytes())
        identity = {**RECORDED["reference"], "build": environment["recipe_tag"],
                    "data_directory": environment["data_directory"], "initdb": environment["initdb"]}
        for changes in ({}, {'image_id': 'sha256:' + '0' * 64}, {'network': 'bridge'},
                        {'data_directory': '/foreign-cluster',
                         'initdb': 'initdb -D /foreign-cluster --locale=en_US.UTF-8 --encoding=UTF8'}):
            value = {**environment, **changes}
            raw = json.dumps(value).encode()
            (self.root / 'capture-environment.json').write_bytes(raw)
            manifest = json.loads(json.dumps(self.manifest))
            manifest['reference'] = {**identity, **{key: value[key] for key in ('data_directory', 'initdb')}}
            manifest['input_sha256']['capture-environment.json'] = oracle_manifest.digest(raw)
            manifest = json.loads(oracle_manifest.encode(manifest))
            with self.subTest(changes=changes):
                options = {'inputs': ['shared.parquet', 'capture-environment.json']}
                if changes:
                    self.refused('reference identity', manifest, **options)
                else:
                    self.check(manifest, **options)

    def test_missing_extra_and_malformed_records_are_refused(self) -> None:
        records = {
            "no sha256": lambda m: m.pop("sha256"),
            "empty sha256": lambda m: m.update(sha256={}),
            "unstored record": lambda m: m["sha256"].update({"other.tsv": "0" * 64}),
            "unrecorded file": lambda m: m["sha256"].pop("case.tsv"),
            "escaping name": lambda m: m["sha256"].update({"../case.sql": m["sha256"].pop("case.sql")}),
            "malformed digest": lambda m: m["sha256"].update({"case.sql": "x"}),
            "no input record": lambda m: m.pop("input_sha256"),
        }
        for name, edit in records.items():
            with self.subTest(record=name):
                self.refused("stored files", self.changed(edit))
        self.refused("stored files", inputs=())

    def test_a_file_no_record_names_is_refused_unless_declared(self) -> None:
        (self.fixture / "README.md").write_text("notes\n")
        self.refused("stored files")
        self.refused("stored files", names={"case.sql", "case.tsv"})
        self.check(unrecorded={"README.md"})
        self.check(names={"case.sql", "case.tsv"}, unrecorded=None)

    def test_a_nested_fixture_is_not_a_stored_file(self) -> None:
        nested = self.fixture / "nested"
        nested.mkdir()
        (nested / "case.tsv").write_text("2\n")
        self.refused("stored files")
        (nested / "manifest.json").write_text("{}\n")
        self.assertEqual(oracle_manifest.stored(self.fixture), {"case.sql", "case.tsv"})
        self.check()

    def test_an_identity_other_than_the_pin_or_a_known_build_is_refused(self) -> None:
        identities = {
            "absent": lambda m: m.pop("reference"),
            "version string": lambda m: m.update(reference="18.6 3.6.4"),
            "missing field": lambda m: m["reference"].pop("build"),
            "drifted version": lambda m: m["reference"].update(postgis="3.6.3 94d984b"),
            "unknown build": lambda m: m["reference"].update(build="postgis/postgis:latest"),
            "unrecorded tag": lambda m: m["reference"].update(build=oracle_manifest.RECORDED_BUILD[:-16] + "0" * 16),
            "other pin image": lambda m: m["reference"].update(pin_image="postgis/postgis@sha256:" + "0" * 64),
            "recorded local image id": lambda m: m["reference"].update(
                image="sha256:" + "a" * 64, pinned_image="sha256:" + "a" * 64),
            "other initdb": lambda m: m["reference"].update(initdb="--locale=en_US.UTF-8"),
        }
        for name, edit in identities.items():
            with self.subTest(identity=name):
                self.refused("reference identity", self.resealed(edit))

    def test_the_pin_check_names_each_compared_field_and_the_recorded_identity_passes(self) -> None:
        oracle_manifest.check_identity(RECORDED["reference"])
        self.assertEqual(set(RECORDED["reference"]), set(oracle_manifest.IDENTITY))
        self.assertEqual(set(oracle_manifest.PIN), set(oracle_manifest.NOT_COMPARED) | set(oracle_manifest.COMPARED))
        for field in oracle_manifest.OBSERVED:
            with self.subTest(field=field), self.assertRaises(oracle_manifest.StoredOracleError):
                oracle_manifest.check_identity({**RECORDED["reference"], field: "other"})

    def test_check_pin_refuses_a_pin_with_an_unknown_field_or_without_a_compared_field(self) -> None:
        recorded = RECORDED["reference"]
        oracle_manifest.check_pin(recorded)
        with self.assertRaisesRegex(oracle_manifest.StoredOracleError, "new_field: the pin records a field"):
            oracle_manifest.check_pin(recorded, {**oracle_manifest.PIN, "new_field": "x"})
        for field in oracle_manifest.COMPARED:
            with self.subTest(field=field):
                pin = {key: value for key, value in oracle_manifest.PIN.items() if key != field}
                with self.assertRaisesRegex(oracle_manifest.StoredOracleError, f"{field}: the pin records no value"):
                    oracle_manifest.check_pin(recorded, pin)

    def test_the_pinned_digest_and_the_recorded_tag_are_the_accepted_builds(self) -> None:
        self.assertEqual(oracle_manifest.builds(), (oracle_manifest.PIN["image"], oracle_manifest.RECORDED_BUILD))
        for build in oracle_manifest.builds():
            with self.subTest(build=build):
                self.check(self.resealed(lambda m: m["reference"].update(build=build)))

    def resealed(self, edit) -> dict:
        """The manifest after `edit`, re-encoded as a manifest file."""
        return json.loads(oracle_manifest.encode(self.changed(edit)))

    def test_an_edited_manifest_field_fails_the_generator_comparison(self) -> None:
        self.manifest = self.seal({"generator": "tools/probe_fixture.py",
                                   "cases": [{"name": "a", "sqlstate": "22023", "rows": 3}]})
        fields = {"generator": "tools/probe_fixture.py", "cases": self.manifest["cases"]}
        self.check(fields=fields)
        self.check(json.loads(json.dumps(self.manifest, indent=4)), fields=fields)
        edits = {
            "answer leaf": lambda m: m["cases"][0].update(sqlstate="22P02"),
            "count leaf": lambda m: m["cases"][0].update(rows=4),
            "added field": lambda m: m.update(columns=["a"]),
            "removed field": lambda m: m.pop("cases"),
        }
        for name, edit in edits.items():
            with self.subTest(edit=name):
                self.refused("rendered files: manifest.json fields differ from the generator", self.changed(edit),
                             fields=fields)

    def test_capture_sql_is_recorded_and_compared_in_both_directions(self) -> None:
        self.refused("rendered files: the capture SQL differs", capture="SELECT 2\n")
        self.refused("rendered files: the manifest records capture SQL the generator does not render", capture=None)
        unrecorded = self.seal({"generator": "tools/probe_fixture.py"}, capture=None)
        self.assertNotIn("capture_sha256", unrecorded)
        self.refused("rendered files: the manifest records no capture SQL", unrecorded)
        self.check(unrecorded, capture=None)
        self.refused("rendered files: the capture SQL differs",
                     self.resealed(lambda m: m.update(capture_sha256=oracle_manifest.digest(b"SELECT 2\n"))))

    def test_a_capture_renderer_runs_only_after_the_stored_files_pass(self) -> None:
        def renderer() -> str:
            return (self.fixture / "case.sql").read_text()

        self.check(capture=renderer)
        self.refused("rendered files: the capture SQL differs", capture=lambda: "SELECT 2\n")
        (self.fixture / "case.sql").unlink()
        self.refused("stored files", capture=renderer, rendered={})

    def test_a_manifest_only_fixture_declares_that_it_stores_no_file(self) -> None:
        for name in ("case.sql", "case.tsv"):
            (self.fixture / name).unlink()
        manifest = json.loads(oracle_manifest.seal(
            self.fixture, {"generator": "tools/probe_fixture.py", "cases": [{"answer": 1}],
                           "reference": dict(RECORDED["reference"])}, (), capture="SELECT 1\n"))
        self.assertNotIn("sha256", manifest)
        oracle_manifest.check(self.fixture, manifest, names=(), capture="SELECT 1\n")
        with self.assertRaisesRegex(oracle_manifest.StoredOracleError, "^stored files: the manifest records no sha256"):
            oracle_manifest.check(self.fixture, manifest, capture="SELECT 1\n")
        recorded = dict(manifest, sha256={"case.tsv": "0" * 64})
        with self.assertRaisesRegex(oracle_manifest.StoredOracleError, "^stored files: the manifest records sha256"):
            oracle_manifest.check(self.fixture, recorded, names=(), capture="SELECT 1\n")
        edited = json.loads(json.dumps(manifest))
        edited["cases"][0]["answer"] = 2
        with self.assertRaisesRegex(oracle_manifest.StoredOracleError, "^rendered files: manifest.json fields differ"):
            oracle_manifest.check(self.fixture, edited, names=(), capture="SELECT 1\n",
                                  fields={"generator": "tools/probe_fixture.py", "cases": [{"answer": 1}]})


    def test_a_stored_table_is_compared_by_value_before_the_capture_renders(self) -> None:
        import pyarrow.parquet as pq

        table = pa.table({"id": pa.array([1, 2], pa.int64())})
        pq.write_table(table, self.fixture / "t.parquet", compression="ZSTD")
        manifest = self.seal({"generator": "tools/probe_fixture.py"})
        self.check(manifest, tables={"t.parquet": table})

        def renderer() -> str:
            raise AssertionError("the capture rendered before the stored table passed")

        changed = pa.table({"id": pa.array([1, 3], pa.int64())})
        self.refused("rendered files: t.parquet differs in value", manifest, tables={"t.parquet": changed},
                     capture=renderer)
        self.refused("rendered files: absent.parquet is not recorded", manifest, tables={"absent.parquet": table})

    def test_sql_or_fields_the_generator_renders_otherwise_are_refused(self) -> None:
        self.refused("rendered files", rendered={"case.sql": b"SELECT 2\n"})
        self.refused("rendered files", rendered={"absent.sql": b"SELECT 1\n"})
        self.refused("rendered files", fields={"generator": "tools/other_fixture.py"})
        self.refused("rendered files", fields={"generator": "tools/probe_fixture.py", "cases": []})


class SupportCheckTests(unittest.TestCase):
    """`oracle_support.check` refuses a file of the fixture directory that no manifest records."""

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        patch = mock.patch.object(oracle_manifest, "ROOT", self.root)
        patch.start()
        self.addCleanup(patch.stop)

    def run_mode(self, manifest: Path, names: tuple, **options) -> tuple[int, str]:
        fixtures = {manifest.parent / name: [name] for name in names}
        with contextlib.redirect_stderr(io.StringIO()) as stderr:
            status = oracle_support.check(manifest, "tools/probe.py", fixtures, lambda: "SELECT 1\n", **options)
        return status, stderr.getvalue()

    def generated(self, manifest: Path, names: tuple, **options) -> None:
        """Stores `names` and seals `manifest` for them."""
        manifest.parent.mkdir(exist_ok=True)
        for name in names:
            (manifest.parent / name).write_text("1\n")
        fixtures = {manifest.parent / name: [name] for name in names}
        fields = {**oracle_support.rendered_fields("tools/probe.py", fixtures),
                  "reference": dict(RECORDED["reference"])}
        manifest.write_bytes(oracle_manifest.seal(manifest.parent, fields, names, capture="SELECT 1\n"))
        self.assertEqual(self.run_mode(manifest, names, **options), (0, ""))

    def test_a_stray_file_in_a_directory_of_one_fixture_is_refused(self) -> None:
        manifest = self.root / "own" / oracle_manifest.MANIFEST
        self.generated(manifest, ("case.tsv",))
        for stray in ("stale.tsv", "nested/stale.tsv"):
            with self.subTest(stray=stray):
                path = manifest.parent / stray
                path.parent.mkdir(exist_ok=True)
                path.write_text("1\n")
                status, error = self.run_mode(manifest, ("case.tsv",))
                self.assertEqual(status, 1)
                self.assertIn(f"'{stray}'", error)
                self.assertIn("not recorded", error)
                path.unlink()
                self.assertEqual(self.run_mode(manifest, ("case.tsv",)), (0, ""))

    def test_a_shared_directory_checks_each_manifest_and_refuses_a_file_none_records(self) -> None:
        first, second = self.root / "shared" / "a-manifest.json", self.root / "shared" / "b-manifest.json"
        self.generated(first, ("a.tsv",))
        self.generated(second, ("b.tsv",))
        self.assertEqual(self.run_mode(first, ("a.tsv",)), (0, ""))
        (first.parent / "stray.tsv").write_text("1\n")
        for manifest, names in ((first, ("a.tsv",)), (second, ("b.tsv",))):
            with self.subTest(manifest=manifest.name):
                status, error = self.run_mode(manifest, names)
                self.assertEqual(status, 1)
                self.assertIn("['stray.tsv']", error)
                self.assertEqual(self.run_mode(manifest, names, unrecorded=frozenset({"stray.tsv"})),
                                 (0, ""))
                self.assertEqual(self.run_mode(manifest, names, unrecorded=None), (0, ""))
        (first.parent / "a.tsv").write_text("changed\n")
        self.assertEqual(self.run_mode(first, ("a.tsv",), unrecorded=None)[0], 1)
        self.assertEqual(self.run_mode(second, ("b.tsv",), unrecorded=frozenset({"stray.tsv"})), (0, ""))

    def test_an_invalid_sibling_manifest_is_refused_by_name_and_hides_no_file(self) -> None:
        first, second = self.root / "shared" / "a-manifest.json", self.root / "shared" / "b-manifest.json"
        self.generated(first, ("a.tsv",))
        self.generated(second, ("b.tsv",))
        valid = json.loads(second.read_text())
        (first.parent / "stray.tsv").write_text("1\n")
        siblings = {
            "not JSON": "not json",
            "not an object": "[]",
            "null digest": json.dumps({**valid, "sha256": {**valid["sha256"], "stray.tsv": None}}),
            "short digest": json.dumps({**valid, "sha256": {**valid["sha256"], "stray.tsv": "0"}}),
            "escaping name": json.dumps({**valid, "sha256": {"../stray.tsv": "0" * 64}}),
            "empty record": json.dumps({**valid, "sha256": {}}),
            "record not a map": json.dumps({**valid, "sha256": ["stray.tsv"]}),
        }
        for label, text in siblings.items():
            with self.subTest(sibling=label):
                second.write_text(text)
                status, error = self.run_mode(first, ("a.tsv",))
                self.assertEqual(status, 1)
                self.assertIn("sibling manifest b-manifest.json", error)
        second.unlink()
        second.mkdir()
        self.assertEqual(self.run_mode(first, ("a.tsv",))[0], 1)
        second.rmdir()
        second.write_text(json.dumps({key: value for key, value in valid.items() if key != "sha256"}))
        status, error = self.run_mode(first, ("a.tsv",))
        self.assertEqual((status, "['b.tsv', 'stray.tsv']" in error), (1, True))


class CheckTableTests(unittest.TestCase):
    """`check_table` compares a stored table with the generator's by value, bit for bit."""

    def table(self, x=1.5, stamp=1_000) -> pa.Table:
        return pa.table({"id": pa.array([1, 2], pa.int64()), "x": pa.array([x, 2.0], pa.float64()),
                         "at": pa.array([stamp, None], pa.timestamp("us")),
                         "tags": pa.array([["a"], None], pa.list_(pa.string()))})

    def test_an_equal_table_passes_and_each_value_change_is_refused(self) -> None:
        oracle_manifest.check_table("t.parquet", self.table(), self.table())
        nan = struct.unpack("<d", struct.pack("<Q", 0x7FF8000000000001))[0]
        changes = {
            "signed zero": (self.table(x=0.0), self.table(x=-0.0)),
            "NaN payload": (self.table(x=math.nan), self.table(x=nan)),
            "one tick": (self.table(stamp=1_000), self.table(stamp=1_001)),
            "schema metadata": (self.table(), self.table().replace_schema_metadata({b"k": b"v"})),
            "row order": (self.table(), self.table().take([1, 0])),
            "nested value": (self.table(), self.table().set_column(3, "tags", pa.array([["b"], None], pa.list_(pa.string())))),
        }
        for name, (stored, generated) in changes.items():
            with self.subTest(change=name):
                self.assertFalse(oracle_manifest.same_table(stored, generated))
                with self.assertRaisesRegex(oracle_manifest.StoredOracleError, "^rendered files: t.parquet differs in value"):
                    oracle_manifest.check_table("t.parquet", stored, generated)

    def test_a_generated_input_with_one_changed_value_fails_its_fixture(self) -> None:
        import cudf_attribute_file_fixture as cudf_attributes
        stored = cudf_attributes.read_table()
        oracle_manifest.check_table("values.parquet", stored, cudf_attributes.table())
        ids = stored.column("id").to_pylist()
        changed = stored.set_column(0, stored.schema.field(0), pa.array([999, *ids[1:]], stored.schema.field(0).type))
        self.assertTrue(changed.schema.equals(stored.schema, check_metadata=True))
        with self.assertRaisesRegex(oracle_manifest.StoredOracleError, "values.parquet differs in value"):
            oracle_manifest.check_table("values.parquet", changed, cudf_attributes.table())


if __name__ == "__main__":
    unittest.main()
