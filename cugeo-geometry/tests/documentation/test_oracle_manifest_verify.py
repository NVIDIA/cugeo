# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier checks of `tools/oracle_manifest.py verify`, the offline check of every stored oracle: a
sealed tree passes, and each deliberate violation (a changed byte, a missing provenance field, an
unsealed file, an empty authorship, a symbolic link, no manifest read) fails the run and names its part and the file it
concerns."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests/qualification"))
import pre_commit_selection  # noqa: E402

TOOL = ROOT / "tools/oracle_manifest.py"
IDENTITY = json.loads((ROOT / "crates/execution/tests/fixtures/qual-order/manifest.json").read_text())["reference"]
GDAL = {"gdal": "3.12.4", "driver": "OpenFileGDB", "artifacts": {"libgdal.so": "0" * 64}}
SHAPELY = {"shapely": "2.1.2", "geos": "3.13.1", "artifacts": {"libgeos.so": "0" * 64}}
EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
MARKERS = ("reference", "reference_pin", "gdal", "authorship", "generator", "sha256", "input_sha256", "capture_sha256",
           "derived_from", "hand_built")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def external_identity(environment: dict) -> dict:
    return {**IDENTITY, "build": environment["recipe_tag"],
            "data_directory": environment["data_directory"], "initdb": environment["initdb"]}


class VerifyTests(unittest.TestCase):
    """A tree with an owned fixture directory holding a nested fixture, a manifest in a shared directory
    that reads an outside input, and a fixture whose answers are its manifest's fields."""

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        outside = tempfile.TemporaryDirectory()
        self.addCleanup(outside.cleanup)
        self.outside = Path(outside.name)
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        self.write("fixtures/case/case.sql", b"SELECT 1\n")
        self.write("fixtures/case/case.tsv", b"1\n")
        self.write("fixtures/case/nested/rows.tsv", b"2\n")
        self.write("fixtures/shared/rows.tsv", b"3\n")
        self.write("inputs/shared.parquet", b"input")
        self.write("probe_fixture.py", b"")
        self.write("fixtures/case/manifest.json", self.manifest({"case.sql": b"SELECT 1\n", "case.tsv": b"1\n"}))
        self.write("fixtures/case/nested/manifest.json", self.manifest({"rows.tsv": b"2\n"}))
        self.write("fixtures/shared/rows-manifest.json", self.manifest(
            {"rows.tsv": b"3\n"}, input_sha256={"inputs/shared.parquet": sha256(b"input")}))
        self.write("fixtures/answers/manifest.json", self.manifest(None, answers=[1, 2]))

    def write(self, name: str, data: bytes) -> None:
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.unlink(missing_ok=True)
        path.write_bytes(data)
        subprocess.run(["git", "add", "--", name], cwd=self.root, check=True)

    def link(self, name: str) -> None:
        """Replaces the tracked file `name` with a tracked symbolic link to an untracked copy of its bytes
        outside the tree."""
        target = self.outside / name.replace("/", "_")
        target.write_bytes((self.root / name).read_bytes())
        (self.root / name).unlink()
        (self.root / name).symlink_to(target)
        subprocess.run(["git", "add", "--", name], cwd=self.root, check=True)

    @staticmethod
    def manifest(files: dict | None, **fields) -> bytes:
        manifest = {"authorship": "cuGeo-authored", "generator": "probe_fixture.py", "reference": dict(IDENTITY),
                    **fields}
        if files is not None:
            manifest["sha256"] = {name: sha256(data) for name, data in files.items()}
        return json.dumps(manifest).encode()

    def edit(self, name: str, change) -> None:
        manifest = json.loads((self.root / name).read_bytes())
        change(manifest)
        self.write(name, json.dumps(manifest).encode())

    def verify(self, *paths: str, base: str | None = EMPTY_TREE) -> tuple[int, list[tuple[str, str, str]], str]:
        """Runs `verify`; `base` is the revision a full run also reads, the empty tree (no manifest) unless
        given, and None leaves the tool's default."""
        flag = ["--base", base] if base else []
        result = subprocess.run([sys.executable, str(TOOL), "verify", "--root", str(self.root), *flag, *paths],
                                capture_output=True, text=True, check=False, timeout=120)
        problems = [tuple(line.split(": ", 2)) for line in result.stderr.splitlines()]
        return result.returncode, problems, result.stdout

    def failed(self, manifest: str, part: str, names: str) -> None:
        status, problems, _ = self.verify()
        self.assertEqual(status, 1, problems)
        self.assertEqual([(m, p) for m, p, _ in problems], [(manifest, part)], problems)
        self.assertIn(names, problems[0][2])

    def test_a_sealed_tree_passes_and_reads_every_manifest(self) -> None:
        status, problems, summary = self.verify()
        self.assertEqual((status, problems), (0, []))
        self.assertIn("4 manifests, 0 failed", summary)

    def test_external_cluster_attestation_keeps_exact_pin_checks(self) -> None:
        import oracle_manifest
        capture = ROOT / 'tests/fixtures/transform-accuracy'
        environment = (capture / 'capture-environment.json').read_bytes()
        attestation = 'inputs/capture-environment.json'
        name = 'fixtures/case/manifest.json'
        self.write(attestation, environment)
        original = json.loads((self.root / name).read_bytes())
        original.update(reference=external_identity(json.loads(environment)),
                        input_sha256={attestation: sha256(environment)})
        for field, replacement in ((None, None), *((key, 'foreign') for key in oracle_manifest.IDENTITY),
                                   ('build', oracle_manifest.PIN['image']),
                                   ('data_directory', json.loads(environment)['data_directory'] + '/sub')):
            value = json.loads(json.dumps(original))
            if field is not None:
                value['reference'][field] = replacement
            self.write(name, oracle_manifest.encode(value))
            with self.subTest(field=field, replacement=replacement):
                status, problems, _ = self.verify()
                self.assertEqual(status, int(field is not None), problems)
                if field is not None:
                    self.assertEqual([(m, p) for m, p, _ in problems], [(name, 'provenance')])

    def test_external_cluster_requires_its_unique_intact_attestation(self) -> None:
        import oracle_manifest
        capture = ROOT / 'tests/fixtures/transform-accuracy'
        environment = (capture / 'capture-environment.json').read_bytes()
        name = 'fixtures/case/manifest.json'
        attestation = 'inputs/capture-environment.json'
        original = json.loads((self.root / name).read_bytes())
        original.update(reference=external_identity(json.loads(environment)),
                        input_sha256={attestation: sha256(environment)})
        for mutation in ('intact', 'omitted', 'corrupt', 'ambiguous', 'nonobject'):
            value = json.loads(json.dumps(original))
            self.write(attestation, environment)
            if mutation == 'omitted':
                value.pop('input_sha256')
            elif mutation == 'corrupt':
                self.write(attestation, environment + b' ')
            elif mutation == 'ambiguous':
                other = 'other/capture-environment.json'
                self.write(other, environment)
                value['input_sha256'][other] = sha256(environment)
            elif mutation == 'nonobject':
                self.write(attestation, b'null')
                value['input_sha256'][attestation] = sha256(b'null')
            self.write(name, oracle_manifest.encode(value))
            with self.subTest(mutation=mutation):
                status, problems, _ = self.verify()
                self.assertEqual(status, int(mutation != 'intact'), problems)
                if mutation != 'intact':
                    self.assertIn((name, 'provenance'), [(m, p) for m, p, _ in problems])

    def test_resealed_external_environment_must_match_the_approved_record(self) -> None:
        import oracle_manifest
        capture = ROOT / 'tests/fixtures/transform-accuracy'
        environment = json.loads((capture / 'capture-environment.json').read_bytes())
        name = 'fixtures/case/manifest.json'
        attestation = 'inputs/capture-environment.json'
        original = json.loads((self.root / name).read_bytes())
        edits = {key: 'foreign' for key in environment}
        edits.update(image_id='sha256:' + '0' * 64, network='bridge', listen_addresses='*',
                     proj_network='ON', data_directory='/foreign-cluster',
                     initdb='initdb -D /foreign-cluster --locale=en_US.UTF-8 --encoding=UTF8')
        for field in (None, *edits, 'extra_key', 'missing_key'):
            value = json.loads(json.dumps(original))
            value['reference'] = external_identity(environment)
            changed = dict(environment)
            if field == 'extra_key':
                changed['extra'] = 'not an approved field'
            elif field == 'missing_key':
                del changed['producer']
            elif field is not None:
                changed[field] = edits[field]
                if field in ('data_directory', 'initdb'):
                    changed.update({key: edits[key] for key in ('data_directory', 'initdb')})
                for key, target in (('recipe_tag', 'build'), ('data_directory', 'data_directory'),
                                    ('initdb', 'initdb')):
                    value['reference'][target] = changed[key]
            raw = json.dumps(changed).encode()
            self.write(attestation, raw)
            value['input_sha256'] = {attestation: sha256(raw)}
            self.write(name, oracle_manifest.encode(value))
            with self.subTest(field=field):
                status, problems, _ = self.verify()
                self.assertEqual(status, int(field is not None), problems)
                if field is not None:
                    self.assertEqual([(m, p) for m, p, _ in problems], [(name, 'provenance')])

    def test_a_flipped_byte_in_a_stored_file_or_an_input_fails(self) -> None:
        for name, manifest in (("fixtures/case/case.tsv", "fixtures/case/manifest.json"),
                               ("fixtures/case/nested/rows.tsv", "fixtures/case/nested/manifest.json"),
                               ("inputs/shared.parquet", "fixtures/shared/rows-manifest.json")):
            with self.subTest(name=name):
                original = (self.root / name).read_bytes()
                self.write(name, bytes([original[0] ^ 1]) + original[1:])
                self.failed(manifest, "stored files", name)
                self.write(name, original)

    def test_a_recorded_file_git_does_not_track_fails(self) -> None:
        subprocess.run(["git", "rm", "-q", "--cached", "--", "fixtures/case/case.sql"], cwd=self.root, check=True)
        self.failed("fixtures/case/manifest.json", "stored files", "fixtures/case/case.sql")

    def test_a_missing_or_malformed_provenance_field_fails(self) -> None:
        name = "fixtures/shared/rows-manifest.json"
        edits = {
            "authorship empty": lambda m: m.update(authorship=""),
            "generator": lambda m: m.update(generator=""),
            "pin_image": lambda m: m["reference"].pop("pin_image"),
            "proj": lambda m: m["reference"].update(proj=None),
            "server_version": lambda m: m["reference"].update(server_version=""),
            "image digest": lambda m: m["reference"].update(pin_image="postgis/postgis:18"),
            "postgis drift": lambda m: m["reference"].update(postgis="3.6.3 0000000"),
            "build drift": lambda m: m["reference"].update(build="postgis/postgis:latest"),
            "initdb drift": lambda m: m["reference"].update(initdb="--locale=en_US.UTF-8"),
            "reference": lambda m: m.pop("reference"),
            "engine": lambda m: m["reference"].update(GDAL),
            "driver": lambda m: m.update(reference={**GDAL, "driver": ""}),
            "artifacts": lambda m: m.update(reference={**GDAL, "artifacts": {"libgdal.so": "x"}}),
            "generator whitespace": lambda m: m.update(generator=" \t\n"),
            "authorship whitespace": lambda m: m.update(authorship="  "),
            "server_version whitespace": lambda m: m["reference"].update(server_version=" \n"),
            "driver whitespace": lambda m: m.update(reference={**GDAL, "driver": "  "}),
            "gdal whitespace": lambda m: m.update(reference={**GDAL, "gdal": "\t"}),
            "artifacts empty": lambda m: m.update(reference={**GDAL, "artifacts": {}}),
            "geos": lambda m: m.update(reference={**SHAPELY, "geos": ""}),
            "artifacts of shapely": lambda m: m.update(reference={**SHAPELY, "artifacts": {"libgeos.so": "x"}}),
        }
        for field, change in edits.items():
            with self.subTest(field=field):
                original = (self.root / name).read_bytes()
                self.edit(name, change)
                self.failed(name, "provenance", field.split()[0])
                self.write(name, original)

    def test_a_manifest_without_authorship_is_project_authored_and_one_naming_a_dataset_passes(self) -> None:
        name = "fixtures/shared/rows-manifest.json"
        for change in (lambda m: m.pop("authorship"), lambda m: m.update(authorship="a named public dataset")):
            self.edit(name, change)
            self.assertEqual(self.verify()[:2], (0, []))
        self.edit(name, lambda m: m.update(authorship=7))
        self.failed(name, "provenance", "authorship")

    def test_paths_limit_the_check_to_the_manifests_they_touch(self) -> None:
        self.edit("fixtures/case/manifest.json", lambda m: m.update(generator=""))
        self.edit("fixtures/shared/rows-manifest.json", lambda m: m["reference"].pop("proj"))
        self.write("fixtures/case/nested/rows.tsv", b"changed\n")
        broken = {
            "fixtures/case/manifest.json": ("fixtures/case/manifest.json", "fixtures/case/case.sql"),
            "fixtures/shared/rows-manifest.json": ("fixtures/shared/rows-manifest.json", "fixtures/shared/rows.tsv",
                                                   "inputs/shared.parquet"),
            "fixtures/case/nested/manifest.json": ("fixtures/case/nested/rows.tsv",),
        }
        for manifest, touching in broken.items():
            for path in touching:
                with self.subTest(manifest=manifest, path=path):
                    status, problems, _ = self.verify(path)
                    self.assertEqual((status, {m for m, _, _ in problems}), (1, {manifest}), problems)
        for path in ("fixtures/answers/manifest.json", "README.md", "fixtures/missing.tsv"):
            with self.subTest(untouched=path):
                self.assertEqual(self.verify(path)[:2], (0, []))
        status, problems, _ = self.verify("fixtures/case/case.tsv", "fixtures/shared/rows.tsv")
        self.assertEqual({m for m, _, _ in problems}, {"fixtures/case/manifest.json",
                                                       "fixtures/shared/rows-manifest.json"})

    def test_paths_never_hide_that_no_manifest_was_read(self) -> None:
        for name in ("fixtures/case/manifest.json", "fixtures/case/nested/manifest.json",
                     "fixtures/shared/rows-manifest.json", "fixtures/answers/manifest.json"):
            subprocess.run(["git", "rm", "-q", "-f", "--", name], cwd=self.root, check=True)
        status, problems, _ = self.verify("fixtures/case/case.tsv")
        self.assertEqual((status, [p for _, p, _ in problems]), (1, ["manifests"]))

    def seal_data(self, directory: str, manifest: str, name: str, data: dict) -> str:
        """Stores `data`, a JSON file that holds a marker key, in `directory` and records it in `manifest`."""
        raw = json.dumps(data).encode()
        self.write(f"{directory}/{name}", raw)
        self.edit(manifest, lambda m: m.setdefault("sha256", {}).update({name: sha256(raw)}))
        return f"{directory}/{name}"

    def commit(self) -> None:
        subprocess.run(["git", "-c", "user.name=probe", "-c", "user.email=probe@example.com", "commit", "-q", "-m",
                        "base"], cwd=self.root, check=True)

    def remove(self, name: str) -> None:
        subprocess.run(["git", "rm", "-q", "-f", "--", name], cwd=self.root, check=True)

    def test_a_deleted_nested_manifest_makes_its_parent_the_owner_of_its_files(self) -> None:
        self.commit()
        self.remove("fixtures/case/nested/manifest.json")
        self.failed("fixtures/case/manifest.json", "unsealed", "nested/rows.tsv")
        status, problems, _ = self.verify("fixtures/case/nested/manifest.json")
        self.assertEqual((status, [(m, p) for m, p, _ in problems]), (1, [("fixtures/case/manifest.json", "unsealed")]))

    def test_a_manifest_that_stops_recording_a_sealed_json_file_fails_when_it_owns_the_directory(self) -> None:
        manifest = "fixtures/case/manifest.json"
        data = self.seal_data("fixtures/case", manifest, "data.json", {"reference": "x"})
        self.assertEqual(self.verify(manifest)[:2], (0, []))
        self.edit(manifest, lambda m: m["sha256"].pop("data.json"))
        status, problems, _ = self.verify(manifest)
        self.assertEqual(status, 1)
        self.assertEqual({(m, p) for m, p, _ in problems}, {(manifest, "unsealed")}, problems)
        self.assertIn(data, problems[0][2])

    def test_deleting_the_manifest_that_sealed_a_json_file_fails_the_file(self) -> None:
        manifest = "fixtures/shared/rows-manifest.json"
        data = self.seal_data("fixtures/shared", manifest, "answers.json", {"reference": "x"})
        self.assertEqual(self.verify(data)[:2], (0, []))
        self.commit()
        self.remove(manifest)
        status, problems, _ = self.verify(manifest)
        self.assertEqual(status, 1)
        self.assertEqual({m for m, _, _ in problems}, {data}, problems)
        self.assertIn(("provenance", "records no generator"), {(p, d) for _, p, d in problems})

    def test_deleting_a_manifest_that_sealed_a_json_file_in_a_subdirectory_fails_the_file(self) -> None:
        manifest = "fixtures/shared/rows-manifest.json"
        data = self.seal_data("fixtures/shared", manifest, "sub/answers.json", {"reference": "x"})
        self.commit()
        self.remove(manifest)
        status, problems, _ = self.verify(manifest)
        self.assertEqual((status, {m for m, _, _ in problems}), (1, {data}), problems)

    def test_deleting_a_file_that_no_manifest_sealed_selects_no_manifest_beside_it(self) -> None:
        self.write("fixtures/shared/notes.md", b"notes\n")
        self.write("fixtures/shared/other.json", b"{}")
        self.edit("fixtures/shared/rows-manifest.json", lambda m: m.update(generator=""))
        self.commit()
        self.assertEqual(self.verify("fixtures/shared/rows-manifest.json")[0], 1)
        for name in ("fixtures/shared/notes.md", "fixtures/shared/other.json"):
            with self.subTest(name=name):
                self.remove(name)
                self.assertEqual(self.verify(name)[:2], (0, []))

    def head(self) -> str:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.root, capture_output=True, text=True,
                              check=True).stdout.strip()

    def test_a_manifest_the_base_had_and_the_tree_lost_fails_while_a_file_it_sealed_stays(self) -> None:
        self.commit()
        base = self.head()
        for manifest, kept in (("fixtures/shared/rows-manifest.json", "fixtures/shared/rows.tsv"),
                               ("fixtures/case/manifest.json", "fixtures/case/case.sql")):
            with self.subTest(manifest=manifest):
                self.remove(manifest)
                self.commit()
                status, problems, _ = self.verify(base=base)
                self.assertEqual((status, [(m, p) for m, p, _ in problems]), (1, [(manifest, "manifests")]), problems)
                self.assertIn(kept, problems[0][2])
                subprocess.run(["git", "reset", "-q", "--hard", base], cwd=self.root, check=True)

    def test_a_fixture_deleted_with_all_its_files_passes(self) -> None:
        self.commit()
        base = self.head()
        for name in ("fixtures/shared/rows-manifest.json", "fixtures/shared/rows.tsv"):
            self.remove(name)
        self.commit()
        status, problems, summary = self.verify(base=base)
        self.assertEqual((status, problems), (0, []))
        self.assertIn("3 manifests, 0 failed", summary)

    def test_deleting_a_sealed_data_file_that_seals_files_of_its_own_is_no_lost_manifest(self) -> None:
        manifest = "fixtures/shared/rows-manifest.json"
        data = self.seal_data("fixtures/shared", manifest, "data.json",
                              {"reference": "x", "sha256": {"rows.tsv": sha256(b"3\n")}})
        self.commit()
        base = self.head()
        self.remove(data)
        self.edit(manifest, lambda m: m["sha256"].pop("data.json"))
        self.commit()
        status, problems, summary = self.verify(base=base)
        self.assertEqual((status, problems), (0, []))
        self.assertIn("4 manifests, 0 failed", summary)

    def test_a_base_that_cannot_be_read_fails_closed(self) -> None:
        self.commit()
        self.assertEqual(self.verify(base="HEAD")[:2], (0, []))
        self.assertEqual(self.verify(base=None)[:2], (0, []))
        self.write("unrelated.txt", b"second commit")
        self.commit()
        for base in ("no-such-revision", None):
            with self.subTest(base=base):
                status, problems, _ = self.verify(base=base)
                self.assertEqual((status, [(m, p) for m, p, _ in problems]), (1, [(".", "manifests")]), problems)

    def test_a_deleted_json_file_that_head_cannot_supply_fails_closed(self) -> None:
        status, problems, _ = self.verify("fixtures/gone.json")
        self.assertEqual((status, [(m, p) for m, p, _ in problems]), (1, [("fixtures/gone.json", "manifests")]))
        self.assertIn("HEAD", problems[0][2])

    def test_a_staged_unreadable_or_linked_json_file_fails_and_an_unnamed_one_does_not_count(self) -> None:
        self.write("fixtures/broken.json", b"{")
        self.write("fixtures/linked.json", b"{}")
        self.link("fixtures/linked.json")
        for path, detail in (("fixtures/broken.json", "JSON"), ("fixtures/linked.json", "symbolic")):
            with self.subTest(path=path):
                status, problems, _ = self.verify(path)
                self.assertEqual((status, [(m, p) for m, p, _ in problems]), (1, [(path, "manifests")]))
                self.assertIn(detail, problems[0][2])
        self.assertEqual(self.verify("fixtures/case/case.sql")[:2], (0, []))

    def test_a_sealed_json_file_that_holds_a_marker_is_checked_through_its_owner(self) -> None:
        manifest = "fixtures/case/manifest.json"
        data = self.seal_data("fixtures/case", manifest, "data.json", {"reference": "x"})
        self.assertEqual(self.verify()[:2], (0, []))
        self.write(data, b'{"reference": "y"}')
        self.failed(manifest, "stored files", "data.json")

    def test_the_digests_a_sealed_json_file_records_itself_are_still_checked(self) -> None:
        manifest = "fixtures/case/manifest.json"
        data = self.seal_data("fixtures/case", manifest, "data.json",
                              {"reference": "x", "input_sha256": {"inputs/shared.parquet": "0" * 64}})
        for paths in ((), (data,)):
            with self.subTest(paths=paths):
                _, problems, _ = self.verify(*paths)
                self.assertEqual({(m, p) for m, p, _ in problems}, {(data, "stored files")}, problems)
                self.assertIn("inputs/shared.parquet", problems[0][2])

    def test_two_manifests_that_record_each_other_are_both_checked(self) -> None:
        for name in ("a", "b"):
            other = "b" if name == "a" else "a"
            self.write(f"fixtures/pair/{name}-manifest.json", self.manifest(None, sha256={f"{other}-manifest.json": "0" * 64}))
        status, problems, _ = self.verify()
        self.assertEqual(status, 1)
        self.assertEqual({m for m, _, _ in problems}, {"fixtures/pair/a-manifest.json", "fixtures/pair/b-manifest.json"})

    def test_a_gdal_reference_records_its_own_identity(self) -> None:
        self.edit("fixtures/shared/rows-manifest.json", lambda m: m.update(reference=dict(GDAL)))
        status, problems, _ = self.verify()
        self.assertEqual((status, problems), (0, []))

    def test_a_shapely_reference_records_its_own_identity(self) -> None:
        self.edit("fixtures/shared/rows-manifest.json", lambda m: m.update(reference=dict(SHAPELY)))
        status, problems, _ = self.verify()
        self.assertEqual((status, problems), (0, []))

    def test_a_manifest_that_loses_its_reference_still_fails(self) -> None:
        self.edit("fixtures/case/manifest.json", lambda m: m.pop("reference"))
        self.write("fixtures/case/case.tsv", b"changed\n")
        status, problems, _ = self.verify()
        self.assertEqual(status, 1)
        self.assertEqual({(m, p) for m, p, _ in problems},
                         {("fixtures/case/manifest.json", "provenance"), ("fixtures/case/manifest.json", "stored files")})

    def test_a_json_file_holding_any_marker_is_a_manifest_unless_excluded(self) -> None:
        for key in MARKERS:
            with self.subTest(key=key):
                self.write("fixtures/other.json", json.dumps({key: "x"}).encode())
                status, problems, _ = self.verify()
                self.assertEqual(status, 1)
                self.assertIn("fixtures/other.json", {m for m, _, _ in problems})
        subprocess.run(["git", "rm", "-q", "-f", "--", "fixtures/other.json"], cwd=self.root, check=True)
        self.write("tools/spatialbench_generalization/schema-manifest.json", json.dumps({"generator": "x"}).encode())
        self.write("tools/ci_image/raster-reference.json", json.dumps({"gdal": "x"}).encode())
        county = "tools/spatialbench_generalization/cases/novel-dwithin/nv-dw-county-zone-count"
        for name in ("reference-defect", "witness-geometries", "witness-pairs"):
            self.write(f"{county}/{name}.raw.json", json.dumps({"reference": {"sql": "x"}}).encode())
        status, problems, summary = self.verify()
        self.assertEqual((status, problems), (0, []))
        self.assertIn("4 manifests", summary)

    def test_a_symbolic_link_to_untracked_bytes_fails(self) -> None:
        for name, manifest, part in (
                ("fixtures/case/case.tsv", "fixtures/case/manifest.json", "stored files"),
                ("inputs/shared.parquet", "fixtures/shared/rows-manifest.json", "stored files"),
                ("fixtures/shared/rows-manifest.json", "fixtures/shared/rows-manifest.json", "manifests")):
            with self.subTest(name=name):
                original = (self.root / name).read_bytes()
                self.link(name)
                self.failed(manifest, part, name if part == "stored files" else "symbolic")
                self.write(name, original)
        (self.outside / "inputs").mkdir()
        (self.outside / "inputs/shared.parquet").write_bytes(b"input")
        (self.root / "inputs/shared.parquet").unlink()
        (self.root / "inputs").rmdir()
        (self.root / "inputs").symlink_to(self.outside / "inputs")
        self.failed("fixtures/shared/rows-manifest.json", "stored files", "inputs/shared.parquet")

    def test_an_index_entry_of_mode_120000_is_a_link_whatever_the_working_tree_holds(self) -> None:
        for name, manifest, part in (
                ("fixtures/case/case.tsv", "fixtures/case/manifest.json", "stored files"),
                ("fixtures/shared/rows-manifest.json", "fixtures/shared/rows-manifest.json", "manifests")):
            with self.subTest(name=name):
                original = (self.root / name).read_bytes()
                blob = subprocess.run(["git", "hash-object", "-w", "--", name], cwd=self.root, check=True,
                                      capture_output=True, text=True).stdout.strip()
                subprocess.run(["git", "update-index", "--cacheinfo", f"120000,{blob},{name}"], cwd=self.root,
                               check=True)
                self.assertFalse((self.root / name).is_symlink())
                self.failed(manifest, part, name if part == "stored files" else "symbolic")
                self.write(name, original)
        self.assertEqual(self.verify()[:2], (0, []))

    def test_a_recorded_name_outside_its_directory_is_malformed(self) -> None:
        self.edit("fixtures/case/manifest.json", lambda m: m["sha256"].update({"../shared/rows.tsv": sha256(b"3\n")}))
        self.failed("fixtures/case/manifest.json", "stored files", "malformed")

    def test_missing_digest_records_fail(self) -> None:
        for name, key, change in (
                ("fixtures/shared/rows-manifest.json", "sha256", lambda m: m.update(sha256={})),
                ("fixtures/shared/rows-manifest.json", "sha256", lambda m: m.pop("sha256")),
                ("fixtures/case/manifest.json", "sha256", lambda m: m.update(sha256={})),
                ("fixtures/shared/rows-manifest.json", "input_sha256", lambda m: m.update(input_sha256={}))):
            with self.subTest(name=name, key=key):
                original = (self.root / name).read_bytes()
                self.edit(name, change)
                status, problems, _ = self.verify()
                self.assertEqual(status, 1)
                self.assertIn((name, "stored files", f"records no {key}"), problems)
                self.write(name, original)

    def test_an_unsealed_file_in_a_fixture_directory_fails(self) -> None:
        self.write("fixtures/case/README.md", b"notes\n")
        self.failed("fixtures/case/manifest.json", "unsealed", "fixtures/case/README.md")

    def test_a_file_beside_a_manifest_only_fixture_is_unsealed(self) -> None:
        self.write("fixtures/answers/extra.tsv", b"4\n")
        status, problems, _ = self.verify()
        self.assertEqual(status, 1)
        self.assertEqual({(m, p) for m, p, _ in problems},
                         {("fixtures/answers/manifest.json", "stored files"),
                          ("fixtures/answers/manifest.json", "unsealed")})

    def test_a_declared_readme_is_documentation_and_no_other_file_is(self) -> None:
        name = "fixtures/case/manifest.json"
        self.write("fixtures/case/README.md", b"notes\n")
        self.edit(name, lambda m: m.update(documentation=["README.md"]))
        self.assertEqual(self.verify()[:2], (0, []))
        for listed in (["case.tsv"], ["nested/README.md"], [], "README.md", ["../README.md"]):
            with self.subTest(listed=listed):
                self.edit(name, lambda m: m.update(documentation=listed))
                status, problems, _ = self.verify()
                self.assertEqual(status, 1)
                self.assertIn((name, "stored files"), {(m, p) for m, p, _ in problems}, problems)
        self.edit(name, lambda m: m.update(documentation=["README.md"]))
        self.edit(name, lambda m: m["sha256"].update({"README.md": sha256(b"notes\n")}))
        self.failed(name, "stored files", "also recorded")
        self.edit(name, lambda m: m["sha256"].pop("README.md"))
        self.write("fixtures/case/answers.tsv", b"5\n")
        self.edit(name, lambda m: m.update(documentation=["README.md", "answers.tsv"]))
        status, problems, _ = self.verify()
        self.assertEqual(status, 1)
        self.assertIn((name, "stored files", "documentation 'answers.tsv' is not a README.md under the fixture "
                       "directory"), problems)
        self.assertIn((name, "unsealed"), {(m, p) for m, p, _ in problems}, problems)

    def test_a_derived_fixture_records_its_sources_instead_of_a_reference(self) -> None:
        name = "fixtures/shared/rows-manifest.json"
        derived = {"inputs/shared.parquet": sha256(b"input")}
        self.edit(name, lambda m: (m.pop("reference"), m.pop("input_sha256"), m.update(derived_from=derived)))
        self.assertEqual(self.verify()[:2], (0, []))
        self.write("inputs/shared.parquet", b"changed")
        self.failed(name, "stored files", "inputs/shared.parquet")
        status, problems, _ = self.verify("inputs/shared.parquet")
        self.assertEqual((status, [(m, p) for m, p, _ in problems]), (1, [(name, "stored files")]))
        self.write("inputs/shared.parquet", b"input")
        self.edit(name, lambda m: m.update(reference=dict(IDENTITY)))
        self.failed(name, "provenance", "derived_from")
        self.edit(name, lambda m: (m.pop("reference"), m.update(derived_from={})))
        self.failed(name, "stored files", "derived_from")

    def test_a_hand_built_fixture_declares_its_oracle_instead_of_a_generator_and_a_reference(self) -> None:
        sys.path.insert(0, str(ROOT / "tools"))
        import oracle_manifest
        name = "fixtures/shared/rows-manifest.json"
        oracle = "exact area construction"
        rows = {"sha256": {"rows.tsv": sha256(b"3\n")}}

        def put(**fields) -> None:
            self.write(name, oracle_manifest.encode({**rows, **fields}))

        def provenance() -> set:
            status, problems, _ = self.verify()
            self.assertEqual({(m, p) for m, p, _ in problems} - {(name, "provenance")}, set(), problems)
            return {d for _, _, d in problems}

        put(hand_built=oracle)
        self.assertEqual(self.verify()[:2], (0, []))
        put()
        self.assertEqual(provenance(), {"records no generator", "records no reference"})
        for key, value in (("generator", "probe_fixture.py"), ("reference", dict(IDENTITY))):
            with self.subTest(key=key):
                put(hand_built=oracle, **{key: value})
                self.assertEqual(provenance(), {f"records both hand_built and {key}"})
        for value in ("", " \t\n", None, ["oracle"]):
            with self.subTest(hand_built=value):
                put(hand_built=value)
                self.assertEqual(provenance(), {"records a malformed hand_built"})

    def test_a_shared_directory_manifest_may_hold_its_answers_as_fields(self) -> None:
        sys.path.insert(0, str(ROOT / "tools"))
        import oracle_manifest
        name = "fixtures/shared/answers.json"
        self.write(name, oracle_manifest.encode({"generator": "probe_fixture.py", "reference": dict(IDENTITY),
                                                 "answers": [1, 2]}))
        self.assertEqual(self.verify()[:2], (0, []))
        self.edit(name, lambda m: m.pop("answers"))
        self.failed(name, "stored files", "sha256")

    def test_a_generator_is_a_tracked_file_or_a_stored_only_declaration(self) -> None:
        sys.path.insert(0, str(ROOT / "tools"))
        import oracle_manifest
        name = "fixtures/answers/manifest.json"
        declaration = oracle_manifest.STORED_ONLY + "gone_fixture.py; removed"
        for generator in ("gone_fixture.py", "tools/gone fixture.py", "../gone fixture.py", "gone fixture",
                          "not in the repository", oracle_manifest.STORED_ONLY, oracle_manifest.STORED_ONLY + " "):
            self.write(name, oracle_manifest.encode({"generator": generator, "reference": dict(IDENTITY),
                                                     "cases": [1]}))
            self.failed(name, "provenance", "neither a file git tracks nor a")
        stored = {"generator": declaration, "reference": dict(IDENTITY), "cases": [1]}
        self.write(name, oracle_manifest.encode(stored))
        self.assertEqual(self.verify()[:2], (0, []))
        self.write(name, oracle_manifest.encode({**stored, "generator": "../" + declaration}))
        self.failed(name, "provenance", "neither a file git tracks nor a")
        self.write(name, oracle_manifest.encode({**stored, "generator": "probe_fixture.py"}))
        self.assertEqual(self.verify()[:2], (0, []))

    def test_an_empty_manifest_set_fails(self) -> None:
        for name in ("fixtures/case/manifest.json", "fixtures/case/nested/manifest.json",
                     "fixtures/shared/rows-manifest.json", "fixtures/answers/manifest.json"):
            self.write(name, json.dumps({"cases": []}).encode())
        status, problems, summary = self.verify()
        self.assertEqual(status, 1)
        self.assertEqual([(m, p) for m, p, _ in problems], [(".", "manifests")])
        self.assertIn("0 manifests", summary)

    def test_a_root_git_cannot_list_or_an_unreadable_json_file_fails(self) -> None:
        self.write("fixtures/broken.json", b"{")
        self.failed("fixtures/broken.json", "manifests", "JSON")
        with tempfile.TemporaryDirectory() as outside:
            self.root = Path(outside)
            status, problems, _ = self.verify()
        self.assertEqual(status, 1)
        self.assertEqual([(m, p) for m, p, _ in problems], [(".", "manifests")])
        self.assertIn("git ls-files", problems[0][2])


class TrackedTreeTests(unittest.TestCase):
    def test_every_stored_oracle_of_the_tracked_tree_passes(self) -> None:
        base = os.environ.get("CUGEO_CI_BASE")
        result = subprocess.run([sys.executable, str(TOOL), "verify", *(["--base", base] if base else [])],
                                capture_output=True, text=True, check=False, timeout=300)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertRegex(result.stdout, r"[1-9][0-9]* manifests, 0 failed")


class PreCommitSelectionTests(unittest.TestCase):
    def test_the_pre_commit_check_selects_every_stored_file_and_manifest(self) -> None:
        pre_commit_selection.assert_selects(
            self, "oracle-manifests", pre_commit_selection.tracked(
                "tests/fixtures/", "crates/execution/tests/fixtures/", "backends/cuda/tests/",
                "backends/cuda/benchmarks/coverage-study/"))


if __name__ == "__main__":
    unittest.main()
