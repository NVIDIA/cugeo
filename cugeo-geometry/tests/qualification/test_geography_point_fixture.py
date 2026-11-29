# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier offline Point oracle integrity and native provenance checks."""

import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import geography_point_fixture as fixture  # noqa: E402
import oracle_manifest  # noqa: E402


class GeographyPointFixtureTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.directory = self.root / "point"
        shutil.copytree(fixture.DIRECTORY, self.directory)
        self.sdk = self.root / "sdk.tsv"
        shutil.copyfile(fixture.SDK_FIXTURE, self.sdk)
        patch = mock.patch.object(fixture, "SDK_FIXTURE", self.sdk)
        patch.start()
        self.addCleanup(patch.stop)
        self.within_sdk = self.root / "within.tsv"
        shutil.copyfile(fixture.SDK_WITHIN_FIXTURE, self.within_sdk)
        patch = mock.patch.object(fixture, "SDK_WITHIN_FIXTURE", self.within_sdk)
        patch.start()
        self.addCleanup(patch.stop)

    def reseal(self):
        path = self.directory / "manifest.json"
        manifest = json.loads(path.read_bytes())
        path.write_bytes(oracle_manifest.seal(self.directory, manifest))

    def test_frozen_outcomes_and_regenerated_inputs_and_sql_pass_offline(self):
        base, boundary = fixture.check(self.directory)
        self.assertGreater(base, 0)
        self.assertGreater(boundary, 0)

    def test_changed_or_missing_derived_within_guard_is_refused(self):
        original = self.within_sdk.read_text()
        lines = original.splitlines()
        first = next(i for i, line in enumerate(lines) if not line.startswith("#"))
        fields = lines[first].split("\t")
        fields[-1] = "1" if fields[-1] == "0" else "0"
        lines[first] = "\t".join(fields)
        self.within_sdk.write_text("\n".join(lines) + "\n")
        with self.assertRaises(oracle_manifest.StoredOracleError):
            fixture.check(self.directory)
        self.within_sdk.unlink()
        with self.assertRaises(FileNotFoundError):
            fixture.check(self.directory)

    def test_changed_or_missing_derived_sdk_row_is_refused(self):
        lines = self.sdk.read_text().splitlines()
        first = next(i for i, line in enumerate(lines) if not line.startswith("#"))
        fields = lines[first].split("\t")
        fields[-1] = "0x1p+0"
        lines[first] = "\t".join(fields)
        self.sdk.write_text("\n".join(lines) + "\n")
        with self.assertRaises(oracle_manifest.StoredOracleError):
            fixture.check(self.directory)
        self.sdk.unlink()
        with self.assertRaises(FileNotFoundError):
            fixture.check(self.directory)

    def test_changing_each_sealed_input_sql_or_output_is_refused(self):
        manifest = json.loads((self.directory / "manifest.json").read_bytes())
        for name in manifest["sha256"]:
            with self.subTest(name=name):
                path = self.directory / name
                original = path.read_bytes()
                path.write_bytes(original.replace(b"\n", b" \n", 1))
                with self.assertRaisesRegex(ValueError, "recorded sha256"):
                    fixture.check(self.directory)
                path.write_bytes(original)

    def test_resealing_stale_inputs_or_sql_does_not_hide_renderer_drift(self):
        for name in ("inputs.json", "capture.sql", "boundary.sql"):
            with self.subTest(name=name):
                path = self.directory / name
                original = path.read_bytes()
                path.write_bytes(original + b"\n")
                self.reseal()
                with self.assertRaisesRegex(ValueError, "differs from the generator"):
                    fixture.check(self.directory)
                path.write_bytes(original)
                self.reseal()

    def test_changing_a_captured_distance_boolean_or_sqlstate_fails(self):
        for name, key, value in (("base.jsonl", "distance_m", 1),
                                 ("boundary.jsonl", "within", True),
                                 ("base.jsonl", "sqlstate", "XX000")):
            with self.subTest(name=name, key=key):
                path = self.directory / name
                original = path.read_bytes()
                lines = original.decode().splitlines()
                index = 0
                if key == "sqlstate":
                    index = next(i for i, line in enumerate(lines) if json.loads(line)["sqlstate"] == "22023")
                elif key == "distance_m":
                    index = next(i for i, line in enumerate(lines) if json.loads(line)["id"].startswith("sweep/"))
                row = json.loads(lines[index])
                if key == "sqlstate":
                    row[key] = value
                else:
                    self.assertNotEqual(row["row"][key], value)
                    row["row"][key] = value
                    if key == "distance_m":
                        row["row"]["distance_bits"] = "3ff0000000000000"
                lines[index] = json.dumps(row)
                path.write_text("\n".join(lines) + "\n")
                with self.assertRaisesRegex(ValueError, "recorded sha256"):
                    fixture.check(self.directory)
                path.write_bytes(original)

    def test_missing_or_reordered_outcomes_fail_even_when_resealed(self):
        for name in ("base.jsonl", "boundary.jsonl"):
            path = self.directory / name
            original = path.read_bytes()
            lines = original.splitlines(keepends=True)
            for changed in (lines[1:], [lines[1], lines[0], *lines[2:]]):
                with self.subTest(name=name, rows=len(changed)):
                    path.write_bytes(b"".join(changed))
                    self.reseal()
                    with self.assertRaisesRegex(ValueError, "outcomes"):
                        fixture.check(self.directory)
            path.write_bytes(original)
            self.reseal()

    def test_missing_distance_sweep_outcome_fails_even_when_resealed(self):
        path = self.directory / "base.jsonl"
        lines = path.read_text().splitlines(keepends=True)
        index = next(i for i, line in enumerate(lines) if json.loads(line)["id"].startswith("sweep/"))
        del lines[index]
        path.write_text("".join(lines))
        self.reseal()
        with self.assertRaisesRegex(ValueError, "missing, reordered or duplicate outcomes"):
            fixture.check(self.directory)

    def test_native_identity_refuses_missing_mixed_or_malformed_provenance(self):
        identity = json.loads((self.directory / "manifest.json").read_bytes())["reference"]
        oracle_manifest.check_identity(identity)
        edits = [lambda r: r.pop("artifacts"), lambda r: r.update(artifacts={}),
                 lambda r: r.update(artifacts={"binary": "x"}),
                 lambda r: r.update(artifacts={"/tmp/binary": "0" * 64}),
                 lambda r: r.update(pin_image="image@sha256:" + "0" * 64),
                 lambda r: r.update(gdal="3.12.4"), lambda r: r.update(kind="unknown"),
                 lambda r: r.update(server_version="18.5"), lambda r: r.update(postgis="3.6.3"),
                 lambda r: r.update(proj=""), lambda r: r.update(geos=None)]
        for edit in edits:
            changed = copy.deepcopy(identity)
            edit(changed)
            with self.subTest(identity=changed), self.assertRaises(oracle_manifest.StoredOracleError):
                oracle_manifest.check_identity(changed)
            self.assertTrue(oracle_manifest._identity(changed))

    def test_resealing_comparison_or_capture_metadata_cannot_hide_drift(self):
        path = self.directory / "manifest.json"
        original = json.loads(path.read_bytes())
        for field, replacement in (("comparison", {"distance_absolute_m": {"sphere": 1.0}}),
                                   ("generator", "a different tool"),
                                   ("authorship", "upstream"),
                                   ("package_origin", "https://example.invalid/")):
            with self.subTest(field=field):
                changed = {**original, field: replacement}
                path.write_bytes(oracle_manifest.seal(self.directory, changed))
                with self.assertRaisesRegex(ValueError, "manifest.json fields differ"):
                    fixture.check(self.directory)

    def test_resealing_schema_corruption_still_fails_offline(self):
        controls = (
            ("base.jsonl", 0, lambda r: r.pop("sqlstate"), "SQLSTATE"),
            ("base.jsonl", 0, lambda r: r.update(sqlstate="000"), "SQLSTATE"),
            ("base.jsonl", 0, lambda r: r.update(row=[]), "malformed successful outcome"),
            ("base.jsonl", 0, lambda r: r["row"].update(distance_bits="0"), "malformed result fields"),
            ("base.jsonl", 0, lambda r: r["row"].update(distance_m=5.0), "malformed result fields"),
            ("base.jsonl", "cast/0", lambda r: r["row"].update(ewkb="01"), "malformed result fields"),
            ("base.jsonl", 0, lambda r: r["row"].update(result_type="text"), "malformed result fields"),
            ("base.jsonl", "cast/0", lambda r: r["row"].update(
                ewkb="0101000020ad100000" + "00" * 16), "malformed result fields"),
            ("base.jsonl", "cast/0", lambda r: r["row"].update(
                ewkb="0102000020e6100000" + "00" * 16), "malformed result fields"),
            ("base.jsonl", "cast/0", lambda r: r["row"].update(
                srid=0, ewkt="SRID=0;POINT(0 0)", ewkb="0101000020" + "00" * 20), "malformed result fields"),
            ("base.jsonl", "cast/1", lambda r: r["row"].update(
                ewkb="0101000020e6100000" + "00" * 16), "malformed result fields"),
            ("base.jsonl", "cast/1", lambda r: r["row"].update(ewkt="SRID=4326;POINTLESS"), "malformed result fields"),
            ("base.jsonl", "cast/0", lambda r: r["row"].update(srid=4258), "malformed result fields"),
            ("base.jsonl", "cast/10", lambda r: r["row"].update(ewkt="SRID=4326;POINT(1 2)"),
             "malformed result fields"),
            ("base.jsonl", "cast/8", lambda r: r.update(message=3), "malformed failing outcome"),
            ("base.jsonl", "cast/8", lambda r: r.update(message=""), "malformed failing outcome"),
            ("base.jsonl", "signature/within", lambda r: r["row"].update(strict=1), "malformed result fields"),
            ("base.jsonl", "signature/within", lambda r: r["row"].update(result="text"), "malformed result fields"),
            ("base.jsonl", "signature/within", lambda r: r["row"].update(arguments=""), "malformed result fields"),
            ("base.jsonl", "radius/coincident/sphere/'NaN'", lambda r: r["row"].update(radius_m=5),
             "malformed result fields"),
            ("base.jsonl", "radius/coincident/sphere/'Infinity'", lambda r: r["row"].update(radius_m="-Infinity"),
             "malformed result fields"),
            ("boundary.jsonl", 0, lambda r: r["row"].update(radius_m=1, radius_bits="3ff0000000000000"),
             "malformed result fields"),
            ("boundary.jsonl", 0, lambda r: r["row"].update(within=1), "malformed result fields"),
            ("boundary.jsonl", 0, lambda r: r["row"].pop("within"), "malformed result fields"),
            ("boundary.jsonl", 0, lambda r: r["row"].update(radius_bits=None), "malformed result fields"),
        )
        for filename, key, edit, reason in controls:
            path = self.directory / filename
            original = path.read_bytes()
            rows = [json.loads(line) for line in original.splitlines()]
            target = rows[key] if isinstance(key, int) else next(row for row in rows if row["id"] == key)
            with self.subTest(file=filename, case=target["id"], reason=reason):
                edit(target)
                path.write_text("".join(json.dumps(row) + "\n" for row in rows))
                self.reseal()
                with self.assertRaisesRegex(ValueError, reason):
                    fixture.check(self.directory)
            path.write_bytes(original)
            self.reseal()

    def test_resealing_malformed_artifacts_cannot_hide_native_identity_drift(self):
        path = self.directory / "manifest.json"
        original = json.loads(path.read_bytes())
        for artifacts in ({}, {"/tmp/runtime": "0" * 64}, {"postgres": "not-a-digest"}):
            with self.subTest(artifacts=artifacts):
                changed = copy.deepcopy(original)
                changed["reference"]["artifacts"] = artifacts
                path.write_bytes(oracle_manifest.seal(self.directory, changed))
                with self.assertRaisesRegex(ValueError, "reference identity"):
                    fixture.check(self.directory)

    def test_point_requires_native_provenance(self):
        image_manifest = (ROOT / "backends/cuda/tests/geometry/fixtures/union-aggregate/manifest.json")
        image = json.loads(image_manifest.read_bytes())["reference"]
        oracle_manifest.check_identity(image)
        path = self.directory / "manifest.json"
        manifest = json.loads(path.read_bytes())
        path.write_bytes(oracle_manifest.seal(self.directory, {**manifest, "reference": image}))
        with self.assertRaisesRegex(ValueError, "Point oracle requires a native reference identity"):
            fixture.check(self.directory)

    def test_repository_verifier_checks_native_files_and_identity(self):
        generator = json.loads((self.directory / "manifest.json").read_bytes())["generator"]
        (self.root / generator).parent.mkdir(parents=True)
        shutil.copyfile(ROOT / generator, self.root / generator)
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        empty_tree = subprocess.check_output(["git", "write-tree"], cwd=self.root, text=True).strip()
        subprocess.run(["git", "add", "."], cwd=self.root, check=True)
        count, problems = oracle_manifest.verify(self.root, base=empty_tree)
        self.assertGreater(count, 0)
        self.assertEqual(problems, [])
        path = self.directory / "manifest.json"
        manifest = json.loads(path.read_bytes())
        manifest["reference"]["postgis"] = "0.0.0"
        path.write_text(json.dumps(manifest))
        _, problems = oracle_manifest.verify(self.root, base=empty_tree)
        self.assertTrue(any(part == "provenance" and "postgis" in detail for _, part, detail in problems), problems)

    def test_native_versions_use_the_offline_pin_and_refuse_missing_metadata(self):
        identity = json.loads((self.directory / "manifest.json").read_bytes())["reference"]
        pin_path = self.root / "tests/fixtures/reference-environment.json"
        pin_path.parent.mkdir(parents=True)
        original = (ROOT / "tests/fixtures/reference-environment.json").read_bytes()
        pin_path.write_bytes(original)
        with mock.patch.object(oracle_manifest, "ROOT", self.root):
            oracle_manifest.check_identity(identity)
            changed = json.loads(original)
            changed["postgis"] = "different release"
            pin_path.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, "semantic pin"):
                oracle_manifest.check_identity(identity)
            pin_path.unlink()
            with self.assertRaisesRegex(ValueError, "semantic pin"):
                oracle_manifest.check_identity(identity)


if __name__ == "__main__":
    unittest.main()
