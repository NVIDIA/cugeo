# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import importlib.util
import json
import os
import pathlib
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from scripts import generate_jpeg2000_qualification as jpeg2000_qualification
from scripts import jpeg2000_evidence_identity
from scripts.fixture_manifest import (
    ManifestError,
    load_manifest,
    manifest_file_records,
    validate_manifest,
    verify_manifest,
)
from scripts.jpeg2000_evidence_identity import (
    CAPTURED_PRODUCER_SOURCES,
    frozen_producer_revision,
    verify_historical_blob,
)


ROOT = pathlib.Path(__file__).resolve().parents[1]
CHECKED_IN_MANIFEST = ROOT / "tests/data/jpeg2000/SOURCE_MANIFEST.json"
SCHEMA_PATH = ROOT / "tests/data/fixture-manifest.schema.json"
JSONSCHEMA_AVAILABLE = importlib.util.find_spec("jsonschema") is not None
CAPTURED_PRODUCER_SOURCE_SHA256 = {
    display_path: expected
    for sources in CAPTURED_PRODUCER_SOURCES.values()
    for display_path, _repository_path, expected in sources
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fixture_manifest() -> dict:
    source = b"source bytes\n"
    encoded = b"encoded fixture\n"
    pixels = b"pixel oracle\n"
    license_bytes = b"test license\n"
    return {
        "$schema": "https://curaster.local/schemas/fixture-oracle-manifest-v1.json",
        "manifest_type": "curaster-fixture-oracle-manifest",
        "schema_version": 1,
        "fixtures": [
            {
                "id": "test.synthetic-u8",
                "artifact": {
                    "path": "fixture.bin",
                    "sha256": sha256(encoded),
                    "media_type": "application/octet-stream",
                },
                "source": {
                    "id": "test-source",
                    "file": {
                        "path": "source.bin",
                        "sha256": sha256(source),
                    },
                    "provenance": {
                        "kind": "first-party",
                        "origin": "deterministic unit-test bytes",
                        "revision": "fixture-v1",
                        "retrieved_on": "2026-09-16",
                        "description": "Synthetic source for manifest verification tests.",
                    },
                    "license": {
                        "name": "cugeo-raster test license",
                        "url": "https://example.invalid/license",
                        "record": {
                            "path": "LICENSE.txt",
                            "sha256": sha256(license_bytes),
                            "media_type": "text/plain",
                        },
                        "redistribution": "allowed",
                        "required_notice": None,
                    },
                },
                "recipe": {
                    "kind": "generation",
                    "id": "fixture-test-generator",
                    "version": "1.0.0",
                    "seed": 7,
                    "tool": {"name": "fixture-test", "version": "2.1.0"},
                    "command": ["fixture-test", "--seed", "7"],
                    "options": {"mode": "exact"},
                    "inputs": [{"path": "source.bin", "sha256": sha256(source)}],
                },
                "structure": {
                    "format_family": "test",
                    "container": "raw",
                    "width": 2,
                    "height": 3,
                    "components": 1,
                    "dtype": "uint8",
                    "sample_bits": 8,
                    "byte_order": "not-applicable",
                    "interleave": "pixel",
                    "organization": "contiguous",
                    "block": None,
                    "compression": "none",
                    "predictor": "none",
                    "levels": 1,
                    "source_window": [0, 0, 2, 3],
                    "metadata": {"authority": "none"},
                },
                "oracle": {
                    "producer": {"name": "fixture-oracle", "version": "3.0.0"},
                    "driver": {"required": "ExactDriver", "observed": "ExactDriver"},
                    "options": {"layout": "BIP"},
                    "pixels": {
                        "path": "pixels.bin",
                        "sha256": sha256(pixels),
                    },
                    "status": None,
                    "expected_error": None,
                },
                "expectation": {
                    "support_classification": "required",
                    "outcome": "success",
                    "failure_phase": None,
                    "destination_mutation": "expected-output",
                },
            }
        ],
    }


def write_fixture_tree(directory: pathlib.Path, manifest: dict) -> pathlib.Path:
    (directory / "source.bin").write_bytes(b"source bytes\n")
    (directory / "fixture.bin").write_bytes(b"encoded fixture\n")
    (directory / "pixels.bin").write_bytes(b"pixel oracle\n")
    (directory / "status.bin").write_bytes(b"status oracle\n")
    (directory / "LICENSE.txt").write_text("test license\n", encoding="utf-8")
    path = directory / "MANIFEST.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


class FixtureManifestTests(unittest.TestCase):
    def test_safe_subdataset_reference_packet_has_every_group(self):
        directory = ROOT / "tests/data/sentinel2_safe/SUBDATASETS"
        manifest = verify_manifest(directory / "SOURCE_MANIFEST.json", repository_root=ROOT)
        self.assertEqual(
            [fixture["id"] for fixture in manifest["fixtures"]],
            [f"sentinel2-safe-{level}-{group}" for level in ("l1c", "l2a") for group in ("10m", "20m", "60m", "tci")],
        )

    def test_safe_schema_manifest_verifies_through_the_direct_script(self):
        environment = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
        completed = subprocess.run(
            [
                sys.executable, "scripts/fixture_manifest.py", "--repository-root", ".",
                "tests/data/sentinel2_safe/SOURCE_MANIFEST.json",
            ],
            cwd=ROOT, env=environment, capture_output=True, text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("offline fixture verification passed: 19 fixture(s)", completed.stdout)

    def test_safe_schema_manifest_rejects_changed_xml_and_incomplete_evidence(self):
        relative = pathlib.Path("tests/data/sentinel2_safe")
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            fixtures = shutil.copytree(ROOT / relative, root / relative)
            manifest = fixtures / "SOURCE_MANIFEST.json"
            record = fixtures / "SAFE_SCHEMA_VALIDATION.json"
            original_record = record.read_text(encoding="utf-8")
            evidence = json.loads(original_record)
            check = evidence["archives"][0]["checks"][0]
            xml = fixtures / check["documents"][0]["path"]
            original = xml.read_bytes()
            xml.write_bytes(original + b"\n")
            with self.assertRaisesRegex(ManifestError, "does not match exact XML bytes"):
                verify_manifest(manifest, repository_root=root)
            xml.write_bytes(original)
            safe = fixtures / "SCHEMA_VALID/14.9/L1C-full.SAFE"
            extra = shutil.copytree(safe, safe.with_name("L1C-extra.SAFE"))
            with self.assertRaisesRegex(ManifestError, "Unrecognized SAFE fixture inventory"):
                verify_manifest(manifest, repository_root=root)
            shutil.rmtree(extra)
            version = fixtures / "SCHEMA_VALID/15.2"
            extra = shutil.copytree(version, version.with_name("15.3"))
            with self.assertRaisesRegex(ManifestError, "Unrecognized SAFE fixture inventory"):
                verify_manifest(manifest, repository_root=root)
            shutil.rmtree(extra)
            check["documents"].pop()
            record.write_text(json.dumps(evidence), encoding="utf-8")
            with self.assertRaisesRegex(ManifestError, "SAFE schema validation evidence"):
                verify_manifest(manifest, repository_root=root)
            evidence = json.loads(original_record)
            evidence["archives"][0]["archive_sha256"] = "0" * 64
            record.write_text(json.dumps(evidence), encoding="utf-8")
            with self.assertRaisesRegex(ManifestError, "wrong PSD 14.9 archive identity"):
                verify_manifest(manifest, repository_root=root)
            evidence = json.loads(original_record)
            l2a = next(check for check in evidence["archives"][0]["checks"] if check["level"] == "2A")
            l2a["locations"] = {}
            record.write_text(json.dumps(evidence), encoding="utf-8")
            with self.assertRaisesRegex(ManifestError, "Invalid SAFE item locations"):
                verify_manifest(manifest, repository_root=root)
            record.unlink()
            with self.assertRaisesRegex(ManifestError, "SAFE_SCHEMA_VALIDATION.json"):
                verify_manifest(manifest, repository_root=root)

    def test_checked_in_jpeg2000_manifest_verifies_offline(self):
        manifest = verify_manifest(CHECKED_IN_MANIFEST, repository_root=ROOT)
        self.assertEqual(len(manifest["fixtures"]), 11)
        self.assertEqual(
            {
                fixture["oracle"]["driver"]["observed"]
                for fixture in manifest["fixtures"]
            },
            {
                "JP2OpenJPEG",
                "cuRaster-native-jpeg2000-inspector",
                "cuRaster-private-jpeg2000-candidate-probe",
            },
        )

    def test_jp0_records_are_canonical_first_party_nonpromotion_evidence(self):
        manifest = load_manifest(CHECKED_IN_MANIFEST)
        jp0 = {
            fixture["id"]: fixture
            for fixture in manifest["fixtures"]
            if fixture["id"].startswith("jpeg2000.jp0-")
        }
        self.assertEqual(len(jp0), 8)
        self.assertFalse(
            (CHECKED_IN_MANIFEST.parent / "JP0_QUALIFICATION_MANIFEST.json").exists()
        )
        for fixture in jp0.values():
            self.assertEqual(fixture["source"]["provenance"]["kind"], "first-party")
            self.assertEqual(fixture["source"]["license"]["name"], "Apache License 2.0")
            self.assertIsNone(fixture["source"]["license"]["required_notice"])
            self.assertEqual(
                fixture["recipe"]["options"]["gdal_codestream_identity"],
                {
                    "name": "GDAL",
                    "version": "3.8.4",
                    "driver": "JP2OpenJPEG",
                },
            )
            if fixture["recipe"]["kind"] == "generation":
                self.assertEqual(
                    fixture["recipe"]["tool"],
                    {
                        "name": "GDAL JP2OpenJPEG",
                        "version": "GDAL 3.8.4",
                    },
                )

        positives = [
            fixture
            for fixture in jp0.values()
            if fixture["expectation"]["outcome"] == "success"
        ]
        self.assertEqual(len(positives), 2)
        self.assertEqual(
            {fixture["oracle"]["driver"]["observed"] for fixture in positives},
            {"JP2OpenJPEG"},
        )
        negatives = [
            fixture
            for fixture in jp0.values()
            if fixture["expectation"]["outcome"] == "failure"
        ]
        self.assertEqual(len(negatives), 6)
        for fixture in negatives:
            self.assertEqual(
                fixture["expectation"]["support_classification"],
                "explicit-rejection",
            )
            self.assertEqual(fixture["expectation"]["failure_phase"], "parse")
            self.assertEqual(
                fixture["expectation"]["destination_mutation"],
                "must-remain-unchanged",
            )
            self.assertEqual(fixture["oracle"]["producer"]["version"], "cuRaster 0.1.0")
            revision = fixture["oracle"]["options"]["producer_revision"]
            self.assertEqual(revision["crate"], "curaster")
            self.assertEqual(revision["crate_version"], "0.1.0")
            for source in revision["sources"]:
                self.assertEqual(
                    source["sha256"],
                    CAPTURED_PRODUCER_SOURCE_SHA256[source["path"]],
                )
        native_sources = {
            source["path"]
            for fixture in negatives
            if fixture["oracle"]["driver"]["observed"]
            == "cuRaster-native-jpeg2000-inspector"
            for source in fixture["oracle"]["options"]["producer_revision"]["sources"]
        }
        self.assertEqual(native_sources, {"../../../src/jpeg2000.rs"})
        candidate_sources = {
            source["path"]
            for source in jp0["jpeg2000.jp0-truncated-codestream"]["oracle"][
                "options"
            ]["producer_revision"]["sources"]
        }
        self.assertEqual(
            candidate_sources,
            {
                "../../../experiments/nvjpeg2k/nvjpeg2k_adapter.cpp",
                "../../../experiments/nvjpeg2k/nvjpeg2k_adapter.hpp",
                "../../../experiments/nvjpeg2k/nvimagecodec_retained_adapter.cpp",
                "../../../experiments/nvjpeg2k/nvimagecodec_retained_adapter.hpp",
                "../../../benchmarks/benchmark_jpeg2000_device.cu",
            },
        )
        gap_ids = {
            fixture["id"]
            for fixture in negatives
            if "known_investigation_gap" in fixture["recipe"]["options"]
        }
        self.assertEqual(
            gap_ids,
            {"jpeg2000.jp0-unsupported-subsampled-ycbcr420-c3"},
        )
        gap = jp0[
            "jpeg2000.jp0-unsupported-subsampled-ycbcr420-c3"
        ]["recipe"]["options"]["known_investigation_gap"]
        self.assertFalse(gap["promotion_eligible"])

    def test_jp0_producer_identity_is_frozen_across_current_source_changes(self):
        expected = frozen_producer_revision("native", "0.1.0")
        self.assertNotEqual(
            expected["sources"][0]["sha256"],
            sha256((ROOT / "src/jpeg2000/mod.rs").read_bytes()),
        )
        with mock.patch.object(
            jpeg2000_qualification, "sha256", return_value="0" * 64
        ):
            self.assertEqual(
                jpeg2000_qualification.oracle_producer_revision("native"),
                expected,
            )

    def test_jp0_manifest_producer_identity_changes_are_rejected(self):
        manifest = load_manifest(CHECKED_IN_MANIFEST)
        changed = json.loads(json.dumps(manifest))
        fixture = next(
            item
            for item in changed["fixtures"]
            if item["id"] == "jpeg2000.jp0-unsupported-signed-i16-c1"
        )
        fixture["oracle"]["options"]["producer_revision"]["sources"][0][
            "sha256"
        ] = "0" * 64
        with (
            mock.patch.object(jpeg2000_qualification, "run_canonical_verifier"),
            mock.patch.object(
                jpeg2000_qualification.json, "loads", return_value=changed
            ),
            self.assertRaisesRegex(SystemExit, "oracle identity"),
        ):
            jpeg2000_qualification.verify_canonical()

    def test_historical_blob_git_invocation_is_offline_and_sanitized(self):
        hostile = {
            "GIT_ALTERNATE_OBJECT_DIRECTORIES": "/hostile/objects",
            "GIT_CONFIG_COUNT": "9",
            "GIT_DIR": "/hostile/repository",
            "GIT_EXEC_PATH": "/hostile/helpers",
            "GIT_OBJECT_DIRECTORY": "/hostile/object-directory",
            "GIT_WORK_TREE": "/hostile/worktree",
            "GIT_ALLOW_PROTOCOL": "evil",
        }
        calls = []

        def fake_run(command, **kwargs):
            calls.append((command, kwargs))
            output = b"false\n\n" if "--is-shallow-repository" in command else b"blob"
            return subprocess.CompletedProcess(command, 0, stdout=output, stderr=b"")

        with tempfile.TemporaryDirectory() as directory_name:
            root = pathlib.Path(directory_name)
            (root / ".git").mkdir()
            with (
                mock.patch.dict(os.environ, hostile, clear=False),
                mock.patch.object(
                    jpeg2000_evidence_identity.subprocess,
                    "run",
                    side_effect=fake_run,
                ),
            ):
                verify_historical_blob(
                    root,
                    "1" * 40,
                    "source.bin",
                    sha256(b"blob"),
                )

        self.assertEqual(len(calls), 2)
        self.assertIn("cat-file", calls[1][0])
        self.assertNotIn("show", calls[1][0])
        for command, kwargs in calls:
            self.assertIn("--no-replace-objects", command)
            self.assertIn("protocol.allow=never", command)
            environment = kwargs["env"]
            self.assertEqual(environment["GIT_NO_LAZY_FETCH"], "1")
            self.assertEqual(environment["GIT_CONFIG_NOSYSTEM"], "1")
            self.assertEqual(environment["GIT_CONFIG_GLOBAL"], os.devnull)
            self.assertEqual(environment["GIT_TERMINAL_PROMPT"], "0")
            self.assertEqual(environment["GIT_ASKPASS"], "/bin/false")
            self.assertEqual(environment["GIT_PROTOCOL_FROM_USER"], "0")
            self.assertEqual(environment["GIT_ALLOW_PROTOCOL"], "")
            self.assertEqual(environment["GIT_PAGER"], "")
            for name in hostile:
                if name != "GIT_ALLOW_PROTOCOL":
                    self.assertNotIn(name, environment)

    def test_missing_promisor_blob_cannot_execute_remote_helper(self):
        with tempfile.TemporaryDirectory() as directory_name:
            root = pathlib.Path(directory_name)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            subprocess.run(
                ["git", "config", "user.name", "Fixture Test"], cwd=root, check=True
            )
            subprocess.run(
                ["git", "config", "user.email", "fixture@example.invalid"],
                cwd=root,
                check=True,
            )
            payload = b"promisor payload\n"
            (root / "source.bin").write_bytes(payload)
            subprocess.run(["git", "add", "source.bin"], cwd=root, check=True)
            subprocess.run(
                ["git", "commit", "-q", "-m", "fixture"], cwd=root, check=True
            )
            revision = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=root,
                check=True,
                text=True,
                stdout=subprocess.PIPE,
            ).stdout.strip()
            blob = subprocess.run(
                ["git", "rev-parse", "HEAD:source.bin"],
                cwd=root,
                check=True,
                text=True,
                stdout=subprocess.PIPE,
            ).stdout.strip()
            (root / ".git/objects" / blob[:2] / blob[2:]).unlink()

            helpers = root / "helpers"
            helpers.mkdir()
            marker = root / "helper-executed"
            helper = helpers / "git-remote-evil"
            helper.write_text(
                "#!/bin/sh\n/usr/bin/touch "
                + shlex.quote(str(marker))
                + "\nexit 1\n",
                encoding="utf-8",
            )
            helper.chmod(0o755)
            subprocess.run(
                ["git", "remote", "add", "origin", "evil::fixture"],
                cwd=root,
                check=True,
            )
            subprocess.run(
                ["git", "config", "remote.origin.promisor", "true"],
                cwd=root,
                check=True,
            )
            subprocess.run(
                ["git", "config", "remote.origin.partialclonefilter", "blob:none"],
                cwd=root,
                check=True,
            )
            hostile_path = f"{helpers}{os.pathsep}{os.environ['PATH']}"
            with (
                mock.patch.dict(
                    os.environ,
                    {"PATH": hostile_path, "GIT_ALLOW_PROTOCOL": "evil"},
                    clear=False,
                ),
                self.assertRaisesRegex(RuntimeError, "unavailable"),
            ):
                verify_historical_blob(
                    root,
                    revision,
                    "source.bin",
                    sha256(payload),
                )
            self.assertFalse(marker.exists())

    def test_historical_blob_verification_rejects_shallow_history(self):
        with tempfile.TemporaryDirectory() as directory_name:
            root = pathlib.Path(directory_name)
            (root / ".git").mkdir()
            completed = subprocess.CompletedProcess(
                ["git"], 0, stdout=b"true\n", stderr=b""
            )
            with (
                mock.patch.object(
                    jpeg2000_evidence_identity.subprocess,
                    "run",
                    return_value=completed,
                ) as git_run,
                self.assertRaisesRegex(RuntimeError, "shallow"),
            ):
                verify_historical_blob(
                    root,
                    "1" * 40,
                    "source.bin",
                    sha256(b"blob"),
                )
            git_run.assert_called_once()

    def test_historical_blob_verification_rejects_a_tree_without_history(self):
        with tempfile.TemporaryDirectory() as directory_name:
            (pathlib.Path(directory_name) / ".git").write_text("gitdir: missing-repository\n")
            with self.assertRaisesRegex(RuntimeError, "no Git work tree"):
                verify_historical_blob(
                    pathlib.Path(directory_name),
                    "1" * 40,
                    "missing.bin",
                    "0" * 64,
                )

    def test_historical_blob_verification_resolves_paths_below_the_work_tree(self):
        with tempfile.TemporaryDirectory() as directory_name:
            top = pathlib.Path(directory_name)
            subprocess.run(["git", "init", "-q", str(top)], check=True)
            library = top / "library"
            library.mkdir()
            payload = b"nested payload\n"
            (library / "source.bin").write_bytes(payload)
            subprocess.run(["git", "add", "library/source.bin"], cwd=top, check=True)
            subprocess.run(
                [
                    "git",
                    "-c",
                    "user.name=Fixture Test",
                    "-c",
                    "user.email=fixture@example.invalid",
                    "commit",
                    "-q",
                    "-m",
                    "fixture",
                ],
                cwd=top,
                check=True,
            )
            revision = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=top,
                check=True,
                text=True,
                stdout=subprocess.PIPE,
            ).stdout.strip()
            verify_historical_blob(library, revision, "source.bin", sha256(payload))
            with self.assertRaisesRegex(RuntimeError, "hash differs"):
                verify_historical_blob(library, revision, "source.bin", "0" * 64)
            with self.assertRaisesRegex(RuntimeError, "unavailable"):
                verify_historical_blob(top, revision, "source.bin", sha256(payload))

    def test_checked_in_manifest_references_only_the_expected_tracked_tiny_evidence(
        self,
    ):
        manifest = load_manifest(CHECKED_IN_MANIFEST)
        records = list(manifest_file_records(manifest))
        self.assertEqual(len(records), 50)
        paths = {
            (CHECKED_IN_MANIFEST.parent / record["path"])
            .resolve()
            .relative_to(ROOT)
            .as_posix()
            for _identifier, _label, record in records
        }
        self.assertEqual(
            paths,
            {
                "tests/data/README.md",
                "tests/data/sentinel2_bgr_10m_1001x1001.tif",
                "tests/data/jpeg2000/geojp2_u8_c1.jp2",
                "tests/data/jpeg2000/geojp2_u8_c1.oracle.bip",
                "tests/data/jpeg2000/geojp2_u16_c3.jp2",
                "tests/data/jpeg2000/geojp2_u16_c3.oracle.bip",
                "tests/data/jpeg2000/raw_u8_c1.j2k",
                "tests/data/jpeg2000/raw_u8_c1.oracle.bip",
                "LICENSE",
                "scripts/generate_jpeg2000_qualification.py",
                "tests/data/jpeg2000/raw_u8_c4_tiled.j2k",
                "tests/data/jpeg2000/raw_u8_c4_tiled.oracle.bip",
                "tests/data/jpeg2000/raw_u8_c4_tiled.resolution_discard1.oracle.bip",
                "tests/data/jpeg2000/corrupt_siz_length.j2k",
                "tests/data/jpeg2000/truncated_codestream.j2k",
                "tests/data/jpeg2000/unsupported_mixed_dimensions_c4.j2k",
                "tests/data/jpeg2000/unsupported_mixed_precision_c4.j2k",
                "tests/data/jpeg2000/unsupported_signed_i16_c1.j2k",
                "tests/data/jpeg2000/unsupported_subsampled_ycbcr420_c3.j2k",
            },
        )
        subprocess.run(
            [
                "git",
                "ls-files",
                "--error-unmatch",
                "--",
                *sorted(paths - {"tests/data/sentinel2_bgr_10m_1001x1001.tif"}),
            ],
            cwd=ROOT,
            check=True,
            stdout=subprocess.DEVNULL,
        )

    def test_missing_hashes_are_rejected(self):
        cases = (
            ("artifact", lambda value: value["fixtures"][0]["artifact"].pop("sha256")),
            (
                "source",
                lambda value: value["fixtures"][0]["source"]["file"].pop("sha256"),
            ),
            (
                "license",
                lambda value: value["fixtures"][0]["source"]["license"]["record"].pop(
                    "sha256"
                ),
            ),
            (
                "recipe input",
                lambda value: value["fixtures"][0]["recipe"]["inputs"][0].pop("sha256"),
            ),
            (
                "pixel oracle",
                lambda value: value["fixtures"][0]["oracle"]["pixels"].pop("sha256"),
            ),
            (
                "status oracle",
                lambda value: value["fixtures"][0]["oracle"].__setitem__(
                    "status", {"path": "status.bin"}
                ),
            ),
        )
        for label, remove in cases:
            value = fixture_manifest()
            remove(value)
            with (
                self.subTest(label=label),
                self.assertRaisesRegex(ManifestError, "missing required field.*sha256"),
            ):
                validate_manifest(value)

    def test_missing_generator_versions_are_rejected(self):
        cases = (
            lambda value: value["fixtures"][0]["recipe"].pop("version"),
            lambda value: value["fixtures"][0]["recipe"]["tool"].pop("version"),
        )
        for mutate in cases:
            value = fixture_manifest()
            mutate(value)
            with (
                self.subTest(value=value["fixtures"][0]["recipe"]),
                self.assertRaises(ManifestError),
            ):
                validate_manifest(value)

    @unittest.skipUnless(JSONSCHEMA_AVAILABLE, "jsonschema is not installed")
    def test_version_placeholder_rejection_matches_json_schema(self):
        import jsonschema

        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        jsonschema.Draft202012Validator.check_schema(schema)
        placeholders = (
            "unknown",
            " UNKNOWN ",
            "Unspecified",
            " latest ",
            "NoNe",
            " TBD ",
            "N/A",
            " n/a ",
        )
        for placeholder in placeholders:
            for owner in ("recipe", "tool", "oracle"):
                value = fixture_manifest()
                if owner == "recipe":
                    value["fixtures"][0]["recipe"]["version"] = placeholder
                elif owner == "tool":
                    value["fixtures"][0]["recipe"]["tool"]["version"] = placeholder
                else:
                    value["fixtures"][0]["oracle"]["producer"]["version"] = placeholder
                with (
                    self.subTest(placeholder=placeholder, owner=owner),
                    self.assertRaises(ManifestError),
                ):
                    validate_manifest(value)
                with self.assertRaises(jsonschema.ValidationError):
                    jsonschema.validate(value, schema)

    def test_oracle_driver_substitution_is_rejected(self):
        value = fixture_manifest()
        value["fixtures"][0]["oracle"]["driver"]["observed"] = "GenericJPEG2000"
        with self.assertRaisesRegex(ManifestError, "driver substitution detected"):
            validate_manifest(value)

    def test_offline_verification_detects_tampered_bytes(self):
        with tempfile.TemporaryDirectory() as directory_name:
            directory = pathlib.Path(directory_name)
            path = write_fixture_tree(directory, fixture_manifest())
            verify_manifest(path, repository_root=directory)
            (directory / "pixels.bin").write_bytes(b"tampered\n")
            with self.assertRaisesRegex(ManifestError, "SHA-256 mismatch"):
                verify_manifest(path, repository_root=directory)

    def test_offline_verification_hashes_the_license_record(self):
        with tempfile.TemporaryDirectory() as directory_name:
            directory = pathlib.Path(directory_name)
            path = write_fixture_tree(directory, fixture_manifest())
            verify_manifest(path, repository_root=directory)
            (directory / "LICENSE.txt").write_text(
                "tampered license\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(ManifestError, "license: SHA-256 mismatch"):
                verify_manifest(path, repository_root=directory)

    @unittest.skipUnless(JSONSCHEMA_AVAILABLE, "jsonschema is not installed")
    def test_redistribution_notice_rules_match_json_schema(self):
        import jsonschema

        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

        for notice in (None, "", "  \t"):
            value = fixture_manifest()
            license_record = value["fixtures"][0]["source"]["license"]
            license_record["redistribution"] = "allowed-with-notice"
            license_record["required_notice"] = notice
            with (
                self.subTest(mode="allowed-with-notice", notice=notice),
                self.assertRaises(ManifestError),
            ):
                validate_manifest(value)
            with self.assertRaises(jsonschema.ValidationError):
                jsonschema.validate(value, schema)

        valid_notice = fixture_manifest()
        license_record = valid_notice["fixtures"][0]["source"]["license"]
        license_record["redistribution"] = "allowed-with-notice"
        license_record["required_notice"] = "Required attribution"
        validate_manifest(valid_notice)
        jsonschema.validate(valid_notice, schema)

        for mode in ("allowed", "restricted", "unknown"):
            for notice in (None, "Optional attribution"):
                value = fixture_manifest()
                license_record = value["fixtures"][0]["source"]["license"]
                license_record["redistribution"] = mode
                license_record["required_notice"] = notice
                with self.subTest(mode=mode, notice=notice):
                    validate_manifest(value)
                    jsonschema.validate(value, schema)

            whitespace = fixture_manifest()
            license_record = whitespace["fixtures"][0]["source"]["license"]
            license_record["redistribution"] = mode
            license_record["required_notice"] = "   "
            with self.subTest(mode=mode, notice="whitespace"):
                with self.assertRaises(ManifestError):
                    validate_manifest(whitespace)
                with self.assertRaises(jsonschema.ValidationError):
                    jsonschema.validate(whitespace, schema)

    def test_failure_fixture_records_status_phase_and_nonmutation(self):
        with tempfile.TemporaryDirectory() as directory_name:
            directory = pathlib.Path(directory_name)
            value = fixture_manifest()
            record = value["fixtures"][0]
            record["oracle"]["pixels"] = None
            record["oracle"]["status"] = {
                "path": "status.bin",
                "sha256": sha256(b"status oracle\n"),
            }
            record["oracle"]["expected_error"] = None
            record["expectation"] = {
                "support_classification": "explicit-rejection",
                "outcome": "failure",
                "failure_phase": "plan",
                "destination_mutation": "must-remain-unchanged",
            }
            path = write_fixture_tree(directory, value)
            verified = verify_manifest(path, repository_root=directory)
            self.assertEqual(
                verified["fixtures"][0]["expectation"]["failure_phase"], "plan"
            )

    def test_preflight_failure_can_use_a_structured_expected_error(self):
        with tempfile.TemporaryDirectory() as directory_name:
            directory = pathlib.Path(directory_name)
            value = fixture_manifest()
            record = value["fixtures"][0]
            record["oracle"].update(
                {
                    "pixels": None,
                    "status": None,
                    "expected_error": {
                        "category": "unsupported-layout",
                        "code": "CUGEO_RASTER_UNSUPPORTED",
                        "message_contains": "planar separate",
                    },
                }
            )
            record["expectation"] = {
                "support_classification": "explicit-rejection",
                "outcome": "failure",
                "failure_phase": "plan",
                "destination_mutation": "must-remain-unchanged",
            }
            path = write_fixture_tree(directory, value)
            verified = verify_manifest(path, repository_root=directory)
            self.assertEqual(
                verified["fixtures"][0]["oracle"]["expected_error"]["code"],
                "CUGEO_RASTER_UNSUPPORTED",
            )

    @unittest.skipUnless(JSONSCHEMA_AVAILABLE, "jsonschema is not installed")
    def test_failure_evidence_and_expectation_coherence_match_json_schema(self):
        import jsonschema

        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

        def assert_rejected(value: dict, label: str) -> None:
            with self.subTest(label=label):
                with self.assertRaises(ManifestError):
                    validate_manifest(value)
                with self.assertRaises(jsonschema.ValidationError):
                    jsonschema.validate(value, schema)

        missing_evidence = fixture_manifest()
        fixture = missing_evidence["fixtures"][0]
        fixture["oracle"].update(
            {"pixels": None, "status": None, "expected_error": None}
        )
        fixture["expectation"] = {
            "support_classification": "explicit-rejection",
            "outcome": "failure",
            "failure_phase": "plan",
            "destination_mutation": "must-remain-unchanged",
        }
        assert_rejected(missing_evidence, "failure without evidence")

        explicit_success = fixture_manifest()
        explicit_success["fixtures"][0]["expectation"]["support_classification"] = (
            "explicit-rejection"
        )
        assert_rejected(explicit_success, "explicit rejection marked success")

        for phase in ("open", "parse", "plan"):
            early_mutation = fixture_manifest()
            fixture = early_mutation["fixtures"][0]
            fixture["oracle"].update(
                {
                    "pixels": None,
                    "expected_error": {
                        "category": "invalid-input",
                        "code": None,
                        "message_contains": "invalid",
                    },
                }
            )
            fixture["expectation"] = {
                "support_classification": "explicit-rejection",
                "outcome": "failure",
                "failure_phase": phase,
                "destination_mutation": "permitted-after-enqueue",
            }
            assert_rejected(early_mutation, f"{phase} mutation")

        for phase in ("enqueue", "execute", "finalize"):
            late_failure = fixture_manifest()
            fixture = late_failure["fixtures"][0]
            fixture["oracle"].update(
                {
                    "pixels": None,
                    "expected_error": {
                        "category": "codec-failure",
                        "code": None,
                        "message_contains": "decode",
                    },
                }
            )
            fixture["expectation"] = {
                "support_classification": "qualified-candidate",
                "outcome": "failure",
                "failure_phase": phase,
                "destination_mutation": "permitted-after-enqueue",
            }
            with self.subTest(label=f"allowed {phase}"):
                validate_manifest(late_failure)
                jsonschema.validate(late_failure, schema)

    def test_paths_cannot_escape_the_verification_root(self):
        with tempfile.TemporaryDirectory() as directory_name:
            directory = pathlib.Path(directory_name)
            nested = directory / "nested"
            nested.mkdir()
            value = fixture_manifest()
            value["fixtures"][0]["artifact"]["path"] = "../../outside.bin"
            path = write_fixture_tree(nested, value)
            with self.assertRaisesRegex(ManifestError, "escapes verification root"):
                verify_manifest(path, repository_root=directory)

    def test_cli_verifies_without_optional_dependencies(self):
        completed = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/fixture_manifest.py"),
                "--repository-root",
                str(ROOT),
                str(CHECKED_IN_MANIFEST),
            ],
            cwd=ROOT,
            check=True,
            text=True,
            stdout=subprocess.PIPE,
        )
        self.assertIn(
            "offline fixture verification passed: 11 fixture(s)", completed.stdout
        )

    def test_duplicate_json_keys_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory_name:
            path = pathlib.Path(directory_name) / "MANIFEST.json"
            path.write_text(
                '{"schema_version": 1, "schema_version": 1}', encoding="utf-8"
            )
            with self.assertRaisesRegex(ManifestError, "duplicate JSON key"):
                load_manifest(path)


if __name__ == "__main__":
    unittest.main()
