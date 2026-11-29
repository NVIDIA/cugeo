# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier synthetic fixture and qualification-result checks; GPU probe is on demand."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import shutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.generate_jpeg2000_components import generate, verify, PROVENANCE_DATE
from scripts.fixture_manifest import ManifestError

SPEC = importlib.util.spec_from_file_location("components_probe", ROOT / "tools/qualify-jpeg2000-components.py")
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("cannot load codec qualification runner")
PROBE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROBE)


class ComponentsQualificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="cugeo-components-host-")
        cls.directory = Path(cls.temporary.name)
        cls.manifest = generate(cls.directory)
        cls.original = cls.manifest.read_text()

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def tearDown(self):
        self.manifest.write_text(self.original)

    def test_all_profiles_have_independent_nonempty_distinct_samples(self):
        fixtures = PROBE.corpus(self.directory)
        for fixture in fixtures:
            shape = fixture["structure"]
            with self.subTest(bits=shape["sample_bits"], components=shape["components"]):
                raw = (self.directory / fixture["oracle"]["pixels"]["path"]).read_bytes()
                bands = shape["components"]
                planes = [raw[c::bands] for c in range(bands)]
                self.assertEqual(len(set(planes)), bands)
                for plane in planes:
                    self.assertGreater(len(set(plane)), 1)
                    if shape["sample_bits"] == 1:
                        self.assertEqual(set(plane), {0, 1})

    def test_missing_and_changed_oracle_reject(self):
        fixture = PROBE.corpus(self.directory)[0]
        path = self.directory / fixture["oracle"]["pixels"]["path"]
        original = path.read_bytes()
        try:
            path.unlink()
            with self.assertRaises(ManifestError):
                PROBE.corpus(self.directory)
            path.write_bytes(bytes([original[0] ^ 1]) + original[1:])
            with self.assertRaises(ManifestError):
                PROBE.corpus(self.directory)
        finally:
            path.write_bytes(original)

    def test_empty_or_incomplete_manifest_rejects(self):
        for keep in (0, 1):
            document = json.loads(self.original)
            document["fixtures"] = document["fixtures"][:keep]
            self.manifest.write_text(json.dumps(document))
            with self.assertRaises((RuntimeError, ManifestError)):
                verify(self.directory)

    def test_subset_keeps_source_component_order_and_values(self):
        self.assertEqual(PROBE.subset(bytes([1, 2, 3, 4, 5, 6]), 3, [0, 2]), bytes([1, 3, 4, 6]))
        self.assertEqual(PROBE.subset(bytes([1, 2, 3, 4, 5, 6]), 3, [2, 0]), bytes([3, 1, 6, 4]))
        self.assertEqual(PROBE.subset(bytes([1, 2, 3, 4, 5, 6]), 3, [1, 1]), bytes([2, 2, 5, 5]))
        for raw, bands, ids in ((b"", 3, [0]), (b"abc", 3, []), (b"abc", 3, [3])):
            with self.assertRaises(ValueError):
                PROBE.subset(raw, bands, ids)

    def test_parse_success_without_decode_or_population_rejects(self):
        for decode, population, cleanup in ((-1, 12, True), (0, 0, True), (0, 12, False)):
            row = dict(parse_status=0, selection_status=0, decode_status=decode,
                       compared_samples=population, comparison_attempted_samples=population,
                       query_status=0, cleanup_verified=cleanup)
            with self.assertRaises(RuntimeError):
                PROBE.verify_result(row, population, "complete")

    def test_reusable_runner_help(self):
        subprocess.run([sys.executable, ROOT / "tools/qualify-jpeg2000-components.py", "--help"],
                       check=True, stdout=subprocess.DEVNULL)

    def test_resource_failure_requires_allocator_code_and_rejection(self):
        row = dict(parse_status=0, selection_status=0, decode_status=5,
                   compared_samples=0, cleanup_verified=True, rejected_device_allocations=1,
                   decode_operation=2, resource_failure_proven=True,
                   outstanding_device_bytes=0, outstanding_pinned_bytes=0,
                   allocation_evidence=dict(before=0, after=1, operation=2,
                                            owner_matches=True, allocation=True))
        PROBE.verify_result(row, 0, "resource")
        PROBE.verify_result({**row, "decode_status": 6}, 0, "resource")
        for code, rejected in ((0, 1), (8, 1), (5, 0), (6, 0)):
            with self.assertRaises(RuntimeError):
                PROBE.verify_result({**row, "decode_status": code,
                                     "rejected_device_allocations": rejected}, 0, "resource")

    def test_execution_failure_needs_fresh_matching_allocation_evidence(self):
        row = dict(parse_status=0, selection_status=0, decode_status=6,
                   compared_samples=0, cleanup_verified=True, rejected_device_allocations=1,
                   decode_operation=2, resource_failure_proven=True,
                   outstanding_device_bytes=0, outstanding_pinned_bytes=0,
                   allocation_evidence=dict(before=0, after=1, operation=2,
                                            owner_matches=True, allocation=True))
        for changes in ({"allocation_evidence": {}}, {"decode_operation": 0},
                        {"decode_operation": 0, "allocation_evidence": {
                            **row["allocation_evidence"], "operation": 0}},
                        {"resource_failure_proven": False}, {"outstanding_device_bytes": 1},
                        {"outstanding_pinned_bytes": 1}):
            with self.subTest(changes=changes), self.assertRaises(RuntimeError):
                PROBE.verify_result({**row, **changes}, 0, "resource")
        for changes in ({"operation": 1}, {"owner_matches": False}, {"allocation": False},
                        {"before": 1}, {"after": 0}):
            with self.subTest(evidence=changes), self.assertRaises(RuntimeError):
                PROBE.verify_result({**row, "allocation_evidence": {
                    **row["allocation_evidence"], **changes}}, 0, "resource")

    def test_duplicate_profile_and_changed_resource_identity_reject(self):
        document = json.loads(self.original)
        duplicate = json.loads(json.dumps(document))
        duplicate["fixtures"][-1] = json.loads(json.dumps(duplicate["fixtures"][0]))
        duplicate["fixtures"][-1]["id"] = "duplicate-profile"
        changed_date = json.loads(json.dumps(document))
        changed_date["fixtures"][0]["source"]["provenance"]["retrieved_on"] = "2000-01-01"
        changed_producer = json.loads(json.dumps(document))
        changed_producer["fixtures"][0]["oracle"]["producer"]["version"] = "GDAL 0.0.0"
        for changed in (duplicate, changed_date, changed_producer):
            self.manifest.write_text(json.dumps(changed))
            with self.assertRaises(RuntimeError):
                verify(self.directory)

    def test_resource_proof_rejects_malformed_native_types(self):
        row = dict(parse_status=0, selection_status=0, decode_status=6,
                   compared_samples=0, cleanup_verified=True, rejected_device_allocations=1,
                   decode_operation=2, resource_failure_proven=True,
                   outstanding_device_bytes=0, outstanding_pinned_bytes=0,
                   allocation_evidence=dict(before=0, after=1, operation=2,
                                            owner_matches=True, allocation=True))
        bad = json.loads(json.dumps(row))
        bad["allocation_evidence"].update(before=float("nan"), after=0)
        bad["rejected_device_allocations"] = 0
        with self.assertRaises(RuntimeError):
            PROBE.verify_result(bad, 0, "resource")
        for value in (True, 2.0, 1.5):
            with self.subTest(matching_ids=value), self.assertRaises(RuntimeError):
                PROBE.verify_result({**row, "decode_operation": value,
                    "allocation_evidence": {**row["allocation_evidence"], "operation": value}}, 0, "resource")
        for field in ("decode_operation", "rejected_device_allocations", "compared_samples",
                      "outstanding_device_bytes", "outstanding_pinned_bytes",
                      "parse_status", "selection_status", "decode_status"):
            for value in (False, True, 0.0, 1.5, float("nan"), float("inf"), "0", None):
                with self.subTest(field=field, value=value), self.assertRaises((RuntimeError, TypeError)):
                    PROBE.verify_result({**row, field: value}, 0, "resource")
        for field in ("operation", "before", "after"):
            for value in (False, True, 1.0, 1.5, float("nan"), float("inf"), -1, "1", None):
                with self.subTest(evidence=field, value=value), self.assertRaises((RuntimeError, TypeError)):
                    PROBE.verify_result({**row, "allocation_evidence": {
                        **row["allocation_evidence"], field: value}}, 0, "resource")
        for field in ("cleanup_verified", "resource_failure_proven"):
            for value in (1, "false", "true", [], {}, None):
                with self.subTest(flag=field, value=value), self.assertRaises(RuntimeError):
                    PROBE.verify_result({**row, field: value}, 0, "resource")
        for field in ("owner_matches", "allocation"):
            for value in (1, "false", "true", None):
                with self.subTest(flag=field, value=value), self.assertRaises(RuntimeError):
                    PROBE.verify_result({**row, "allocation_evidence": {
                        **row["allocation_evidence"], field: value}}, 0, "resource")

    def test_complete_and_release_proofs_reject_malformed_native_types(self):
        complete = dict(parse_status=0, selection_status=0, decode_status=0,
                        compared_samples=12, comparison_attempted_samples=12,
                        query_status=0, cleanup_verified=True)
        release = dict(**{k: v for k, v in complete.items() if k != "cleanup_verified"},
                       cleanup_status=5, cleanup_failures=1, repeated_cleanup_status=5,
                       cleanup_drain_status=0, state_destroy_invocations=1, state_destroy_status=5,
                       state_destroy_release_callbacks=1, release_rejection_stage="state-destroy",
                       rejected_device_releases=1, outstanding_device_bytes=0,
                       outstanding_pinned_bytes=0, cleanup_verified=False)
        PROBE.verify_result(complete, 12, "complete")
        PROBE.verify_release_failure(release, 12, 1)
        for field in complete:
            value = "false" if field == "cleanup_verified" else float(complete[field])
            with self.subTest(complete=field), self.assertRaises(RuntimeError):
                PROBE.verify_result({**complete, field: value}, 12, "complete")
        for field in release:
            with self.subTest(release=field), self.assertRaises(RuntimeError):
                value = float(release[field]) if type(release[field]) in (int, bool) else None
                PROBE.verify_release_failure({**release, field: value}, 12, 1)
        with self.assertRaises(RuntimeError):
            PROBE.verify_release_failure(release, 12, True)

    def test_native_json_rejects_nonfinite_values_and_nonobjects(self):
        for raw in ('{"count":NaN}', '{"count":Infinity}', '{"count":-Infinity}',
                    '{"nested":[NaN]}', '{"count":1e309}', '{"count":1.0}',
                    'null', '[]', 'true', '1', '"text"'):
            with self.subTest(raw=raw), self.assertRaises(RuntimeError):
                PROBE.load_json(raw)
        self.assertEqual(PROBE.load_json('{"valid":true,"count":1}'), {"valid": True, "count": 1})

    def test_generator_cli_rejects_incomplete_population(self):
        document = json.loads(self.original)
        document["fixtures"] = document["fixtures"][:1]
        self.manifest.write_text(json.dumps(document))
        result = subprocess.run([sys.executable, "-m", "scripts.generate_jpeg2000_components",
                                 "--verify", "--output", self.directory], cwd=ROOT,
                                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)

    def test_generation_is_byte_reproducible_with_fixed_provenance(self):
        with tempfile.TemporaryDirectory(prefix="cugeo-components-repeat-") as directory:
            other = Path(directory)
            generate(other)
            originals = {p.name: p.read_bytes() for p in self.directory.iterdir()}
            repeated = {p.name: p.read_bytes() for p in other.iterdir()}
            self.assertEqual(originals, repeated)
            self.assertTrue(all(f["source"]["provenance"]["retrieved_on"] == PROVENANCE_DATE
                                for f in verify(other)))

    def test_early_cli_failure_replaces_stale_success(self):
        with tempfile.TemporaryDirectory(prefix="cugeo-components-failure-") as directory:
            output = Path(directory)
            for admitted in (False, True):
                (output / "result.json").write_text('{"success":true,"old":true}')
                argv = [sys.executable, ROOT / "tools/qualify-jpeg2000-components.py",
                        "--output", output]
                for option in ("sdk-prefix", "sdk-wheel", "cuda-root"):
                    argv.extend([f"--{option}", output / "missing"])
                if admitted:
                    argv.append("--admitted")
                result = subprocess.run(list(map(str, argv)), capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                report = json.loads((output / "result.json").read_text())
                self.assertFalse(report["success"])
                self.assertNotIn("old", report)

    def test_free_callback_report_preserves_cleanup_and_primary_codes(self):
        # The raw qualification contract requires one injected state-destroy error
        # after a nonempty comparison, complete cleanup and idempotent close.
        row = dict(parse_status=0, selection_status=0, decode_status=0, query_status=0,
                   cleanup_status=5, cleanup_failures=1, cleanup_verified=False, repeated_cleanup_status=5,
                   compared_samples=12, comparison_attempted_samples=12,
                   cleanup_drain_status=0, state_destroy_invocations=1, state_destroy_status=5,
                   state_destroy_release_callbacks=2, release_rejection_stage="state-destroy",
                   rejected_device_releases=1, outstanding_device_bytes=0, outstanding_pinned_bytes=0)
        PROBE.verify_release_failure(row, 12, 1)
        mismatch = {**row, "compared_samples": 0}
        PROBE.verify_release_failure(mismatch, 12, 2, pixel_mismatch=True)
        for field, value in (("decode_status", 6), ("cleanup_status", 0), ("cleanup_verified", True),
                             ("cleanup_failures", 0), ("cleanup_failures", 2),
                             ("repeated_cleanup_status", 0), ("cleanup_drain_status", 1),
                             ("state_destroy_invocations", 0), ("state_destroy_invocations", 2),
                             ("state_destroy_status", 0), ("state_destroy_release_callbacks", 0),
                             ("release_rejection_stage", "decode"), ("release_rejection_stage", "other"),
                             ("rejected_device_releases", 0), ("rejected_device_releases", 2),
                             ("comparison_attempted_samples", 0), ("comparison_attempted_samples", 11),
                             ("outstanding_device_bytes", 1), ("outstanding_pinned_bytes", 1)):
            for pixel_mismatch in (False, True):
                with self.subTest(field=field, value=value, mismatch=pixel_mismatch):
                    base = mismatch if pixel_mismatch else row
                    with self.assertRaises(RuntimeError):
                        PROBE.verify_release_failure({**base, field: value}, 12,
                                                     2 if pixel_mismatch else 1,
                                                     pixel_mismatch=pixel_mismatch)
        for base, samples, code, pixel_mismatch in ((row, 12, 0, False), (row, 12, 2, False),
                                                   (mismatch, 12, 1, True), (mismatch, 0, 2, True)):
            with self.assertRaises(RuntimeError):
                PROBE.verify_release_failure(base, samples, code, pixel_mismatch=pixel_mismatch)
        for field in row:
            with self.subTest(missing=field), self.assertRaises(RuntimeError):
                PROBE.verify_release_failure({k: v for k, v in row.items() if k != field}, 12, 1)

    def test_pixel_mismatch_requires_nonempty_comparison_attempt(self):
        row = dict(parse_status=0, selection_status=0, decode_status=0, query_status=0,
                   compared_samples=0, comparison_attempted_samples=12)
        PROBE.verify_comparison(row, 12, pixel_mismatch=True)
        for samples, attempted in ((0, 0), (12, 0), (12, 11)):
            with self.assertRaises(RuntimeError):
                PROBE.verify_comparison({**row, "comparison_attempted_samples": attempted},
                                        samples, pixel_mismatch=True)

    def suite_transport_files(self, directory):
        output = Path(directory)
        args = SimpleNamespace(output=output, device="0", sdk_prefix=output / "sdk", sdk_wheel=output / "sdk.whl")
        (output / "fixtures").symlink_to(self.directory, target_is_directory=True)
        binary, library = output / "probe", output / "libnvjpeg2k.so.0"
        binary.write_bytes(b"probe transport")
        library.write_bytes(b"SDK discovery transport")
        sdk = {"library": str(library)}
        (output / "identity.json").write_text(json.dumps({**sdk,
            "binary_sha256": PROBE.sha256(binary), "linked_library_sha256": {str(library): PROBE.sha256(library)},
            "fixture_manifest_sha256": PROBE.sha256(self.manifest)}))
        return args, sdk

    def test_failed_probes_reach_all_populations_and_record_every_failure(self):
        records = PROBE.corpus(self.directory)
        with tempfile.TemporaryDirectory(prefix="cugeo-components-run-") as directory:
            args, sdk = self.suite_transport_files(directory)
            (args.output / "result.json").write_text('{"success":true,"old":true}')
            failed = subprocess.CompletedProcess([], 9, "{}", "injected probe failure")
            def preparation(argv, **kwargs):
                if str(argv[-1]) == "--resource-controls":
                    return '{"resource_evidence_controls":true}'
                if argv[0] == "ldd":
                    return f"libnvjpeg2k.so.0 => {sdk['library']} (0x1234)"
                return "host fake"
            with patch.object(PROBE, "sdk_identity", return_value=sdk), \
                    patch.object(PROBE, "command", side_effect=preparation), \
                    patch.object(PROBE.subprocess, "run", return_value=failed), self.assertRaises(RuntimeError):
                PROBE.run_suite(args)
            report = json.loads((args.output / "result.json").read_text())
        self.assertFalse(report["success"])
        self.assertNotIn("old", report)
        self.assertEqual(report["phase"], "native")
        rows = report["cases"] + report["controls"]
        self.assertEqual({r["fixture"] for r in rows}, {r["id"] for r in records})
        self.assertEqual(len(report["failures"]), len(rows))
        c9 = {r["id"] for r in records if r["structure"]["components"] == 9}
        for mode in ("resource", "corrupt", "unsupported", "release-error"):
            self.assertEqual({r["fixture"] for r in rows if r["mode"] == mode}, c9)
        self.assertEqual({r["fixture"] for r in report["resource_failures"]}, c9)

    def test_suite_transport_checks_each_control_and_preserves_other_populations(self):
        records = PROBE.corpus(self.directory)
        sources = {f["artifact"]["path"]: (self.directory / f["oracle"]["pixels"]["path"]).read_bytes()
                   for f in records}
        target = next(f for f in records if f["structure"]["components"] == 9)
        with tempfile.TemporaryDirectory(prefix="cugeo-components-transport-") as directory:
            args, sdk = self.suite_transport_files(directory)
            binary = args.output / "probe"
            baseline = None
            for fault in (None, "resource-six", "early-release", "empty-attempt", "mismatch-cleanup",
                          "extra-cleanup", "missing-cleanup", "resource-missing", "resource-stale",
                          "resource-owner", "resource-operation"):
                swaps = []

                def transport(argv, **kwargs):
                    if argv[:2] == [sys.executable, str(PROBE.GPU_RUN)]:
                        return subprocess.CompletedProcess(argv, 0, "", "")
                    if argv[0] == "nvidia-smi":
                        return subprocess.CompletedProcess(argv, 0, "host fake GPU", "")
                    if argv[0] == "ldd":
                        return subprocess.CompletedProcess(argv, 0, f"libnvjpeg2k.so.0 => {sdk['library']} (0x1234)", "")
                    self.assertEqual(argv[0], str(binary))
                    if argv[1:] == ["--resource-controls"]:
                        return subprocess.CompletedProcess(argv, 0, '{"resource_evidence_controls":true}', "")
                    encoded, oracle, width, height, bands, bits, selection, mode = argv[1:]
                    expected = Path(oracle).read_bytes()
                    row = dict(parse_status=0, selection_status=0, decode_status=0, query_status=0,
                               compared_samples=0, comparison_attempted_samples=0,
                               cleanup_status=0, cleanup_failures=0, cleanup_verified=True,
                               repeated_cleanup_status=0, outstanding_device_bytes=0, outstanding_pinned_bytes=0,
                               rejected_device_allocations=0, rejected_device_releases=0,
                               cleanup_drain_status=0, state_destroy_invocations=1, state_destroy_status=0,
                               state_destroy_release_callbacks=1, release_rejection_stage="none")
                    code = 0
                    if not expected:
                        code = 3
                        row.update(parse_status=-1, selection_status=-1, decode_status=-1)
                    elif mode == "corrupt":
                        row.update(parse_status=3, selection_status=-1, decode_status=-1)
                    elif mode == "unsupported":
                        row.update(selection_status=4, decode_status=-1)
                    elif mode == "resource":
                        row.update(decode_status=6 if fault == "resource-six" else 5,
                                   rejected_device_allocations=1, decode_operation=1, resource_failure_proven=True,
                                   allocation_evidence=dict(before=0, after=1, operation=1,
                                                            owner_matches=True, allocation=True))
                        if Path(encoded).name == target["artifact"]["path"] and fault and fault.startswith("resource-") and fault != "resource-six":
                            row["decode_status"] = 6
                            if fault == "resource-missing":
                                row["allocation_evidence"] = {}
                            else:
                                field, value = {"resource-stale": ("before", 1), "resource-owner": ("owner_matches", False),
                                                "resource-operation": ("operation", 2)}[fault]
                                row["allocation_evidence"][field] = value
                            swaps.append(None)
                    else:
                        raw = sources[Path(encoded).name]
                        ids = list(range(int(bands))) if selection == "all" else list(map(int, selection.split(",")))
                        actual = bytes(raw[p + c] for p in range(0, len(raw), int(bands)) for c in ids)
                        self.assertEqual(len(actual), int(width) * int(height) * len(ids))
                        mismatch = actual != expected
                        code = 2 if mismatch else 0
                        row.update(comparison_attempted_samples=len(actual),
                                   compared_samples=0 if mismatch else len(actual))
                        if mode == "release-error":
                            code = 2 if mismatch else 1
                            row.update(cleanup_status=5, cleanup_failures=1, cleanup_verified=False,
                                       repeated_cleanup_status=5, state_destroy_status=5,
                                       rejected_device_releases=1, release_rejection_stage="state-destroy")
                        wrong_value = (mode == "complete" and selection == "all"
                                       and expected == raw[:-1] + bytes([raw[-1] ^ 1]))
                        if Path(encoded).name == target["artifact"]["path"]:
                            if fault == "early-release" and mode == "release-error" and not mismatch:
                                row.update(decode_status=6, cleanup_status=0, cleanup_failures=0,
                                           cleanup_verified=True, repeated_cleanup_status=0,
                                           state_destroy_status=0, release_rejection_stage="other",
                                           compared_samples=0, comparison_attempted_samples=0)
                                swaps.append("free-callback")
                            elif fault == "empty-attempt" and wrong_value:
                                row["comparison_attempted_samples"] = 0
                                swaps.append("wrong-value")
                            elif fault == "mismatch-cleanup" and wrong_value:
                                row["cleanup_verified"] = False
                                swaps.append("wrong-value")
                            elif fault in ("extra-cleanup", "missing-cleanup") and mode == "release-error" and not mismatch:
                                if fault == "extra-cleanup":
                                    row["cleanup_failures"] = 2
                                else:
                                    del row["cleanup_failures"]
                                swaps.append("free-callback")
                    return subprocess.CompletedProcess(argv, code, json.dumps(row), "")

                with self.subTest(fault=fault), patch.object(PROBE, "sdk_identity", return_value=sdk), \
                        patch.object(PROBE.subprocess, "run", side_effect=transport):
                    error = None
                    try:
                        PROBE.run_suite(args)
                    except RuntimeError as caught:
                        error = caught
                    report = json.loads((args.output / "result.json").read_text())
                    rows = {(r["fixture"], r["mode"], tuple(r["ids"]), r.get("control")): r
                            for r in report["cases"] + report["controls"]}
                    if fault in (None, "resource-six"):
                        if fault is None:
                            baseline = rows
                        self.assertIsNone(error)
                        self.assertTrue(report["success"])
                        self.assertEqual(report["phase"], "complete")
                        self.assertEqual(report["failures"], [])
                        self.assertEqual(report["resource_failures"], [])
                        self.assertEqual({r[0] for r in rows}, {f["id"] for f in records})
                        for fixture in records:
                            population = [r for r in rows if r[0] == fixture["id"]]
                            modes = {r[1] for r in population}
                            expected_modes = {"complete"}
                            if fixture["structure"]["components"] == 9:
                                expected_modes |= {"corrupt", "unsupported", "resource", "release-error"}
                                self.assertEqual({r[3] for r in population if r[3]},
                                                 {"wrong-component", "wrong-order", "wrong-value", "empty-comparison",
                                                  "free-callback", "free-callback-and-pixel-error"})
                            self.assertEqual(modes, expected_modes)
                        if fault == "resource-six":
                            self.assertEqual(rows.keys(), baseline.keys())
                            self.assertTrue(all(r["decode_status"] == 6 for r in report["cases"] if r["mode"] == "resource"))
                    else:
                        self.assertIsNotNone(error)
                        self.assertFalse(report["success"])
                        self.assertEqual(len(swaps), 1)
                        mode = "resource" if swaps[0] is None else "release-error" if swaps[0] == "free-callback" else "complete"
                        self.assertEqual([(f["fixture"], f["mode"], f["control"]) for f in report["failures"]],
                                         [(target["id"], mode, swaps[0])])
                        self.assertEqual(rows.keys(), baseline.keys())
                        for key, row in rows.items():
                            if (key[0], key[1], key[3]) != (target["id"], mode, swaps[0]):
                                self.assertEqual(row, baseline[key])


class ReleaseIdentityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prefix, wheel = os.environ.get("NVJPEG2K_ROOT"), os.environ.get("NVJPEG2K_WHEEL")
        if not prefix or not wheel:
            raise unittest.SkipTest("set NVJPEG2K_ROOT and NVJPEG2K_WHEEL for offline release identity controls")
        cls.prefix, cls.wheel = Path(prefix).resolve(), Path(wheel).resolve()

    def test_public_wheel_matches_installed_release(self):
        identity = PROBE.sdk_identity(self.prefix, self.wheel)
        self.assertEqual(identity["sdk_version"], "0.12.0.58")
        self.assertEqual(identity["wheel_sha256"],
                         "ab7792d78611c86e74fc797f49d92fc4ad329214aac3b42fa0f43efa073f09e8")

    def test_wrong_and_missing_wheel_reject(self):
        with tempfile.TemporaryDirectory() as directory:
            wheel = Path(directory) / "wrong.whl"
            with self.assertRaises(FileNotFoundError):
                PROBE.sdk_identity(self.prefix, wheel)
            wheel.write_bytes(b"untrusted release artifact")
            with self.assertRaises(RuntimeError):
                PROBE.sdk_identity(self.prefix, wheel)

    def test_missing_sdk_rejects(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(RuntimeError):
                PROBE.sdk_identity(Path(directory) / "nvidia/nvjpeg2k", self.wheel)

    def test_changed_and_missing_release_files_and_metadata_reject(self):
        with tempfile.TemporaryDirectory() as directory:
            site = Path(directory)
            prefix = site / "nvidia/nvjpeg2k"
            shutil.copytree(self.prefix, prefix)
            metadata = next(self.prefix.parents[1].glob("nvidia_nvjpeg2k_cu13-*.dist-info"))
            shutil.copytree(metadata, site / metadata.name)
            PROBE.sdk_identity(prefix, self.wheel)
            for relative in ("include/nvjpeg2k.h", "include/nvjpeg2k_version.h",
                             "lib/libnvjpeg2k.so.0", metadata.name + "/METADATA"):
                path = site / relative if relative.startswith(metadata.name) else prefix / relative
                original = path.read_bytes()
                for missing in (False, True):
                    with self.subTest(file=relative, missing=missing):
                        if missing:
                            path.unlink()
                        elif relative.endswith("METADATA"):
                            path.write_bytes(original.replace(b"0.12.0.58", b"0.11.0.51"))
                        else:
                            path.write_bytes(original + b"changed")
                        with self.assertRaises((RuntimeError, FileNotFoundError)):
                            PROBE.sdk_identity(prefix, self.wheel)
                        path.write_bytes(original)

    def test_wrong_missing_and_ambiguous_linkage_reject(self):
        library = (self.prefix / "lib/libnvjpeg2k.so.0").resolve()
        line = f"libnvjpeg2k.so.0 => {library} (0x1234)"
        PROBE.verify_linkage(line, library)
        for linkage in ("", "libnvjpeg2k.so.0 => not found", line + "\n" + line,
                        "libnvjpeg2k.so.0 => /wrong/libnvjpeg2k.so.0 (0x1234)"):
            with self.subTest(linkage=linkage), self.assertRaises(RuntimeError):
                PROBE.verify_linkage(linkage, library)


if __name__ == "__main__":
    unittest.main()
