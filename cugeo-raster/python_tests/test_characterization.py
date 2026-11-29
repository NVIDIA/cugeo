# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

from benchmarks.characterization.common import environment_identity, repository_identity
from benchmarks.characterization.ledger import generate_ledger
from benchmarks.characterization.packet import (
    _canonical_cpu_io_backend,
    nvtiff_batch_packets,
    unmeasured_packet,
)
from benchmarks.characterization.report import aggregate, build_comparisons


ROOT = pathlib.Path(__file__).resolve().parents[1]


class CharacterizationTests(unittest.TestCase):
    def test_legacy_direct_gdal_backend_name_is_normalized(self):
        self.assertEqual(
            _canonical_cpu_io_backend("gdal-python-rasterio"),
            "gdal-direct-python",
        )
        self.assertEqual(_canonical_cpu_io_backend("rasterio"), "rasterio")

    def test_diagnostics_module_reports_the_loaded_artifact(self):
        from cugeo.raster import diagnostics

        self.assertTrue(diagnostics.capabilities()["native_tiff"])

    def test_artifact_ledger_keeps_unsupported_and_unmeasured_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "ledger.json"
            ledger = generate_ledger(
                output=path,
                features=[],
                evidence_paths=[],
                data_root=pathlib.Path(directory),
            )
            self.assertEqual(ledger["packet_type"], "capability-ledger")
            rows = {row["id"]: row for row in ledger["rows"]}
            self.assertEqual(rows["storage.gds"]["maturity"], "unsupported")
            self.assertEqual(
                rows["annual-state.pipeline.python"]["evidence"], "unmeasured"
            )
            self.assertTrue(path.is_file())

    def test_unmeasured_packet_validates_and_unlike_boundaries_are_rejected(self):
        identity = repository_identity([])
        environment = environment_identity(ROOT)
        packet = unmeasured_packet(
            row_id="affine.sample.host",
            operation="affine sampling",
            semantic_variant="identity:nearest",
            reason="test",
            identity=identity,
            environment=environment,
        )
        first = json.loads(json.dumps(packet))
        second = json.loads(json.dumps(packet))
        for value, boundary in ((first, "boundary-a"), (second, "boundary-b")):
            value["status"] = "passed"
            value["reason"] = None
            value["correctness"]["status"] = "passed"
            value["timing"]["repetitions"] = 1
            value["timing"]["raw_samples_seconds"] = [0.001]
            value["timing"]["summary_seconds"] = {
                "median": 0.001,
                "p10": 0.001,
                "p90": 0.001,
                "mad": 0.0,
                "count": 1,
            }
            value["workload"]["timing_boundary"] = boundary
        with tempfile.TemporaryDirectory() as directory:
            ledger = generate_ledger(
                output=pathlib.Path(directory) / "ledger.json",
                features=[],
                evidence_paths=[],
                data_root=pathlib.Path(directory),
            )
        with self.assertRaisesRegex(ValueError, "unlike timing boundaries"):
            aggregate(ledger, [first, second])

    def test_orchestrator_and_annual_generator_dry_runs_are_read_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            characterize = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/characterize.py"),
                    "--profile",
                    "smoke",
                    "--only",
                    "capabilities,affine",
                    "--data-root",
                    str(root / "data"),
                    "--results-root",
                    str(root / "results"),
                    "--dry-run",
                ],
                cwd=ROOT,
                check=True,
                text=True,
                stdout=subprocess.PIPE,
            )
            plan = json.loads(characterize.stdout)
            self.assertTrue(plan["dry_run"])
            self.assertFalse((root / "results").exists())
            generated = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/generate_annual_state.py"),
                    "--profile",
                    "smoke",
                    "--data-root",
                    str(root / "data"),
                    "--dry-run",
                ],
                cwd=ROOT,
                check=True,
                text=True,
                stdout=subprocess.PIPE,
            )
            recipe = json.loads(generated.stdout)
            self.assertGreater(recipe["estimated_bytes"], 0)
            self.assertFalse((root / "data").exists())

    def test_every_registered_runner_exists(self):
        registry = json.loads(
            (ROOT / "benchmarks/characterization/runners.json").read_text()
        )
        for runner in registry["runners"]:
            self.assertTrue((ROOT / runner["path"]).exists(), runner["id"])

    def test_deferred_nvtiff_result_remains_explicit_unmeasured_evidence(self):
        identity = repository_identity([])
        environment = environment_identity(ROOT)
        packets = nvtiff_batch_packets(
            {
                "status": "deferred-contended",
                "reason": "GPU is busy",
            },
            raw_path=pathlib.Path("raw/nvtiff.json"),
            identity=identity,
            environment=environment,
        )
        self.assertEqual(packets[0]["status"], "deferred-contended")
        self.assertEqual(packets[0]["correctness"]["status"], "not-run")
        self.assertFalse(packets[0]["evidence"]["qualifies_capability"])

    def test_scorecard_omits_unsupported_and_unmeasured_rows(self):
        identity = repository_identity([])
        environment = environment_identity(ROOT)
        unmeasured = unmeasured_packet(
            row_id="affine.sample.host",
            operation="affine sampling",
            semantic_variant="identity:nearest",
            reason="test",
            identity=identity,
            environment=environment,
        )
        unsupported = unmeasured_packet(
            row_id="storage.gds",
            operation="GDS read",
            semantic_variant="test",
            reason="test",
            identity=identity,
            environment=environment,
        )
        unsupported["status"] = "passed"
        unsupported["reason"] = None
        unsupported["correctness"]["status"] = "passed"
        unsupported["workload"]["implementation"] = "cugeo-raster-test"
        unsupported["timing"].update(
            {
                "repetitions": 1,
                "raw_samples_seconds": [0.01],
                "summary_seconds": {
                    "median": 0.01,
                    "p10": 0.01,
                    "p90": 0.01,
                    "mad": 0.0,
                    "count": 1,
                },
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            ledger = generate_ledger(
                output=pathlib.Path(directory) / "ledger.json",
                features=[],
                evidence_paths=[],
                data_root=pathlib.Path(directory),
            )
        markdown, html, _ = aggregate(ledger, [unmeasured, unsupported])
        self.assertIn("No measured correctness-passing supported operations", markdown)
        self.assertNotIn("storage.gds", markdown)
        self.assertNotIn("storage.gds", html)
        self.assertEqual(html.count("<table"), 1)

    def test_scorecard_reports_matched_absolute_and_relative_results(self):
        identity = repository_identity([])
        environment = environment_identity(ROOT)
        packets = []
        for implementation, cold, warm in (
            ("cugeo-raster-host", 0.03, 0.02),
            ("numpy-reference", 0.12, 0.10),
        ):
            packet = unmeasured_packet(
                row_id="affine.sample.host",
                operation="affine sampling",
                semantic_variant="identity:nearest",
                reason="test",
                identity=identity,
                environment=environment,
            )
            packet["status"] = "passed"
            packet["reason"] = None
            packet["correctness"]["status"] = "passed"
            packet["workload"].update(
                {
                    "implementation": implementation,
                    "comparison_group": "affine:identity:nearest:test",
                    "timing_boundary": "matched caller wall",
                }
            )
            packet["timing"].update(
                {
                    "cold_wall_seconds": cold,
                    "repetitions": 1,
                    "raw_samples_seconds": [warm],
                    "summary_seconds": {
                        "median": warm,
                        "p10": warm,
                        "p90": warm,
                        "mad": 0.0,
                        "count": 1,
                    },
                }
            )
            packet["bytes"]["decoded"] = 2**30
            packets.append(packet)

        comparisons = build_comparisons(packets)
        self.assertEqual(len(comparisons), 1)
        self.assertEqual(comparisons[0]["cold_comparison"], "cugeo-raster 4.00× faster")
        self.assertEqual(comparisons[0]["warm_comparison"], "cugeo-raster 5.00× faster")
        self.assertEqual(comparisons[0]["throughput_ratio"], 5.0)
        with tempfile.TemporaryDirectory() as directory:
            ledger = generate_ledger(
                output=pathlib.Path(directory) / "ledger.json",
                features=[],
                evidence_paths=[],
                data_root=pathlib.Path(directory),
            )
        markdown, _, _ = aggregate(ledger, packets)
        self.assertIn(
            "| Capability | Operation | cugeo-raster-host | numpy-reference |",
            markdown,
        )
        self.assertEqual(markdown.count("`affine:identity:nearest:test`"), 1)
        self.assertIn("cold 30.000 ms", markdown)
        self.assertIn("cold 4.00× faster", markdown)
        self.assertIn("warm 5.00× faster", markdown)
        self.assertIn("throughput 5.00×", markdown)

    def test_trend_tool_groups_only_strictly_compatible_packets(self):
        identity = repository_identity([])
        environment = environment_identity(ROOT)
        packet = unmeasured_packet(
            row_id="layout.copy.host",
            operation="layout copy",
            semantic_variant="bip-to-bsq",
            reason="test",
            identity=identity,
            environment=environment,
        )
        packet["status"] = "passed"
        packet["reason"] = None
        packet["correctness"]["status"] = "passed"
        packet["timing"]["repetitions"] = 1
        packet["timing"]["raw_samples_seconds"] = [0.01]
        packet["timing"]["summary_seconds"] = {
            "median": 0.01,
            "p10": 0.01,
            "p90": 0.01,
            "mad": 0.0,
            "count": 1,
        }
        with tempfile.TemporaryDirectory() as directory:
            roots = []
            for index, median in enumerate((0.01, 0.011)):
                run_root = pathlib.Path(directory) / f"run-{index}"
                packets = run_root / "packets"
                packets.mkdir(parents=True)
                document = json.loads(json.dumps(packet))
                document["timing"]["raw_samples_seconds"] = [median]
                for key in ("median", "p10", "p90"):
                    document["timing"]["summary_seconds"][key] = median
                packet_path = packets / "000.json"
                packet_path.write_text(json.dumps(document))
                (run_root / "run.json").write_text(
                    json.dumps({"packets": [str(packet_path)]})
                )
                roots.append(run_root)
            completed = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/compare_characterizations.py"),
                    *map(str, roots),
                    "--allow-dirty",
                ],
                cwd=ROOT,
                check=True,
                text=True,
                stdout=subprocess.PIPE,
            )
        report = json.loads(completed.stdout)
        self.assertEqual(len(report["compatible_trends"]), 1)
        self.assertEqual(
            report["compatible_trends"][0]["threshold_status"],
            "insufficient-history",
        )


if __name__ == "__main__":
    unittest.main()
