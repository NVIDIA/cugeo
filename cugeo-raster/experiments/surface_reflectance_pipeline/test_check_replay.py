# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand CPU admission checks over synthetic replay JSON packets.

Run with the raster uv project: python -m unittest -v test_check_replay.
These packets exercise checker admission, not CUDA execution or radiometry.
"""

import copy
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import check_replay
from run import DEFAULT_OUTPUT_DEMAND, OutputDemand


class ReplayDemandTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.manifest = self.directory / "manifest.json"

    def packet(self, demand=None, *, bypass=False):
        demand = asdict(DEFAULT_OUTPUT_DEMAND) if demand is None else demand
        bands = ("B04", "B8A", "B12")
        declarations, rows = [], []
        for index in range(2):
            identity = {"product_id": f"mechanical-{index}", "observation_index": 0}
            inputs = []
            for band in bands:
                config = {
                    "calibration": {"band": band},
                    "resolution": 10 if band == "B04" else 20,
                    "spacecraft": "S2B",
                    "hashes": {"lut": "a" * 64},
                    "paths": {"granule": identity["product_id"]},
                    "destination": {"width": 2, "height": 2},
                }
                path = self.directory / f"{index}-{band}.json"
                raw = json.dumps(config).encode()
                path.write_bytes(raw)
                inputs.append(
                    {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}
                )
            declarations.append({**identity, "inputs": inputs})
            # Three final keys plus the DDV-only B04/20 key; bypass uploads
            # two DDV tables and one table per band and requested mode.
            uploads = (
                2 + len(bands) * len(demand["resampling"])
                if bypass
                else 4
                if index == 0
                else 0
            )
            rows.append(
                {
                    **identity,
                    "receipt": {"bands": list(bands)},
                    "outputs": {
                        "integrity": {
                            band: {
                                mode: {"total_pixels": 4, "finite_surface_pixels": 3}
                                for mode in demand["resampling"]
                            }
                            for band in bands
                        }
                    },
                    "prepared_tables": {
                        "work": {
                            "uploads_completed": uploads,
                            "upload_bytes": uploads * 172032,
                        },
                        "after": {
                            "active_bytes": 0,
                            "live_borrows": 0,
                            "retained_budget_bytes": 0 if bypass else 2752512,
                        },
                    },
                    "caller_pool_used_bytes_after_release": 0,
                }
            )
        self.manifest.write_text(json.dumps({"observations": declarations}))
        source = Path(check_replay.__file__).parent
        return {
            "source_sha256": {
                name: hashlib.sha256((source / name).read_bytes()).hexdigest()
                for name in (
                    "run.py",
                    "operation.py",
                    "multiband.py",
                    "multigranule.py",
                    "check_multigranule.py",
                    "prepared_tables.py",
                    "lut_resources.py",
                )
            },
            "manifest_sha256": hashlib.sha256(self.manifest.read_bytes()).hexdigest(),
            "output_demand": copy.deepcopy(demand),
            "observations": rows,
            "caller_pool_used_bytes_before_workload": 0,
            "prepared_tables": {
                "after": {
                    "retained_high_water_bytes": 688128,
                    "retained_budget_bytes": 2752512,
                    "active_high_water_bytes": 0,
                    "active_budget_bytes": 344064,
                    "source_high_water_bytes": 425984,
                    "source_budget_bytes": 1048576,
                },
                "closed": dict.fromkeys(
                    (
                        "retained_bytes",
                        "active_bytes",
                        "source_bytes",
                        "source_records",
                        "live_borrows",
                    ),
                    0,
                ),
            },
        }

    def check(self, packet, *, bypass=False):
        return check_replay.check(
            self.manifest, packet, "bypass" if bypass else "compatible"
        )

    def test_default_and_selected_requests_remain_supported(self):
        demands = (
            DEFAULT_OUTPUT_DEMAND,
            OutputDemand(("bilinear",), ("surface",), False),
            OutputDemand(("nearest",), ("surface",), True),
            OutputDemand(("bilinear", "nearest"), ("surface", "encoded"), False),
        )
        for demand in demands:
            for bypass in (False, True):
                with self.subTest(demand=demand, bypass=bypass):
                    result = self.check(
                        self.packet(asdict(demand), bypass=bypass), bypass=bypass
                    )
                    self.assertTrue(result["execution_contract_passed"])
                    self.assertFalse(result["independent_numerical_qualification"])
                    self.assertGreater(result["observations"], 0)

    def test_empty_unknown_and_duplicate_modes_are_rejected(self):
        for modes in ([], ["unknown"], ["bilinear", "bilinear"]):
            for bypass in (False, True):
                with self.subTest(modes=modes, bypass=bypass):
                    demand = {**asdict(DEFAULT_OUTPUT_DEMAND), "resampling": modes}
                    packet = self.packet(demand, bypass=bypass)
                    with self.assertRaises(ValueError):
                        self.check(packet, bypass=bypass)

    def test_invalid_materializations_are_rejected(self):
        for values in (
            [],
            ["encoded"],
            ["unknown"],
            ["surface", "surface"],
            ["surface", "unknown"],
        ):
            with self.subTest(values=values):
                packet = self.packet()
                packet["output_demand"]["materializations"] = values
                with self.assertRaises(ValueError):
                    self.check(packet)

    def test_invalid_diagnostics_are_rejected(self):
        packet = self.packet()
        packet["output_demand"]["diagnostics"] = 1
        with self.assertRaises(TypeError):
            self.check(packet)

    def test_missing_demand_and_fields_are_rejected(self):
        for field in (None, "resampling", "materializations", "diagnostics"):
            with self.subTest(field=field):
                packet = self.packet()
                if field is None:
                    del packet["output_demand"]
                else:
                    del packet["output_demand"][field]
                with self.assertRaises(KeyError):
                    self.check(packet)

    def test_demand_is_validated_before_observations(self):
        packet = self.packet()
        packet["output_demand"]["resampling"] = []
        del packet["observations"]
        with self.assertRaises(ValueError):
            self.check(packet)

    def test_missing_empty_and_incomplete_output_data_are_rejected(self):
        for change in (
            "observations",
            "empty",
            "integrity",
            "band",
            "mode",
            "finite",
            "pixels",
        ):
            with self.subTest(change=change):
                packet = self.packet()
                row = packet["observations"][0]
                if change == "observations":
                    del packet["observations"]
                elif change == "empty":
                    packet["observations"] = []
                elif change == "integrity":
                    del row["outputs"]["integrity"]
                elif change == "band":
                    del row["outputs"]["integrity"]["B04"]
                elif change == "mode":
                    del row["outputs"]["integrity"]["B04"]["bilinear"]
                else:
                    field = row["outputs"]["integrity"]["B04"]["bilinear"]
                    field[
                        "finite_surface_pixels"
                        if change == "finite"
                        else "total_pixels"
                    ] = 0
                with self.assertRaises((KeyError, ValueError)):
                    self.check(packet)

    def test_identity_count_and_cleanup_guards_remain_active(self):
        for change in (
            "source",
            "operation-source",
            "missing-operation-source",
            "manifest",
            "config",
            "observation",
            "uploads",
            "active",
            "closed",
        ):
            with self.subTest(change=change):
                packet = self.packet()
                row = packet["observations"][0]
                if change == "source":
                    packet["source_sha256"]["run.py"] = "0" * 64
                elif change == "operation-source":
                    packet["source_sha256"]["operation.py"] = "0" * 64
                elif change == "missing-operation-source":
                    del packet["source_sha256"]["operation.py"]
                elif change == "manifest":
                    packet["manifest_sha256"] = "0" * 64
                elif change == "config":
                    (self.directory / "0-B04.json").write_text("{}")
                elif change == "observation":
                    row["product_id"] = "relabeled"
                elif change == "uploads":
                    row["prepared_tables"]["work"]["uploads_completed"] += 1
                    row["prepared_tables"]["work"]["upload_bytes"] += 172032
                elif change == "active":
                    row["prepared_tables"]["after"]["live_borrows"] = 1
                else:
                    packet["prepared_tables"]["closed"]["source_records"] = 1
                with self.assertRaises(ValueError):
                    self.check(packet)

    def test_actual_cli_accepts_nonempty_and_rejects_malformed_packets(self):
        for modes in (["bilinear"], [], ["unknown"]):
            with self.subTest(modes=modes):
                packet = self.packet(
                    {**asdict(DEFAULT_OUTPUT_DEMAND), "resampling": modes}
                )
                source = self.directory / "result.json"
                source.write_text(json.dumps(packet))
                output = self.directory / "checked.json"
                output.unlink(missing_ok=True)
                result = subprocess.run(
                    [
                        sys.executable,
                        check_replay.__file__,
                        "--manifest",
                        str(self.manifest),
                        "--result",
                        str(source),
                        "--mode",
                        "compatible",
                        "--output",
                        str(output),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if modes == ["bilinear"]:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertTrue(
                        json.loads(output.read_text())["execution_contract_passed"]
                    )
                else:
                    self.assertEqual(result.returncode, 1, result.stderr)
                    self.assertIn("ValueError:", result.stderr)
                    self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
