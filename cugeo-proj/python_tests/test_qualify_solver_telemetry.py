# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import pathlib
import unittest

import numpy as np


ROOT = pathlib.Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location(
    "qualify_solver_telemetry", ROOT / "tools/qualify_solver_telemetry.py"
)
assert SPEC is not None and SPEC.loader is not None
telemetry = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(telemetry)


class TestSolverTelemetry(unittest.TestCase):
    def test_record_layout_matches_private_cuda_contract(self):
        self.assertEqual(telemetry.RECORD_DTYPE.itemsize, 37 * 8)
        self.assertEqual(len(telemetry.SOLVERS), 19)
        self.assertEqual(telemetry.FORCE_GUARDED_PATH, 0xFFFFFFFE)

    def test_serialization_requires_complete_terminal_and_histogram_counts(self):
        rows = np.zeros(len(telemetry.SOLVERS), dtype=telemetry.RECORD_DTYPE)
        rows[0]["invocations"] = 2
        rows[0]["successes"] = 2
        rows[0]["iterations"][3] = 2
        serialized = telemetry.serialize_records(rows)
        self.assertEqual(serialized[0]["iterations"], {"3": 2})
        self.assertEqual(serialized[0]["fallback_fraction"], 0.0)

        rows[0]["iterations"][3] = 1
        with self.assertRaisesRegex(telemetry.TelemetryError, "histogram"):
            telemetry.serialize_records(rows)

    def test_default_profiles_cover_each_instrumented_projection_group(self):
        required_profiles = {
            "custom-eck4-authalic-sphere",
            "custom-moll-authalic-sphere",
            "custom-sinusoidal-wgs84",
            "custom-robin-authalic-sphere",
            "custom-hotine-oblique-mercator-a-michigan",
            "custom-aea-ellipsoidal-north",
            "custom-wgs84-oblique-stereographic",
            "custom-winkel-tripel-conventional",
            "epsg-4087-world-equidistant-cylindrical",
        }
        self.assertTrue(required_profiles.issubset(telemetry.DEFAULT_PROFILES))

    def test_quiet_nan_check_rejects_signaling_nan(self):
        quiet = np.array([0x7FF8000000000000], dtype=np.uint64).view(np.float64)
        signaling = np.array([0x7FF0000000000001], dtype=np.uint64).view(np.float64)
        self.assertTrue(telemetry.all_quiet_nans(quiet))
        self.assertFalse(telemetry.all_quiet_nans(signaling))


if __name__ == "__main__":
    unittest.main()
