# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier check that the PostgreSQL connector capture records the current reference identity,
by the shared owner `oracle_manifest.check_identity`. The capture's files, hashes and cases are
checked by `crates/execution/tests/planning/postgis_capture.rs`."""
from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import oracle_manifest  # noqa: E402

MANIFEST = ROOT / "crates/execution/tests/fixtures/postgis-copy-capture/manifest.json"
RECORDED = json.loads(MANIFEST.read_text())["reference"]


class PostgisCopyCaptureIdentityTests(unittest.TestCase):
    def refused(self, recorded: dict) -> None:
        with self.assertRaises(oracle_manifest.StoredOracleError):
            oracle_manifest.check_identity(recorded)

    def test_recorded_identity_is_the_current_pin(self) -> None:
        oracle_manifest.check_identity(RECORDED)

    def test_the_recorded_aarch64_build_passes(self) -> None:
        recorded = {**RECORDED, "build": oracle_manifest.RECORDED_BUILD}
        oracle_manifest.check_identity(recorded)

    def test_identity_drift_is_refused(self) -> None:
        for key, value in {"data_directory": "/srv/pgdata", "initdb": "--locale=en_US.UTF-8",
                           "postgis": "3.6.5 deadbee", "build": "postgis/postgis:other"}.items():
            with self.subTest(key=key):
                self.refused({**copy.deepcopy(RECORDED), key: value})

    def test_a_pin_with_another_data_mount_is_refused(self) -> None:
        with mock.patch.dict(oracle_manifest.PIN, {"data_mount": "/srv/other"}):
            self.refused(RECORDED)


if __name__ == "__main__":
    unittest.main()
