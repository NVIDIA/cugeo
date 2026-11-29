#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run pilot Session tests and report their stage outcomes through GPU admission.

    tools/gpu_run --timeout 600 -- uv run python tools/pilot_workflow_status.py

Exits 1 when a test fails or skips, or when the records lack a case, form or
run that a required workflow's fixture manifest declares.
"""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tests import test_cugeo as pilot


def main():
    pilot._PILOT_RECORDING = []
    suite = unittest.defaultTestLoader.loadTestsFromNames(pilot._PILOT_METHODS)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    pilot._pilot_report(pilot._PILOT_RECORDING)
    missing = pilot._pilot_coverage_gaps(pilot._PILOT_RECORDING)
    for gap in missing:
        print("MISSING", " ".join(gap))
    return 0 if result.wasSuccessful() and not result.skipped and not missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
