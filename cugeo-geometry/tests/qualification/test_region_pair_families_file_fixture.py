# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier integrity of the derived resident input; no reference service is used."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import manifest_cases  # noqa: E402


class DerivedResidentInputTests(unittest.TestCase):
    def test_resident_subset_preserves_pinned_rows_and_provenance(self):
        generator = manifest_cases.generator("tools/region_pair_families_file_fixture.py")
        generator.resident_subset(check=True)
