# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline provenance and completeness of the frozen cast projections."""

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
import geography_cast_fixture


class GeographyCastFixture(unittest.TestCase):
    def test_frozen_casts_match_independent_model_and_projections(self):
        geography_cast_fixture.check()


if __name__ == '__main__':
    unittest.main()
