# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier registration of the exact arithmetic generator and manifest check."""

import unittest
from unittest.mock import patch

from scripts.generate_geolocation_numeric import main


class GeolocationNumeric(unittest.TestCase):
    def test_fraction_generator_and_manifest(self):
        with patch("sys.argv", ["generate_geolocation_numeric.py", "--check"]):
            main()
