# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
GENERATOR_PATH = ROOT / "scripts/generate_portable_tiff_fixtures.py"
SPEC = importlib.util.spec_from_file_location("portable_tiff_fixture_generator", GENERATOR_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"cannot load {GENERATOR_PATH}")
GENERATOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GENERATOR)


class PortableTiffCodecEvidenceTests(unittest.TestCase):
    def test_libtiff_identity_requires_exact_first_line(self) -> None:
        expected = GENERATOR.EXPECTED_LIBTIFF_PREFIX
        self.assertEqual(
            GENERATOR.verified_libtiff_identity(f"{expected}\nCopyright details"),
            expected,
        )
        with self.assertRaisesRegex(RuntimeError, "4\\.5\\.10"):
            GENERATOR.verified_libtiff_identity("LIBTIFF, Version 4.5.10")


if __name__ == "__main__":
    unittest.main()
