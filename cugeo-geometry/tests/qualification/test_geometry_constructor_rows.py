# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier freshness and corruption control for standalone SDK constructor rows."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'backends/cuda/tools/constructor_rows.py'
spec = importlib.util.spec_from_file_location('constructor_rows', SOURCE)
assert spec is not None and spec.loader is not None
rows = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rows)


class ConstructorRows(unittest.TestCase):
    def test_standalone_rows_match_retained_capture(self):
        self.assertEqual(rows.OUTPUT.read_text(), rows.render())
        self.assertEqual(rows.RUST_OUTPUT.read_text(), rows.render_rust())

    def test_changed_standalone_answer_is_rejected(self):
        expected = rows.render()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'rows.hpp'
            rust_output = Path(directory) / 'constructor_point.rs'
            rust_output.write_text(rows.render_rust())
            with mock.patch.object(rows, 'OUTPUT', output), \
                 mock.patch.object(rows, 'RUST_OUTPUT', rust_output), \
                 mock.patch.object(sys, 'argv', ['constructor_rows.py', 'check']):
                for changed in ('', expected.replace('0x3ff0000000000000ull', '0x0000000000000000ull', 1)):
                    self.assertNotEqual(changed, expected)
                    output.write_text(changed)
                    with self.assertRaises(SystemExit):
                        rows.main()
                output.write_text(expected)
                rows.main()
                rust_output.write_text(rows.render_rust().replace('240', '241', 1))
                with self.assertRaises(SystemExit):
                    rows.main()
