# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fail-closed checks of the declared Nsight kernel-configuration input boundary."""
import contextlib
import io
import importlib.util
from pathlib import Path
import sqlite3
import tempfile
import unittest

SOURCE = Path(__file__).resolve().parents[2] / "backends/cuda/tests/geometry/region_union_launch_coverage.py"
SPEC = importlib.util.spec_from_file_location("region_union_launch_coverage", SOURCE)
coverage = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(coverage)


class LaunchCoverage(unittest.TestCase):
    def trace(self, path, rows):
        with sqlite3.connect(path) as database:
            database.execute('CREATE TABLE StringIds(id INTEGER, value TEXT)')
            database.executemany('INSERT INTO StringIds VALUES (?,?)', [(1, 'kernel'), (2, '_Z6kernelv')])
            database.execute('CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL('
                             'demangledName INTEGER,mangledName INTEGER,blockX INTEGER,'
                             'blockY INTEGER,blockZ INTEGER,dynamicSharedMemory INTEGER)')
            database.executemany('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?,?)', rows)

    def test_complete_configuration_union(self):
        with tempfile.TemporaryDirectory() as directory:
            full, first, second = [Path(directory) / name for name in ['full', 'first', 'second']]
            a, b = (1, 2, 32, 1, 1, 0), (1, 2, 64, 2, 1, 1024)
            self.trace(full, [a, b, a])
            self.trace(first, [a])
            self.trace(second, [b])
            with contextlib.redirect_stdout(io.StringIO()):
                result = coverage.check(full, [first, second])
                self.assertEqual(result['full_launches'], 3)
                self.assertEqual(result['missing'], [])
                with self.assertRaises(ValueError):
                    coverage.check(full, [first])
                with self.assertRaises(ValueError):
                    coverage.check(full, [])

    def test_empty_unresolved_and_invalid_trace(self):
        with tempfile.TemporaryDirectory() as directory:
            for index, rows in enumerate([[], [(99, 2, 32, 1, 1, 0)],
                                           [(1, 99, 32, 1, 1, 0)],
                                           [(1, 2, 0, 1, 1, 0)],
                                           [(1, 2, 32, 1, 1, -1)]]):
                path = Path(directory) / str(index)
                self.trace(path, rows)
                with self.assertRaises(ValueError):
                    coverage.configurations(path)
            with self.assertRaises(sqlite3.Error):
                coverage.configurations(Path(directory) / 'absent')

    def test_ambiguous_kernel_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'ambiguous'
            self.trace(path, [(1, 2, 32, 1, 1, 0), (1, 3, 32, 1, 1, 0)])
            with sqlite3.connect(path) as database:
                database.execute('INSERT INTO StringIds VALUES(3, ?)', ('_Z6kernelIiEvT_',))
            with self.assertRaises(ValueError):
                coverage.configurations(path)
