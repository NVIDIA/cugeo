# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier checks of portable target selection and explicit component overrides."""

import subprocess
import tempfile
import unittest
from pathlib import Path


MODULE = Path(__file__).resolve().parents[2] / "backends/cuda/cmake/CudaArchitectures.cmake"


class CudaArchitecturesTests(unittest.TestCase):
    def resolve(self, output, status=0, override=None):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            compiler = root / "nvcc"
            compiler.write_text(f"#!/bin/sh\ncat <<'CODES'\n{output}\nCODES\nexit {status}\n")
            compiler.chmod(0o755)
            script = root / "resolve.cmake"
            script.write_text(
                'cmake_minimum_required(VERSION 3.28)\n'
                f'include("{MODULE}")\n'
                f'set(CMAKE_CUDA_COMPILER "{compiler}")\n'
                'set(CMAKE_CUDA_ARCHITECTURES 86)\n'
                + (f'set(component "{override}" CACHE STRING "override")\n' if override is not None else "")
                + 'cugeo_geometry_cuda_default_architectures(component)\n'
                'file(WRITE "${CMAKE_CURRENT_LIST_DIR}/targets" "${component}")\n'
                'if(NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "86")\n'
                '  message(FATAL_ERROR "global architecture override changed")\n'
                'endif()\n'
            )
            result = subprocess.run(["cmake", "-P", str(script)], capture_output=True, text=True)
            targets = (root / "targets").read_text() if (root / "targets").exists() else None
            return result, targets

    def test_portable_targets(self):
        result, targets = self.resolve("sm_75\nsm_80\nsm_86\nsm_89\nsm_90\nsm_100\nsm_120")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(targets, "80-virtual;80-real;86-real;89-real;90-real;100-real;120-real")

    def test_compiler_subset(self):
        result, targets = self.resolve("sm_75\nsm_80\nsm_90a\nsm_100f\nsm_121")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(targets, "80-virtual;80-real")

    def test_overrides_without_compiler_query(self):
        for override in ("89", "80-real;80-virtual;90-real", "OFF"):
            with self.subTest(override=override):
                result, targets = self.resolve("", status=1, override=override)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(targets, override)

    def test_missing_minimum_fails(self):
        result, targets = self.resolve("sm_75\nsm_89")
        self.assertNotEqual(result.returncode, 0)
        self.assertIsNone(targets)

    def test_query_failure_fails(self):
        result, targets = self.resolve("sm_80", status=1)
        self.assertNotEqual(result.returncode, 0)
        self.assertIsNone(targets)

    def test_unrecognized_output_fails(self):
        result, targets = self.resolve("compiler diagnostic")
        self.assertNotEqual(result.returncode, 0)
        self.assertIsNone(targets)
