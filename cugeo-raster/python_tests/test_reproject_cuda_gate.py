# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import pathlib
import subprocess
import sys
import tempfile
import unittest


RASTER_ROOT = pathlib.Path(__file__).resolve().parents[1]


class ReprojectCudaGateTests(unittest.TestCase):
    def _run_entry(self, root, *, required, discovered=None, outcome=None):
        trace = root / "cuda-loads.txt"
        (root / "sitecustomize.py").write_text(
            """
import ctypes
import ctypes.util
import os
import pathlib
import unittest

trace = pathlib.Path(os.environ['CUGEO_RASTER_TEST_CUDA_LOADS'])
find_library = ctypes.util.find_library
load_library = ctypes.CDLL

def find(name):
    if name == 'cudart':
        trace.write_text(trace.read_text() + 'find\\n' if trace.exists() else 'find\\n')
        return os.environ.get('CUGEO_RASTER_TEST_CUDART_FOUND')
    return find_library(name)

def load(name, *args, **kwargs):
    if 'cudart' in str(name):
        with trace.open('a') as output:
            output.write('load\\n')
        raise OSError('controlled CUDA runtime load failure')
    return load_library(name, *args, **kwargs)

ctypes.util.find_library = find
ctypes.CDLL = load

outcome = os.environ.get('CUGEO_RASTER_TEST_OUTCOME')
if outcome:
    original = unittest.TestLoader.loadTestsFromModule
    def load_tests(self, module, *args, **kwargs):
        if module.__name__ == '__main__':
            if outcome == 'empty':
                return unittest.TestSuite()
            case = module.ReprojectCudaRuntimeTests
            if outcome in ('class_skip', 'module_skip', 'class_error'):
                def fixture(*args):
                    if outcome == 'class_error':
                        raise RuntimeError('controlled fixture error')
                    raise unittest.SkipTest('controlled fixture skip')
                if outcome == 'module_skip':
                    module.setUpModule = fixture
                else:
                    case.setUpClass = classmethod(fixture)
            elif outcome in ('all_subtests_skip', 'mixed', 'mixed_subtests'):
                case.setUpClass = classmethod(lambda cls: None)
                names = self.getTestCaseNames(case)
                def skipped(self):
                    self.skipTest('controlled optional skip')
                def subtests(self):
                    with self.subTest(index=0):
                        if outcome == 'all_subtests_skip':
                            self.skipTest('controlled optional skip')
                    with self.subTest(index=1):
                        self.skipTest('controlled optional skip')
                def succeeded(self):
                    pass
                for index, name in enumerate(names):
                    if outcome == 'all_subtests_skip':
                        replacement = subtests
                    elif index == 0:
                        replacement = subtests if outcome == 'mixed_subtests' else succeeded
                    else:
                        replacement = skipped
                    setattr(case, name, replacement)
        return original(self, module, *args, **kwargs)
    unittest.TestLoader.loadTestsFromModule = load_tests
""",
            encoding="utf-8",
        )
        env = os.environ.copy()
        env.pop("CUGEO_RASTER_RUN_CUDA_REPROJECT", None)
        env.pop("CUGEO_RASTER_LIBRARY", None)
        env.update(
            PYTHONPATH=os.pathsep.join((str(root), str(RASTER_ROOT))),
            CUGEO_RASTER_TEST_CUDA_LOADS=str(trace),
        )
        if required:
            env["CUGEO_RASTER_RUN_CUDA_REPROJECT"] = "1"
        if discovered is not None:
            env["CUGEO_RASTER_TEST_CUDART_FOUND"] = discovered
        if outcome is not None:
            env["CUGEO_RASTER_TEST_OUTCOME"] = outcome
        result = subprocess.run(
            [sys.executable, "-m", "python_tests.test_reproject_cuda_runtime"],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        return result, trace.read_text() if trace.exists() else ""

    def test_unrequested_host_run_skips_without_loading_cuda(self):
        with tempfile.TemporaryDirectory() as temporary:
            result, loads = self._run_entry(pathlib.Path(temporary), required=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertRegex(result.stderr, r"OK \(skipped=[1-9]\d*\)")
        self.assertEqual(loads, "")

    def test_required_run_fails_when_runtime_cannot_load(self):
        for discovered in (None, "libcudart.so.unavailable"):
            with self.subTest(discovered=discovered):
                with tempfile.TemporaryDirectory() as temporary:
                    result, loads = self._run_entry(
                        pathlib.Path(temporary), required=True, discovered=discovered
                    )
                self.assertNotEqual(result.returncode, 0)
                self.assertRegex(result.stderr, r"FAILED \(errors=[1-9]\d*\)")
                self.assertNotIn("OK (skipped=", result.stderr)
                self.assertIn("find\n", loads)
                self.assertIn("load\n", loads)

    def test_required_run_fails_when_no_case_is_loaded(self):
        with tempfile.TemporaryDirectory() as temporary:
            result, loads = self._run_entry(
                pathlib.Path(temporary), required=True, outcome="empty"
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertRegex(result.stderr, r"Ran 0 tests")
        self.assertEqual(loads, "")

    def test_required_run_fails_when_a_fixture_skips_every_case(self):
        for outcome in ("class_skip", "module_skip"):
            with self.subTest(outcome=outcome):
                with tempfile.TemporaryDirectory() as temporary:
                    result, loads = self._run_entry(
                        pathlib.Path(temporary), required=True, outcome=outcome
                    )
                self.assertNotEqual(result.returncode, 0, result.stderr)
                self.assertRegex(result.stderr, r"Ran 0 tests")
                self.assertEqual(loads, "")

    def test_required_run_fails_when_every_subtest_skips(self):
        with tempfile.TemporaryDirectory() as temporary:
            result, loads = self._run_entry(
                pathlib.Path(temporary), required=True, outcome="all_subtests_skip"
            )
        self.assertNotEqual(result.returncode, 0, result.stderr)
        self.assertEqual(loads, "")

    def test_required_run_accepts_success_with_optional_skips(self):
        for outcome in ("mixed", "mixed_subtests"):
            with self.subTest(outcome=outcome):
                with tempfile.TemporaryDirectory() as temporary:
                    result, loads = self._run_entry(
                        pathlib.Path(temporary), required=True, outcome=outcome
                    )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(loads, "")

    def test_required_run_propagates_fixture_errors(self):
        with tempfile.TemporaryDirectory() as temporary:
            result, loads = self._run_entry(
                pathlib.Path(temporary), required=True, outcome="class_error"
            )
        self.assertNotEqual(result.returncode, 0, result.stderr)
        self.assertRegex(result.stderr, r"FAILED \(errors=[1-9]\d*\)")
        self.assertEqual(loads, "")

    def test_fail_open_runtime_skip_mutation_is_rejected(self):
        source = (RASTER_ROOT / "python_tests/test_reproject_cuda_runtime.py").read_text(
            encoding="utf-8"
        )
        mutated = source.replace(
            'raise RuntimeError("CUDA Runtime is unavailable")',
            'raise unittest.SkipTest("CUDA Runtime is unavailable")',
        )
        self.assertNotEqual(mutated, source)
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            suite = root / "python_tests/test_reproject_cuda_runtime.py"
            suite.parent.mkdir()
            suite.write_text(mutated, encoding="utf-8")
            result, loads = self._run_entry(root, required=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertRegex(result.stderr, r"OK \(skipped=[1-9]\d*\)")
        self.assertIn("load\n", loads)


if __name__ == "__main__":
    unittest.main()
