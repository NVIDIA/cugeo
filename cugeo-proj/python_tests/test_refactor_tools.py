# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import os
import pathlib
import struct
import sys
import unittest
from unittest import mock


ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class TestRefactorBaseline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.baseline = _load(
            "refactor_baseline", ROOT / "tools/refactor_baseline.py"
        )

    def test_float_record_preserves_bits_and_quiet_nan(self):
        quiet_nan = struct.unpack(">d", bytes.fromhex("7ff8000000000042"))[0]
        record = self.baseline._float_record(quiet_nan)
        self.assertEqual(record["bits_hex"], "7ff8000000000042")
        self.assertTrue(record["is_nan"])
        self.assertTrue(record["is_quiet_nan"])


class TestVerificationRunner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tools.cugeo_proj_dev.qa import verify

        cls.verify = verify

    def test_gpu_lane_reports_missing_device_as_untested(self):
        with mock.patch.object(self.verify, "_cuda_reason", return_value="no device"):
            lane = self.verify.gpu_lane()
        self.assertEqual(lane.status, "UNTESTED")
        self.assertEqual(lane.reason, "no device")

    def _gpu_lane(self, harness, python, oracle):
        with mock.patch.object(self.verify, "_cuda_reason", return_value=None), \
                mock.patch.object(self.verify, "_run_step", side_effect=[harness, python]), \
                mock.patch.object(self.verify, "_proj_oracle_step", return_value=oracle):
            return self.verify.gpu_lane()

    def test_gpu_lane_reports_untested_cases_as_partial(self):
        harness = self.verify.Step("gpu-runtime", ["./tools/test-gpu.sh"], "FAILED", 78, 0.01)
        python = self.verify.Step("python-cuda-tests", ["pytest"], "PASSED", 0, 0.01)
        oracle = self.verify.Step("proj-oracle", ["pytest"], "PASSED", 0, 0.01)
        lane = self._gpu_lane(harness, python, oracle)
        self.assertEqual(lane.status, "PARTIAL")
        self.assertIn("UNTESTED", lane.reason)

    def test_gpu_lane_fails_when_python_cuda_tests_fail(self):
        harness = self.verify.Step("gpu-runtime", ["./tools/test-gpu.sh"], "FAILED", 78, 0.01)
        python = self.verify.Step("python-cuda-tests", ["pytest"], "FAILED", 1, 0.01)
        oracle = self.verify.Step("proj-oracle", ["pytest"], "PASSED", 0, 0.01)
        self.assertEqual(self._gpu_lane(harness, python, oracle).status, "FAILED")

    def test_gpu_lane_without_the_proj_oracle_is_untested(self):
        harness = self.verify.Step("gpu-runtime", ["./tools/test-gpu.sh"], "PASSED", 0, 0.01)
        python = self.verify.Step("python-cuda-tests", ["pytest"], "PASSED", 0, 0.01)
        oracle = self.verify.Step("proj-oracle", ["pytest"], "UNTESTED", None, 0.0, "no pyproj")
        lane = self._gpu_lane(harness, python, oracle)
        self.assertEqual(lane.status, "UNTESTED")
        self.assertEqual(lane.reason, "no pyproj")

    def test_proj_oracle_is_untested_unless_pyproj_links_the_runtime_release(self):
        for oracle in (None, "9.8.1"):
            with self.subTest(oracle=oracle), \
                    mock.patch.object(
                        self.verify,
                        "_proj_versions",
                        return_value={"oracle": oracle, "runtime": "9.4.0"},
                    ), \
                    mock.patch.object(self.verify, "_run_step") as run:
                step = self.verify._proj_oracle_step("lib.so", {})
            self.assertEqual(step.status, "UNTESTED")
            self.assertIn("9.4.0", step.reason)
            run.assert_not_called()
        passed = self.verify.Step("proj-oracle", ["pytest"], "PASSED", 0, 0.01)
        with mock.patch.object(
            self.verify, "_proj_versions", return_value={"oracle": "9.4.0", "runtime": "9.4.0"}
        ), mock.patch.object(self.verify, "_run_step", return_value=passed) as run:
            self.assertIs(self.verify._proj_oracle_step("lib.so", {}), passed)
        command = run.call_args.args[1]
        for path in self.verify.PROJ_ORACLE_TESTS:
            self.assertIn(path, command)
        self.assertEqual(run.call_args.kwargs["env"]["CUGEO_PROJ_REQUIRE_PROJ_ORACLE"], "1")

    def test_only_passed_lanes_exit_zero(self):
        for status, code in (("PASSED", 0), ("PARTIAL", 78), ("UNTESTED", 78), ("FAILED", 1)):
            lane = self.verify.Lane("host", status, [])
            with self.subTest(status=status), \
                    mock.patch.dict(self.verify.LANES, {"host": lambda lane=lane: lane}), \
                    mock.patch("sys.argv", ["verify", "host", "--record", os.devnull]), \
                    mock.patch.object(pathlib.Path, "write_text"):
                self.assertEqual(self.verify.main(), code)

    def test_packaging_requires_one_wheel_and_records_checks(self):
        for count in (0, 1, 2):
            def run_step(name, command, **kwargs):
                if name == "package-build":
                    directory = pathlib.Path(command[command.index("--dist-dir") + 1])
                    for index in range(count):
                        (directory / f"cugeo_proj-{index}.whl").touch()
                return self.verify.Step(name, list(command), "PASSED", 0, 0.0)

            completed = mock.Mock(stdout="/tmp/site\n")
            with self.subTest(count=count), \
                    mock.patch.object(pathlib.Path, "is_file", return_value=True), \
                    mock.patch.object(self.verify, "_run_step", side_effect=run_step), \
                    mock.patch.object(self.verify.subprocess, "run", return_value=completed), \
                    mock.patch.object(self.verify.shutil, "copytree"):
                lane = self.verify.packaging_lane()
            self.assertEqual(lane.status, "PASSED" if count == 1 else "FAILED")
            if count == 1:
                self.assertTrue({"package-dependency", "package-install", "package-check", "package-smoke"}.issubset(
                    {step.name for step in lane.steps}
                ))
            else:
                self.assertIn(str(count), lane.reason)

    def test_failed_step_fails_lane(self):
        step = self.verify.Step("test", ["false"], "FAILED", 1, 0.01)
        self.assertEqual(self.verify._lane_status([step]), "FAILED")


if __name__ == "__main__":
    unittest.main()
