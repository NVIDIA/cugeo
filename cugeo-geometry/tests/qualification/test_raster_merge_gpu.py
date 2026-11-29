# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier controls of the real Raster plan executor at its process boundary."""

import ctypes as ct
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest import mock
import xml.etree.ElementTree as ET

REPO = Path(__file__).resolve().parents[3]
DELEGATE = REPO / "cugeo-raster/tools/test-merge-gpu.sh"
spec = importlib.util.spec_from_file_location("raster_merge_gpu", REPO / "cugeo-raster/tools/run-merge-gpu.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class PytestEnvironment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.environment = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.environment.cleanup)
        prefix = Path(cls.environment.name) / "python"
        env = dict(os.environ, UV_PROJECT_ENVIRONMENT=str(prefix))
        env.pop("VIRTUAL_ENV", None)
        # Process fixtures use only the locked pytest closure.
        subprocess.run(["uv", "sync", "--project", str(REPO / "cugeo-raster"), "--locked", "--extra", "test",
                        "--no-default-groups", "--no-dev", "--no-install-project", "--no-install-package", "cugeo-proj",
                        "--no-install-package", "numpy", "--no-install-package", "affine",
                        "--python", sys.executable], env=env, check=True)
        cls.python = str(prefix / "bin/python")


class RpcPendingCoverage(PytestEnvironment):
    def report(self, name, window="observed"):
        return "RPC pending window: " + json.dumps({"test": name, "window": window}) + "\n"

    def test_normal_requires_every_window_and_instrumented_requires_every_report(self):
        expected={
            "python_tests.test_rpc_transform_gpu.RpcDeviceTests.test_retirement_keeps_complete_backings_until_completion",
            "python_tests.test_rpc_transform_gpu.RpcDeviceTests.test_warmed_large_dem_enqueue_returns_before_producer_release",
            "python_tests.test_rpc_correction_gpu.CorrectedRpcDeviceTests.test_retirement_keeps_complete_backings_until_completion",
            "python_tests.test_rpc_correction_gpu.CorrectedRpcDeviceTests.test_warmed_large_dem_enqueue_returns_before_producer_release",
            "python_tests.test_rpc_transform_gpu.RpcDeviceTests.test_completed_dem_retirement_does_not_wait_for_next_producer",
            "python_tests.test_rpc_correction_gpu.CorrectedRpcDeviceTests.test_completed_dem_retirement_does_not_wait_for_next_producer",
        }
        self.assertEqual(runner.RPC_PENDING_TESTS,expected)
        names=sorted(runner.RPC_PENDING_TESTS)
        positive="".join(self.report(name) for name in names)
        self.assertEqual(runner.rpc_pending_windows(positive,require_observed=True),
                         {name:"observed" for name in names})
        completed="".join(self.report(name,"unavailable") for name in names)
        self.assertEqual(runner.rpc_pending_windows(completed,require_observed=False),
                         {name:"unavailable" for name in names})
        for output in (completed, self.report(names[0],"unavailable")
                       +"".join(self.report(name) for name in names[1:])):
            with self.subTest(output=output),self.assertRaises(ValueError):
                runner.rpc_pending_windows(output,require_observed=True)
        invalid=("", positive.splitlines()[0]+"\n", positive+self.report(names[0]),
                 positive+self.report("unknown"),positive.replace('"observed"','"skipped"',1),
                 positive+"RPC pending window: {}\n",positive+"RPC pending window: invalid\n")
        for output in invalid:
            for required in (False,True):
                with self.subTest(output=output,required=required),self.assertRaises(ValueError):
                    runner.rpc_pending_windows(output,require_observed=required)

    def test_real_pytest_transports_windows_and_normal_gate_refuses_missing_or_completed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            package=root/"python_tests";package.mkdir()
            (package/"__init__.py").touch()
            env=dict(os.environ,PYTHONPATH=str(root),PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
                     PYTHONDONTWRITEBYTECODE="1")
            env.pop("PYTEST_ADDOPTS",None)
            controller=root/"compute-sanitizer"
            controller.write_text(f"#!{sys.executable}\nimport os,sys\nos.execv(sys.argv[1],sys.argv[1:])\n")
            controller.chmod(0o755)
            for state in ("observed","unavailable","missing","duplicate","restored","instrumented"):
                with self.subTest(state=state):
                    for owner in runner.RPC_POINT_CLASSES:
                        module,cls=owner.rsplit(".",1)
                        body="import json,unittest\nclass "+cls+"(unittest.TestCase):\n"
                        for name in sorted(runner.RPC_PENDING_TESTS):
                            if not name.startswith(owner+"."):continue
                            method=name.rsplit(".",1)[1]
                            row=self.report(name,"unavailable" if state in ("unavailable","instrumented") else "observed")
                            body+=f"    def {method}(self):\n        assert 3*7==21\n"
                            if state!="missing":body+=f"        print('\\n'+{row!r},flush=True)\n"
                            if state=="duplicate":body+=f"        print('\\n'+{row!r},flush=True)\n"
                        (root/(module.replace(".","/")+".py")).write_text(body)
                    logs=root/state;logs.mkdir()
                    run=runner.Run(logs,env,root=root,suite="point-observation-control")
                    prefix=[str(controller)] if state=="instrumented" else []
                    runner.execute_command(run,"points",[*prefix,self.python,"-m","unittest",*runner.RPC_POINT_CLASSES])
                    failures=ET.parse(logs/"merge.junit.xml").getroot().findall("./testcase/failure")
                    accepted=state in ("observed","restored","instrumented")
                    self.assertEqual(bool(failures),not accepted,(logs/"points.log").read_text())
                    record=json.loads((logs/"points.json").read_text())
                    self.assertEqual(set(record["outcomes"].values()),{"passed"})
                    self.assertEqual(len(record["selected"]),len(runner.RPC_PENDING_TESTS))
                    if accepted:
                        observation=json.loads((logs/"points.pending-windows.json").read_text())
                        self.assertEqual(observation["required"],"reported" if prefix else "observed")
                        self.assertEqual(set(observation["observations"]),runner.RPC_PENDING_TESTS)
                        self.assertEqual(set(observation["observations"].values()),
                                         {"unavailable" if prefix else "observed"})


class StreamGateWords(unittest.TestCase):
    """CPU failure controls for the test gate's allocation and release boundary."""

    def setUp(self):
        path=REPO/"cugeo-raster/python_tests/cuda_stream_gate.py"
        spec=importlib.util.spec_from_file_location("cuda_stream_gate_control",path)
        self.gate=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.gate)
        self.allocations=[];self.waits={};self.drained=set();self.frees=[]
        self.drain_status=0;self.arm_status=0;self.block_arm=False
        def function(call):
            def invoke(*args):return call(*args)
            return invoke
        def allocate(out,size,flags):
            words=(ct.c_uint32*(size//4))();self.allocations.append(words)
            ct.cast(out,ct.POINTER(ct.c_void_p))[0]=ct.addressof(words)
            return 0
        def device(out,host,flags):
            ct.cast(out,ct.POINTER(ct.c_uint64))[0]=host.value
            return 0
        def arm(stream,address,value,flags):
            self.waits.setdefault(stream.value,[]).append(address.value)
            if self.block_arm:
                deadline=time.monotonic()+5
                while ct.c_uint32.from_address(address.value).value==0:
                    if time.monotonic()>deadline:return 1
                    time.sleep(.001)
            return self.arm_status
        def drain(stream):
            self.assertTrue(all(ct.c_uint32.from_address(address).value==1
                                for address in self.waits[stream.value]))
            if self.drain_status==0:self.drained.add(stream.value)
            return self.drain_status
        def free(host):
            self.assertEqual(set(self.waits),self.drained)
            self.frees.append(host.value)
            return 0
        self.driver=SimpleNamespace(**{name:function(call) for name,call in {
            "cuMemHostAlloc":allocate,"cuMemHostGetDevicePointer_v2":device,
            "cuStreamWaitValue32_v2":arm,"cuMemFreeHost":free,
            "cuCtxSetCurrent":lambda context: self.fail("release controller called CUDA"),
        }.items()})
        self.cuda=SimpleNamespace(cudaStreamSynchronize=function(drain))

    def test_group_opens_every_borrower_before_drain_and_allocates_once(self):
        for same in (False,True):
            with self.subTest(same_stream=same):
                self.waits={};self.drained=set()
                before=len(self.allocations);freed=len(self.frees)
                words=self.gate.MappedWords(self.driver,2)
                for index,stream in enumerate((10,10 if same else 11)):
                    self.gate.StreamGate(self.cuda,self.driver,stream,words=words,index=index)
                self.assertEqual(len(self.allocations)-before,1)
                with self.assertRaises(ValueError):
                    self.gate.StreamGate(self.cuda,self.driver,10,words=words,index=0)
                words.close();words.close()
                self.assertEqual(len(self.frees)-freed,1)

    def test_controller_releases_a_blocked_arm_even_when_snapshot_raises(self):
        self.block_arm=True
        def snapshot(reason):
            self.assertEqual(reason,"condition")
            raise ValueError("snapshot failure")
        gate=self.gate.StreamGate(self.cuda,self.driver,10,timeout=5,
                                  open_when=lambda: True,before_open=snapshot)
        self.assertEqual(gate.opened_by,"condition")
        with self.assertRaises(RuntimeError):gate.close()
        self.assertEqual(len(self.frees),1)

    def test_partial_arm_and_failed_drain_retain_words_until_recovery(self):
        words=self.gate.MappedWords(self.driver,2)
        self.gate.StreamGate(self.cuda,self.driver,10,words=words,index=0)
        self.arm_status=1
        with self.assertRaises(RuntimeError):
            self.gate.StreamGate(self.cuda,self.driver,11,words=words,index=1)
        self.drain_status=1
        with self.assertRaises(RuntimeError):words.close()
        self.assertEqual(self.frees,[])
        self.drain_status=0
        words.close()
        self.assertEqual(len(self.frees),1)
        self.waits={};self.drained=set()
        words=self.gate.MappedWords(self.driver,1)
        self.arm_status=0
        gate=self.gate.StreamGate(self.cuda,self.driver,12,words=words)
        gate._watchdog=mock.Mock()
        gate._watchdog.join.side_effect=KeyboardInterrupt
        with self.assertRaises(RuntimeError):words.close()
        self.assertEqual(len(self.frees),1)
        gate._watchdog=None
        words.close()
        self.assertEqual(len(self.frees),2)


class RasterMergeGpu(PytestEnvironment):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.base = Path(cls.environment.name) / "base"
        subprocess.run(["uv", "venv", "--python", sys.executable, str(cls.base)], check=True)

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.logs = self.root / "logs"
        self.logs.mkdir()
        self.env = dict(os.environ, PYTHONPATH=str(REPO / "tools"), PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
                        PYTHONDONTWRITEBYTECODE="1")
        self.env.pop("PYTEST_ADDOPTS", None)
        self.enterContext(mock.patch.object(runner, "RASTER", self.root))

    def execute(self, commands):
        plan = self.root / "commands.jsonl"
        plan.write_text("".join(json.dumps(command) + "\n" for command in commands))
        run = runner.Run(self.logs, self.env, root=self.root, suite="raster-gpu")
        runner.execute_plan(run, plan)
        return ET.parse(self.logs / "merge.junit.xml").getroot()

    def test_real_pytest_failures_skips_subtest_skips_and_empty_selections_fail(self):
        package = self.root / "python_tests"
        package.mkdir()
        (package / "__init__.py").touch()
        cases = {
            "pass": "assert 3 * 7 == 21",
            "fail": "assert 3 * 7 == 22",
            "skip": "self.skipTest('missing prerequisite')",
            "subtest": "with self.subTest(row=1): self.skipTest('missing fixture')",
        }
        for name, body in cases.items():
            with self.subTest(outcome=name):
                (package / "test_selected.py").write_text(
                    "import unittest\nclass Selected(unittest.TestCase):\n    def test_pixels(self):\n        " + body + "\n")
                report = self.execute([["env", f"PYTHONPATH={self.root}", self.python, "-m", "unittest",
                                        "python_tests.test_selected.Selected.test_pixels"]])
                self.assertEqual(bool(report.findall("./testcase/failure")), name != "pass")
                self.assertTrue((self.logs / "step-00.log").is_file())
                self.assertTrue((self.logs / "step-00.json").is_file())
        (package / "test_selected.py").write_text("")
        report = self.execute([[self.python, "-m", "unittest", "python_tests.test_selected"]])
        self.assertTrue(report.findall("./testcase/failure"))

    def test_sanitizer_log_named_python_is_not_selected_as_the_executable(self):
        package = self.root / "python_tests"
        package.mkdir()
        (package / "__init__.py").touch()
        (package / "test_selected.py").write_text("def test_pixels(): assert 3 * 7 == 21\n")
        sanitizer = self.root / "compute-sanitizer"
        sanitizer.write_text(f"#!{sys.executable}\nimport os,sys\n"
            "i=sys.argv.index('--log-file')\nos.execv(sys.argv[i+2],sys.argv[i+2:])\n")
        sanitizer.chmod(0o755)
        self.env["CUGEO_GPU_RECORD_IDENTITIES"] = "1"
        report = self.execute([[str(sanitizer), "--tool", "memcheck", "--log-file", str(self.root / "python-layout.log"),
            "env", f"PYTHONPATH={self.root}", self.python, "-m", "unittest", "python_tests.test_selected"]])
        self.assertFalse(report.findall("./testcase/failure"), (self.logs / "step-00.log").read_text())
        completion = json.loads((self.logs / "step-00.json").read_text())
        self.assertEqual(completion["outcomes"], {"python_tests/test_selected.py::test_pixels": "passed"})

    def test_public_native_runner_records_real_dependencies_with_hostile_shell_options(self):
        binary = self.root / "gpu-smoke"
        subprocess.run(["cc", "-x", "c", "-", "-o", str(binary)], text=True, check=True,
                       input='#include <stdio.h>\nint main(void) { puts("cugeo-raster GPU smoke passed"); }\n')
        env = self.env | {"SHELLOPTS": "braceexpand:nounset:pipefail:xtrace", "CUGEO_GPU_RECORD_IDENTITIES": "1"}
        completed = subprocess.run([sys.executable, str(Path(runner.__file__)), "--run", str(self.logs), str(binary)],
                                   env=env, cwd=self.root, text=True, capture_output=True)
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        self.assertIn("cugeo-raster GPU smoke passed", completed.stdout)
        identity = json.loads(next(self.logs.glob("*/runtime.identity.json")).read_text())
        self.assertTrue(identity["native"]["binaries"])
        self.assertTrue(identity["native"]["dependencies"])

    def test_real_libtest_inventory_rejects_failed_ignored_and_incomplete_execution(self):
        binary = self.root / "debug/deps/native"
        binary.parent.mkdir(parents=True)
        source = self.root / "native.rs"
        source.write_text(
            '#[test] fn pixels() { assert_eq!(3 * 7, 21); }\n'
            '#[test] fn child() { assert!(std::process::Command::new(std::env::current_exe().unwrap())'
            '.args(["--exact", "pixels"]).status().unwrap().success()); }\n'
            '#[test] #[ignore = "requires a GPU and SDK"] fn unavailable() { panic!("missing device"); }\n')
        subprocess.run(["rustc", "--test", str(source), "-o", str(binary)], check=True)
        self.assertFalse(self.execute([[str(binary)]]).findall("./testcase/failure"))
        self.assertTrue(self.execute([[str(binary), "--include-ignored"]]).findall("./testcase/failure"))
        for output in ("", "ignored pixels\n", "ignored: missing SDK pixels\n",
                       "test result: ok. 1 passed;", "failed pixels\n",
                       "ok pixels\nok pixels\n", "ok another\n"):
            with self.subTest(output=output), self.assertRaises(ValueError):
                runner.rust_completion(output, ["pixels"])
        with self.assertRaises(ValueError):
            runner.rust_selection("unrecognized inventory")

    def test_command_plan_and_native_protocol_fail_closed_and_retain_failed_logs(self):
        native = self.root / "gpu-smoke"
        for status, output in ((0, "cugeo-raster GPU smoke passed"), (1, "cugeo-raster GPU smoke passed"),
                               (77, "SKIP unavailable SDK"), (0, "")):
            with self.subTest(status=status, output=output):
                native.write_text(f"#!{sys.executable}\nimport sys\nprint({output!r})\nsys.exit({status})\n")
                native.chmod(0o755)
                report = self.execute([[str(native), ""]])
                self.assertEqual(bool(report.findall("./testcase/failure")), status != 0 or not output)
                self.assertEqual(json.loads((self.logs / "step-00.command.json").read_text())["exit"], status)
        for command in ([str(self.root / "missing-gpu-smoke")], [sys.executable, "-c", "print('PASS')"]):
            with self.subTest(command=command):
                self.assertTrue(self.execute([command]).findall("./testcase/failure"))
                self.assertTrue((self.logs / "step-00.log").is_file())
        for commands in ([], [[]], [[1]], [[""]]):
            with self.subTest(plan=commands), self.assertRaises(ValueError):
                self.execute(commands)

    def test_libtest_panic_is_retained_before_an_incomplete_run_times_out(self):
        binary = self.root / "debug/deps/native"
        binary.parent.mkdir(parents=True)
        binary.write_text(f"#!{sys.executable}\n"
            "import pathlib, sys, threading\n"
            "if '--list' in sys.argv:\n"
            "    print('pixels: test\\nlifetime: test')\n"
            "else:\n"
            "    if '--nocapture' in sys.argv:\n"
            "        print('thread pixels panicked: 21 != 22', flush=True)\n"
            "    pathlib.Path(sys.argv[sys.argv.index('--logfile') + 1]).write_text('failed pixels\\n')\n"
            "    threading.Event().wait()\n")
        binary.chmod(0o755)
        self.env["CUGEO_RASTER_GPU_RUNTIME_TIMEOUT"] = "1"
        report = self.execute([[str(binary), "--include-ignored"]])
        self.assertTrue(report.findall("./testcase/failure"))
        self.assertIn("thread pixels panicked: 21 != 22", (self.logs / "step-00.log").read_text())
        completion = json.loads((self.logs / "step-00.json").read_text())
        self.assertEqual(set(completion["selected"]), {"pixels", "lifetime"})
        self.assertEqual(completion["outcomes"], {"pixels": "failed"})
        self.assertNotEqual(completion["exit"], 0)

    def test_delegate_without_caller_admission_fails_and_retains_junit(self):
        logs = self.root / "unadmitted"
        with mock.patch.dict(os.environ, {"CUGEO_GPU_HELD": "[]"}):
            self.assertEqual(runner.main(self.root / "build", logs), 1)
        report = ET.parse(logs / "raster-gpu-evidence/merge.junit.xml").getroot()
        self.assertTrue(report.findall("./testcase/failure"))

    def test_real_uv_launch_preserves_caller_python_and_explicit_choice(self):
        (self.root / ".venv").symlink_to(Path(self.python).parent.parent, target_is_directory=True)
        env = dict(os.environ, PATH=str(self.base / "bin") + os.pathsep + os.environ["PATH"],
                   UV_PYTHON=self.python, CUGEO_GPU_HELD="[]")
        for key in ("PYTHON", "VIRTUAL_ENV", "UV_PROJECT", "UV_PROJECT_ENVIRONMENT"):
            env.pop(key, None)
        for name, choice, expected in (("caller", None, self.base),
                                       ("explicit", self.python, Path(self.python).parent.parent),
                                       ("missing", str(self.root / "missing-python"), None)):
            with self.subTest(choice=name):
                logs = self.root / name
                selected = env if choice is None else env | {"PYTHON": choice}
                done = subprocess.run(["bash", str(DELEGATE),
                                       str(self.root / "build"), str(logs)], env=selected, cwd=self.root,
                                      capture_output=True, text=True)
                self.assertNotEqual(done.returncode, 0, done.stdout + done.stderr)
                evidence = logs / "raster-gpu-evidence"
                report = ET.parse(evidence / "merge.junit.xml").getroot()
                self.assertIsNotNone(report.find("./testcase[@name='required-selection']/failure"))
                if expected is not None:
                    record = json.loads((evidence / "python-caller.json").read_text())
                    self.assertEqual(Path(record["base"]["prefix"]), expected)
                    self.assertEqual(Path(record["tool"]).parent.parent.resolve(), Path(self.python).parent.parent)
                else:
                    self.assertFalse((evidence / "python-caller.json").exists())


if __name__ == "__main__":
    unittest.main()
