# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier fresh-exec qualification parity, bounded overlap and process/publication failure controls."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools"
BASIC = "import unittest\nclass Checks(unittest.TestCase):\n    def test_ok(self): pass\n"
HEADER = "test\ttier\toutcome\tdetail\tfile\tseconds\texempt"


class ParallelMembershipTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        self.root, self.logs = self.work / "repo", self.work / "logs"
        self.tests = self.root / "tests/qualification"
        self.tests.mkdir(parents=True)
        self.logs.mkdir()
        self.record = self.logs / "python-qualification.tests.tsv"
        # The fixtures expect a merge run, whatever tier the run of this test selects.
        self.env = {k: v for k, v in os.environ.items() if k not in ("CUGEO_RUNNER_JOB_CPUS", "CUGEO_TEST_TIER")}
        self.write("test_a", BASIC)
        self.write("test_b", BASIC)
        self.controller = self.work / "control.py"
        self.controller.write_text(f"""import sys
from pathlib import Path
sys.path.insert(0, {str(TOOLS)!r})
import membership.unittest_parallel as parallel
if len(sys.argv) > 1:
    parallel.WORKER = Path(sys.argv.pop(1))
    if Path({str(self.work / 'expire')!r}).exists():
        raise AssertionError('deadline handshake must begin absent')
    original = parallel.time.monotonic
    parallel.time.monotonic = lambda: original() + (7200 if Path({str(self.work / 'expire')!r}).exists() else 0)
from test_membership import main
sys.exit(main(['--root', {str(self.root)!r}, 'unittest', 'python-qualification', {str(self.logs)!r}]))
""")
        self.addCleanup(self.cleanup_groups)

    def write(self, name, source):
        (self.tests / f"{name}.py").write_text(source)
        # A rewrite of equal size within the bytecode mtime resolution would otherwise import the old source.
        for cached in (self.tests / "__pycache__").glob(f"{name}.*.pyc"):
            cached.unlink()

    def cleanup_groups(self):
        for path in self.work.glob("worker-*.pid"):
            try:
                os.killpg(int(path.read_text()), signal.SIGKILL)
            except ProcessLookupError:  # fail-open-ok: the test's own process group already exited
                pass
            path.unlink()

    def seed_record(self):
        self.record.write_text(f"# root: {self.root}\n{HEADER}\n" +
                               self.expected("test_a") + "\n" + self.expected("test_b") + "\n")

    def run_cli(self, budget=None, worker=None):
        env = self.env if budget is None else self.env | {"CUGEO_RUNNER_JOB_CPUS": budget}
        command = [sys.executable, str(self.controller), *([] if worker is None else [str(worker)])]
        return subprocess.run(command, env=env, capture_output=True, text=True, timeout=30)

    def rows(self):
        lines = self.record.read_text().splitlines()
        self.assertEqual(lines[:2], [f"# root: {self.root}", HEADER])
        fields = [line.split("\t") for line in lines[2:]]
        for row in fields:
            self.assertTrue(row[5] == "-" or float(row[5]) >= 0, row)
            self.assertEqual(row[6], "-")
        return ["\t".join(row[:5]) for row in fields]

    def expected(self, module, name="Checks.test_ok", outcome="pass", detail="-", tier="merge", source=True):
        return "\t".join((f"{module}.{name}", tier, outcome, detail,
                          f"tests/qualification/{module}.py" if source else "-"))

    def test_exact_records_native_fixture_lifetimes_subtests_and_tier_exclusion(self):
        trace = self.work / "module.trace"
        source = f'''import __main__, sys, unittest
from pathlib import Path
sys.path.insert(0, {str(TOOLS)!r})
import tiers
assert __main__.__package__ == 'unittest' and not hasattr(__main__, 'parallel')
state = []
def event(value):
    with Path({str(trace)!r}).open('a') as output: output.write(value + '\\n')
def cleanup():
    event('cleanup')
    state.clear()
def setUpModule():
    event('setup')
    state.append('module')
    unittest.addModuleCleanup(cleanup)
def tearDownModule():
    event('teardown')
    assert state == ['module']
class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert state == ['module']
        state.append('class')
        cls.addClassCleanup(state.pop)
    @classmethod
    def tearDownClass(cls): assert state == ['module', 'class']
    def test_ok(self): self.assertEqual(state, ['module', 'class'])
    def test_fail(self): self.fail('failure')
    def test_error(self): raise ValueError('error')
    def test_skip(self): self.skipTest('skip reason')
    @unittest.expectedFailure
    def test_xfail(self): self.fail('expected')
    @unittest.expectedFailure
    def test_unexpected(self): pass
    def test_subskip(self):
        with self.subTest(row=1): self.skipTest('subskip')
    def test_subfail(self):
        with self.subTest(row=1): self.fail('subfail')
    def test_suberror(self):
        with self.subTest(row=1): raise ValueError('suberror')
    @tiers.tier('nightly')
    def test_tier(self): self.fail('excluded')
class Other(unittest.TestCase):
    def test_ok(self): self.assertEqual(state, ['module'])
'''
        self.write("test_a", source)
        wanted = [self.expected("test_b"), self.expected("test_a", "Other.test_ok")]
        for method, outcome, detail, tier, has_source in (
                ("ok", "pass", "-", "merge", True), ("fail", "fail", "-", "merge", True),
                ("error", "error", "-", "merge", True), ("skip", "skip", "skip reason", "merge", True),
                ("xfail", "pass", "-", "merge", True), ("unexpected", "fail", "-", "merge", True),
                ("subskip (row=1)", "skip", "subskip", "merge", False),
                ("subfail", "fail", "-", "merge", True), ("suberror", "fail", "-", "merge", True),
                ("tier", "skip", "tier nightly: not in a merge run (CUGEO_TEST_TIER=nightly runs it)", "nightly", True)):
            wanted.append(self.expected("test_a", f"Checks.test_{method}", outcome, detail, tier, has_source))
        native = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", str(self.tests)],
                                cwd=self.root, env=self.env, capture_output=True, text=True, timeout=30)
        self.assertEqual(native.returncode, 1, native.stderr)
        expected_trace = ["setup", "teardown", "cleanup"]
        self.assertEqual(trace.read_text().splitlines(), expected_trace)
        for cpus in (None, "1", "5"):
            trace.unlink()
            done = self.run_cli(cpus)
            self.assertEqual(done.returncode, 1, done.stderr)
            self.assertEqual(self.rows(), sorted(wanted))
            self.assertEqual(trace.read_text().splitlines(), expected_trace)

    def test_module_lines_cover_setup_errors_setup_skips_and_empty_files_serially_and_in_parallel(self):
        self.write("test_error", "def setUpModule(): raise RuntimeError('setup')\n" + BASIC)
        self.write("test_skip", "def setUpModule(): raise unittest.SkipTest('no service')\n" + BASIC)
        self.write("test_empty", "VALUE = 1\n")
        for budget in ("1", "5"):
            with self.subTest(budget=budget):
                done = self.run_cli(budget)
                self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
                lines = sorted(line.rsplit(" ", 2)[0] for line in done.stderr.splitlines() if line.startswith("MODULE "))
                self.assertEqual(lines, [f"MODULE tests/qualification/test_{name}.py {tests} tests"
                                         for name, tests in (("a", 1), ("b", 1), ("empty", 0), ("error", 0),
                                                             ("skip", 0))])

    def test_a_test_whose_id_looks_like_a_setup_fixture_runs_as_a_test_serially_and_in_parallel(self):
        self.write("test_shaped", "import unittest\nclass Checks(unittest.TestCase):\n"
                                  "    def id(self): return 'setUpClass (' + super().id() + ')'\n"
                                  "    def test_ok(self): pass\n")
        for budget in ("1", "5"):
            with self.subTest(budget=budget):
                done = self.run_cli(budget)
                self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
                lines = sorted(line.rsplit(" ", 2)[0] for line in done.stderr.splitlines() if line.startswith("MODULE "))
                self.assertEqual(lines, [f"MODULE tests/qualification/test_{name}.py 1 tests"
                                         for name in ("a", "b", "shaped")])

    def test_native_setup_teardown_cleanup_and_aggregate_exits(self):
        for scope in ("Module", "Class"):
            for phase in ("setup", "teardown", "cleanup", "setup_cleanup", "teardown_cleanup"):
                for exception in ("RuntimeError", "unittest.SkipTest"):
                    with self.subTest(scope=scope, phase=phase, exception=exception):
                        owner = "test_a" + (".Checks" if scope == "Class" else "")
                        call = "unittest.addModuleCleanup(boom)" if scope == "Module" else "cls.addClassCleanup(boom)"
                        setup = [call, call] if "cleanup" in phase else []
                        if phase.startswith("setup"):
                            setup.append("boom()")
                        code = "import unittest\ndef boom(): raise " + exception + "('fixture')\n"
                        code += "class Checks(unittest.TestCase):\n    def test_ok(self): pass\n"
                        for name, body in ((f"setUp{scope}", setup or ["pass"]),
                                           (f"tearDown{scope}", ["boom()"] if phase.startswith("teardown") else ["pass"])):
                            code += ("" if scope == "Module" else "    @classmethod\n    ") + f"def {name}({'cls' if scope == 'Class' else ''}):\n"
                            code += "".join(("    " if scope == "Module" else "        ") + line + "\n" for line in body)
                        self.write("test_a", code)
                        outcome = "skip" if exception == "unittest.SkipTest" else "error"
                        fixture = f"{'setUp' if phase.startswith('setup') else 'tearDown'}{scope} ({owner})"
                        wanted = ["\t".join((fixture, "merge", outcome, "fixture" if outcome == "skip" else "-", "-")), self.expected("test_b")]
                        if not phase.startswith("setup"):
                            wanted.append(self.expected("test_a"))
                        for cpus in (None, "5"):
                            done = self.run_cli(cpus)
                            self.assertEqual(done.returncode, 0 if outcome == "skip" else 1, done.stderr)
                            self.assertEqual(self.rows(), sorted(wanted))
        for name in ("test_a", "test_b"):
            self.write(name, "import unittest\ndef setUpModule(): raise ValueError('setup')\n" + BASIC)
        self.assertEqual(self.run_cli("5").returncode, 5)
        self.write("test_b", "")
        self.write("test_a", "")
        self.assertEqual(self.run_cli("5").returncode, 5)

    def test_loading_fallback_and_parallel_import_isolation(self):
        for source, code in ((BASIC + "def load_tests(loader, tests, pattern): return unittest.TestSuite([tests, loader.loadTestsFromTestCase(Checks)])\n", 0),
                             (BASIC + "unittest.addModuleCleanup(lambda: None)\n", 0),
                             ("import module_that_does_not_exist\n", 1)):
            self.write("test_a", source)
            done = self.run_cli("5", self.faulty_worker("os._exit(9)"))
            self.assertEqual(done.returncode, code, done.stderr)
        self.write("test_a", "import sys, __main__\nassert __main__.__package__ == 'unittest'\n"
                   "assert not any(p.endswith('/tools/membership') for p in sys.path)\n"
                   "assert 'membership' not in sys.modules\n" + BASIC)
        self.assertEqual(self.run_cli("5").returncode, 0)
        oracle = self.root / "backends/cudf/tests/fixtures/stage_oracle"
        oracle.mkdir(parents=True)
        (oracle / "test_oracle.py").write_text(BASIC)
        self.controller.write_text(self.controller.read_text().replace("'python-qualification'", "'python-stage-oracle'"))
        self.assertEqual(self.run_cli("5", self.faulty_worker("os._exit(9)")).returncode, 0)

    def test_overlap_ceiling_and_nested_fanout_environment(self):
        controller = self.controller.read_text()
        for budget, ceiling in (("5", 2), ("6", 2)):
            with self.subTest(budget=budget):
                work = self.work / ("budget-" + budget)
                work.mkdir()
                source = f'''import fcntl, json, os, time, unittest
from pathlib import Path
work = Path({str(work)!r})
class Checks(unittest.TestCase):
    def test_ok(self):
        for key in {('CARGO_BUILD_JOBS', 'CMAKE_BUILD_PARALLEL_LEVEL', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'RAYON_NUM_THREADS', 'CUGEO_RUNNER_JOB_CPUS')!r}:
            self.assertEqual(os.environ[key], '1')
        (work / (__name__ + '.started')).touch()
        end = time.monotonic() + 15
        while len(list(work.glob('*.started'))) < {ceiling}:
            if time.monotonic() >= end: self.fail('no overlapping worker')
            time.sleep(.01)
        while not (work / 'launched').exists():
            if time.monotonic() >= end: self.fail('launch batch not acknowledged')
            time.sleep(.01)
        with (work / 'active').open('a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            lock.seek(0)
            active = set(json.loads(lock.read() or '[]'))
            active.add(os.getpid())
            self.assertLessEqual(len(active), {ceiling})
            if len(active) == {ceiling}: (work / 'overlap').touch()
            lock.seek(0); lock.truncate(); json.dump(sorted(active), lock)
        (work / (__name__ + '.observed')).touch()
        while len(list(work.glob('*.observed'))) < {ceiling}:
            if time.monotonic() >= end: self.fail('overlap not acknowledged')
            time.sleep(.01)
        with (work / 'active').open('r+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            active = set(json.load(lock)); active.remove(os.getpid())
            lock.seek(0); lock.truncate(); json.dump(sorted(active), lock)
'''
                for name in ("test_a", "test_b", "test_c"):
                    self.write(name, source)
                observation = f"""import os
original_popen = parallel.subprocess.Popen
children = []
def launch(*args, **kwargs):
    child = original_popen(*args, **kwargs)
    children.append(child)
    count = sum(os.waitid(os.P_PID, p.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is None for p in children)
    with open({str(work / 'launches')!r}, 'a') as output: output.write(str(count) + '\\n')
    return child
parallel.subprocess.Popen = launch
original_sleep = parallel.time.sleep
def release(seconds):
    Path({str(work / 'launched')!r}).touch()
    original_sleep(seconds)
parallel.time.sleep = release
"""
                self.controller.write_text(controller.replace("from test_membership import main", observation + "from test_membership import main"))
                done = self.run_cli(budget)
                self.assertEqual(done.returncode, 0, done.stderr)
                self.assertEqual(max(map(int, (work / "launches").read_text().splitlines())), ceiling)
                self.assertTrue((work / "overlap").is_file())
                self.assertEqual(json.loads((work / "active").read_text()), [])
                self.assertEqual(self.rows(), [self.expected(name) for name in ("test_a", "test_b", "test_c")])

    def faulty_worker(self, operation):
        path = self.work / "worker.py"
        path.write_text(f'''import json, os, signal, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, {str(TOOLS)!r})
from membership.unittest_parallel import worker
path = Path(sys.argv[1])
{operation}
''')
        return path

    def test_real_crash_missing_corrupt_foreign_duplicate_and_incomplete_responses(self):
        crashes = ["os._exit(9)", "os._exit(0)", "worker(path)\nos._exit(9)",
                   "worker(path)\nos.kill(os.getpid(), signal.SIGKILL)"]
        edits = ["path.with_suffix('.response').write_text('[')",
                 "data[2].pop()", "data[2].append(data[2][0])", "data[0][0] = '/foreign'",
                 "data[0][3] = 'foreign'", "data[0][4] += 1", "data[0][2].pop()", "data.pop()", "data[5] = 'unfinished'",
                 "data[1][1][2] = 'foreign'", "data[1].extend(data[1][:])", "data[3][0] += 1",
                 "data[2][0][1] = 'foreign'", "data[2][0][4] = '/foreign'", "data[1][1][0] = 'unknown'", "data[4].pop()",
                 "data[4].append(data[4][0])", "data[4][0][0] = 'foreign'", "data[4][0][1] = -1", "data[4][0][2] = 1"]
        operations = crashes + ["worker(path)\ndata = json.loads(path.with_suffix('.response').read_text())\n" + edit +
                                ("" if edit.startswith("path.") else "\npath.with_suffix('.response').write_text(json.dumps(data))")
                                for edit in edits]
        for operation in operations:
            with self.subTest(operation=operation):
                previous = set(self.logs.glob(".python-qualification-workers-*"))
                self.seed_record()
                done = self.run_cli("5", self.faulty_worker(operation))
                self.assertEqual(done.returncode, 2, done.stderr)
                self.assertFalse(self.record.exists())
                if operation in crashes[2:]:
                    responses = [response for directory in set(self.logs.glob(".python-qualification-workers-*")) - previous
                                 for response in directory.glob("*.response")]
                    self.assertTrue(responses)
                    for response in responses:
                        data = json.loads(response.read_text())
                        module = data[0][3]
                        self.assertEqual(data[2], [[f"{module}.Checks.test_ok", "merge", "pass", "",
                                                  f"tests/qualification/{module}.py"]])
                        self.assertEqual([data[3], data[5]], [[1, 0, 0, True], "complete"])
                        self.assertEqual([[name, exempt] for name, _, exempt in data[4]], [[f"{module}.Checks.test_ok", False]])

    def test_interrupted_response_write_leaves_no_partial_response(self):
        operation = """req = json.loads(path.with_suffix(".request").read_text())
if req[3] == "test_a":
    import pathlib
    def exit_mid_write(self, data, *args, **kwargs):
        with open(self, "w") as output:
            output.write(data[:len(data) // 2])
            output.flush()
            os._exit(9)
    pathlib.Path.write_text = exit_mid_write
worker(path)
"""
        previous = set(self.logs.glob(".python-qualification-workers-*"))
        self.seed_record()
        done = self.run_cli("5", self.faulty_worker(operation))
        self.assertEqual(done.returncode, 2, done.stderr)
        self.assertFalse(self.record.exists())
        for directory in set(self.logs.glob(".python-qualification-workers-*")) - previous:
            for response in directory.glob("*.response"):
                data = json.loads(response.read_text())
                self.assertNotEqual(data[0][3], "test_a")
                self.assertEqual(data[5], "complete")

    def test_invalid_supplied_budgets_refuse_before_import_and_invalidate_stale_output(self):
        self.write("test_a", f"from pathlib import Path\nPath({str(self.work / 'imported')!r}).touch()\n" + BASIC)
        for value in ("", "0", "-1", "1.0", " 2", "02", "2\n", "١"):
            with self.subTest(value=value):
                self.seed_record()
                self.assertEqual(self.run_cli(value).returncode, 2)
                self.assertFalse(self.record.exists())
                self.assertFalse((self.work / "imported").exists())
        for value in (None, "1", "2", "3"):
            self.assertEqual(self.run_cli(value).returncode, 0)

    def test_discovery_drift_refuses_publication(self):
        self.write("test_a", "import os\n" + BASIC + "\nif os.environ.get('CUGEO_RUNNER_JOB_CPUS') == '1':\n    Checks.test_drift = lambda self: None\n")
        self.seed_record()
        done = self.run_cli("5")
        self.assertEqual(done.returncode, 2, done.stderr)
        self.assertFalse(self.record.exists())

    def test_deadline_and_parent_cancellation_kill_owned_term_ignoring_descendants(self):
        for cancellation in (False, True):
            with self.subTest(cancellation=cancellation):
                (self.work / "expire").unlink(missing_ok=True)
                child = "import os, signal, sys, time; from pathlib import Path; signal.signal(signal.SIGTERM, signal.SIG_IGN); Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(120)"
                operation = f'''signal.signal(signal.SIGTERM, signal.SIG_IGN)
(Path({str(self.work)!r}) / ('worker-' + str(os.getpid()) + '.pid')).write_text(str(os.getpid()))
marker = Path({str(self.work)!r}) / ('descendant-' + str(os.getpid()) + '.pid')
subprocess.Popen([sys.executable, '-c', {child!r}, str(marker)])
while not marker.exists(): time.sleep(.01)
Path({str(self.work / ('ready' if cancellation else 'expire'))!r}).touch()
while True: time.sleep(1)
'''
                sentinel = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
                worker = self.faulty_worker(operation)
                self.seed_record()
                controller = subprocess.Popen([sys.executable, str(self.controller), str(worker)],
                    env=self.env | {"CUGEO_RUNNER_JOB_CPUS": "5"}, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                try:
                    if cancellation:
                        end = time.monotonic() + 15
                        while not (self.work / "ready").exists():
                            if time.monotonic() >= end: self.fail('worker handshake absent')
                            time.sleep(.01)
                        controller.send_signal(signal.SIGTERM)
                    try:
                        stdout, stderr = controller.communicate(timeout=20)
                    except subprocess.TimeoutExpired:
                        self.fail("executor did not enforce cancellation/deadline")
                    self.assertEqual(controller.returncode, 2, stdout + stderr)
                    self.assertFalse(self.record.exists())
                    self.assertIsNone(sentinel.poll())
                    for pidfile in self.work.glob("worker-*.pid"):
                        self.assertFalse((Path('/proc') / pidfile.read_text()).exists(), "worker was not reaped")
                    for pidfile in self.work.glob("descendant-*.pid"):
                        status = Path('/proc') / pidfile.read_text() / 'stat'
                        self.assertTrue(not status.exists() or status.read_text().split()[2] == 'Z')
                finally:
                    self.cleanup_groups()
                    if controller.poll() is None: controller.kill()
                    controller.communicate()
                    sentinel.terminate(); sentinel.wait()
