# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests of tools/test_membership.py: preflight, check and the unittest runner on a fixture repository, its ctest
trees, stand-in cargo test binaries and gate logs.

The fixture is a clean gate: every suite of ``tables.suites()`` has a build listing and a run record of every
listed test. Each failing case changes one thing in it and asserts the command fails and names the cause. The
trees are configured with ``cmake -G Ninja``; ninja must be on PATH.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools/test_membership.py"
sys.path.insert(0, str(ROOT / "tools"))
from membership import coverage, records, sources, tables, unittests  # noqa: E402
import tiers  # noqa: E402

CMAKE = shutil.which("cmake") or "cmake"
CTEST = shutil.which("ctest") or "ctest"
TRUE = shutil.which("true") or "/bin/true"
GIT = ("git", "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "-c", "commit.gpgsign=false")


def written(receiver: str) -> str:
    """What the check says of a write, in code an import may run, through `receiver`, which it cannot clear."""
    return (f"code an import may run writes through {receiver}, which may reach a test case, a module this check "
            "reads or the loader")


UNIT = textwrap.dedent("""\
    import unittest


    class Checks(unittest.TestCase):
        def test_bad_input_fails(self):
            self.assertTrue(True)

        def test_may_skip(self):
            self.skipTest("optional service absent")

        def test_other(self):
            pass
    """)
ORACLE = "import unittest\n\n\nclass Oracle(unittest.TestCase):\n    def test_pair(self):\n        pass\n"
API = "import unittest\n\n\nclass Api(unittest.TestCase):\n    def test_round_trip(self):\n        pass\n"
ORACLE_DIR = "backends/cudf/tests/fixtures/stage_oracle"
TEST_A = "tests/qualification/test_a.py"
TIERS_IMPORT = f"import sys\nimport unittest\nsys.path.insert(0, {str(ROOT / 'tools')!r})\nimport tiers\n"

# The SDK tree: a client and an injector its default build builds, a merge entry and a nightly one. The client
# compiles every extra_*.c through a CONFIGURE_DEPENDS glob, and the tree includes extra.cmake.
SDK_TREE = textwrap.dedent("""\
    cmake_minimum_required(VERSION 3.28)
    project(fixture C)
    enable_testing()
    include(extra.cmake)
    file(GLOB FIXTURE_EXTRA CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/extra_*.c")
    add_executable(fixture_client client.c ${FIXTURE_EXTRA})
    add_library(fixture_faults SHARED faults.c)
    add_test(NAME ok COMMAND fixture_client)
    set_tests_properties(ok PROPERTIES LABELS "tier:merge")
    add_test(NAME slow COMMAND fixture_client)
    set_tests_properties(slow PROPERTIES LABELS "gpu;tier:nightly")
    """)
SDK_SLOW = ('add_test(NAME slow COMMAND fixture_client)\n'
            'set_tests_properties(slow PROPERTIES LABELS "gpu;tier:nightly")\n')
PLAIN_TREE = textwrap.dedent(f"""\
    cmake_minimum_required(VERSION 3.28)
    project(fixture NONE)
    enable_testing()
    add_test(NAME {{name}} COMMAND {TRUE})
    set_tests_properties({{name}} PROPERTIES LABELS "tier:merge")
    """)
EMPTY_TREE = "cmake_minimum_required(VERSION 3.28)\nproject(fixture NONE)\nenable_testing()\n"
LIB = "crates/fixture/lib/fixture"
SKIP_REASON = "the optional service is absent on CI"
SKIP_FILE = "tests/membership/skips/python-qualification/test_a.Checks.test_may_skip.txt"
TRACKER_CONFIG = json.dumps({"host": "tracker.example", "projects": {
    "default": {"project_id": 101, "project_path": "group/project"}}})
NOT_RUN = "but it did not run"
UNLISTED = "the run names it, but its build does not list it"
CANNOT_LIST = "its build's test listing cannot be read"


def add_test(name: str, command: str, properties: str = 'LABELS "tier:merge"') -> str:
    return f"add_test(NAME {name} COMMAND {command})\nset_tests_properties({name} PROPERTIES {properties})\n"


# The cudf-interop tree, which both cudf-interop suites read: interop_ok runs in ctest-cugeo-geometry-cudf-interop and the
# whole-gpu interop_whole in ctest-cugeo-geometry-cudf-interop-whole-gpu.
INTEROP_TREE = PLAIN_TREE.format(name="interop_ok") + add_test("interop_whole", TRUE, 'LABELS "tier:merge;whole-gpu"')


def executable_name(target: str) -> str:
    return f"{target}-0123456789abcdef"


def cargo_log(binaries: list[tuple[Path, str, str, dict[str, str]]],
              deps: Path = Path("/build/target/debug/deps")) -> str:
    """A cargo test log of `binaries`, each (package directory, target kind, target name, result by test), whose
    executables are in `deps`."""
    lines = []
    for package, kind, target, results in binaries:
        executable = deps / executable_name(target)
        artifact = {"reason": "compiler-artifact", "executable": str(executable),
                    "profile": {"test": True}, "target": {"kind": [kind], "name": target},
                    "manifest_path": f"{package}/Cargo.toml"}
        lines += [json.dumps(artifact), f"     Running unittests src/lib.rs (target/debug/deps/{executable.name})", ""]
        lines += [f"test {name} ... {outcome}" for name, outcome in results.items()]
        lines += ["", "test result: ok."]
    return "\n".join(lines) + "\n"


class CargoPrefixedRecordTests(unittest.TestCase):
    def test_prefixed_results_and_fail_closed_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            log = root / "cargo.log"
            base = cargo_log([(root / "crates/fixture", "test", "fixture", {})])
            def read(lines: str):
                log.write_text(base + lines)
                return records.cargo_record(root, log)

            observed = read("CONTRACT_DIGEST=abcdtest first ... \nok\n"
                            "noise test second ... FAILED\n"
                            "test third ... ignored, needs a service\n"
                            "test unknown ... mysterious\n")
            self.assertEqual(set(observed), {"crates/fixture/test/fixture::first",
                                             "crates/fixture/test/fixture::second",
                                             "crates/fixture/test/fixture::third"})
            self.assertTrue(observed["crates/fixture/test/fixture::first"].passed)
            self.assertFalse(observed["crates/fixture/test/fixture::second"].passed)
            self.assertFalse(observed["crates/fixture/test/fixture::third"].ran)
            with self.assertRaises(records.Unreadable):
                read("test first ... ok\nnoise test first ... ok\n")


def cargo_binary(path: Path, tests: dict[str, bool]) -> None:
    """A stand-in test binary at `path` whose ``--list --format terse`` prints `tests` (name -> ignored), and with
    ``--ignored`` the ignored ones."""
    every = "".join(f"{name}: test\n" for name in tests)
    ignored = "".join(f"{name}: test\n" for name, skipped in tests.items() if skipped)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/bin/sh\nif [ \"$4\" = --ignored ]; then printf '%s' '{ignored}'; "
                    f"else printf '%s' '{every}'; fi\n")
    path.chmod(0o755)


class Fixture:
    """A fixture checkout, build directory and gate log directory. With `gate`, its trees are configured and a gate
    runs."""

    def __init__(self, case: unittest.TestCase, gate: bool = True) -> None:
        self.case = case
        self.tool_path = TOOL
        self.work = Path(tempfile.mkdtemp())
        case.addCleanup(shutil.rmtree, self.work)
        self.root = self.work / "repo"
        self.build = self.work / "build"
        self.logs = self.work / "logs"
        self.deps = self.work / "target/debug/deps"
        self.write(TEST_A, UNIT)
        self.write(f"{ORACLE_DIR}/test_oracle.py", ORACLE)
        self.write("tests/documentation/test_docs.py", API)
        for name in ("python-api", "python-workflows"):
            for module in tables.suites()[name].argv:
                self.write(module, API)
        self.write("backends/cuda/CMakeLists.txt", SDK_TREE)
        self.write("backends/cuda/client.c", "int main(void) { return 0; }\n")
        self.write("backends/cuda/faults.c", "int fixture_fault(void) { return 1; }\n")
        self.write("backends/cuda/src/index/kernel_launch.cuh",
                   "cudaError_t launch(cudaLaunchConfig_t c, void (*k)()) { return cudaLaunchKernelEx(&c, k); }\n")
        self.write("backends/cuda/extra.cmake", "set(FIXTURE_EXTRA_LOADED TRUE)\n")
        self.write("backends/cudf-interop/CMakeLists.txt", INTEROP_TREE)
        self.write("backends/cudf/CMakeLists.txt", PLAIN_TREE.format(name="cudf_ok"))
        self.write("backends/velox/CMakeLists.txt", PLAIN_TREE.format(name="velox_ok"))
        self.write("crates/fixture/Cargo.toml", "[package]\nname = 'fixture'\n")
        self.write(".gitlab/issues.json", TRACKER_CONFIG)
        self.write("tests/stored/manifest.json", json.dumps({"hand_built": "fixture", "sha256": {}}))
        self.write("tests/fixtures/reference-environment.json",
                   (ROOT / "tests/fixtures/reference-environment.json").read_text())
        for guard in coverage.GUARDS:
            self.write(guard, "#!/bin/sh\n")
        self.write(SKIP_FILE, SKIP_REASON + "\n")
        self.write("tests/membership/unrun.tsv", "path\treason\n")
        self.write("tests/membership/negative-controls.tsv", "guard\tsuite\ttest\n" + "".join(
            f"{guard}\tpython-qualification\ttest_a.Checks.test_bad_input_fails\n" for guard in coverage.GUARDS))
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        self.track()
        self.cargo_results = [(self.root / "crates/fixture", "lib", "fixture",
                               {"tests::ignored_one": "ignored", "tests::runs": "ok"})]
        self.live = [{"test": "fixture::tests::ignored_one", "status": "PASS", "detail": "", "tier": "merge"}]
        self.live_listed = {"fixture::tests::ignored_one": "merge"}
        if gate:
            for name, suite in tables.suites().items():
                if suite.kind == "ctest":
                    self.configure(name)
            self.run_gate()

    def write(self, relative: str, text: str) -> Path:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    def declare(self, suite: str, test: str, reason: str = "no service") -> None:
        self.write(f"tests/membership/skips/{suite}/{test}.txt", reason + "\n")

    def undeclare(self, suite: str, test: str) -> None:
        (self.root / f"tests/membership/skips/{suite}/{test}.txt").unlink()

    def edit(self, relative: str, old: str, new: str) -> None:
        path = self.root / relative
        text = path.read_text()
        self.case.assertIn(old, text)
        path.write_text(text.replace(old, new))

    def track(self) -> None:
        subprocess.run(["git", "-C", str(self.root), "add", "-A"], check=True)

    def git(self, *arguments: str) -> str:
        done = subprocess.run([*GIT, "-C", str(self.root), *arguments], capture_output=True, text=True)
        self.case.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        return done.stdout

    def tree(self, suite: str) -> Path:
        return self.build / tables.suites()[suite].tree

    def configure(self, suite: str, generator: str = "Ninja", source: Path | None = None) -> None:
        """Configure the tree of `suite` afresh from its component directory, as the gate does."""
        tree = self.tree(suite)
        shutil.rmtree(tree, ignore_errors=True)
        source = source or self.root / tables.suites()[suite].source
        done = subprocess.run([CMAKE, "-G", generator, "-S", str(source), "-B", str(tree)], capture_output=True,
                              text=True)
        self.case.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    def build_tree(self, suite: str) -> None:
        done = subprocess.run([CMAKE, "--build", str(self.tree(suite))], capture_output=True, text=True)
        self.case.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    def tool(self, *arguments: str) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, str(self.tool_path), "--root", str(self.root), *arguments],
                              capture_output=True, text=True, timeout=300)

    def ctest(self, suite: str, tier: str = "merge", *options: str) -> None:
        """Run `suite`'s tests of `tier` as the gate selects them (tables.ctest_selection), narrowed by
        `options`."""
        selection = tables.ctest_selection(tables.suites()[suite], tier)
        subprocess.run([CTEST, "--test-dir", str(self.tree(suite)), *selection, *options, "--output-junit",
                        str(self.logs / f"{suite}.junit.xml")], capture_output=True, check=False)

    def run_gate(self, tier: str = "merge") -> None:
        """The records a gate run of every membership suite leaves, after the default build of every tree, and
        the cargo test binaries and live listing it lists."""
        self.logs.mkdir(parents=True, exist_ok=True)
        environment = {**os.environ, tiers.ENVIRONMENT: tier}
        for name, suite in tables.suites().items():
            if suite.kind == "ctest":
                self.build_tree(name)
                self.ctest(name, tier)
            elif suite.kind == "unittest":
                done = subprocess.run([sys.executable, str(self.tool_path), "--root", str(self.root), "unittest",
                                       name, str(self.logs)], capture_output=True, text=True, env=environment)
                self.case.assertIn(done.returncode, (0, 1), done.stdout + done.stderr)
        for _, _, target, results in self.cargo_results:
            self.list_cargo(target, {name.removesuffix(" - should panic"): outcome == "ignored"
                                     for name, outcome in results.items()})
        (self.logs / "cargo-test.log").write_text(cargo_log(self.cargo_results, self.deps))
        (self.logs / "live").mkdir(exist_ok=True)
        (self.logs / "live/summary.json").write_text(json.dumps(self.live))
        self.list_live(self.live_listed)
        (self.logs / "status").mkdir(exist_ok=True)
        for name in [*tables.suites(), "test-membership-preflight", "test-membership"]:
            (self.logs / "status" / name).write_text("PASS\n")

    def list_cargo(self, target: str, tests: dict[str, bool]) -> None:
        """The test binary of `target` lists `tests` (name -> ignored)."""
        cargo_binary(self.deps / executable_name(target), tests)

    def list_live(self, listed: dict[str, str]) -> None:
        (self.logs / "live/listing.tsv").write_text("".join(f"{label}\t{tier}\n" for label, tier in listed.items()))

    def check(self, tier: str = "merge", *options: str) -> subprocess.CompletedProcess:
        return self.tool("check", "--tier", tier, *options, str(self.build), str(self.logs))

    def preflight(self) -> subprocess.CompletedProcess:
        return self.tool("preflight", str(self.build))

    def listing(self) -> list[tuple[str, ...]]:
        """The rows of the listing the last check wrote."""
        return tables.read_table(self.logs / "test-listing.tsv", tables.LISTING_COLUMNS)


def projection_artifacts(build: Path) -> tuple[Path, list[Path]]:
    """Real host ELFs and the normal native identity inputs used by qualification-boundary fixtures."""
    import hashlib
    tree = build / "cugeo-geometry-cudf-build"
    tree.mkdir(parents=True, exist_ok=True)
    projection = build / "projection/libcugeo_proj.so"
    sdk = build / "cugeo-geometry-cuda-sdk/lib/libcugeo_geometry_cuda.so"
    for path in (projection, sdk):
        path.parent.mkdir(parents=True, exist_ok=True)
    source = build / "fixture.c"
    source.write_text("int fixture_identity(void) { return 1; }\nint main(void) { return 0; }\n")
    compiler = os.environ.get("CC", "cc")
    executable = tree / tables.NATIVE_TRANSFORM
    subprocess.run([compiler, str(source), "-o", str(executable)], check=True)
    subprocess.run([compiler, "-shared", "-fPIC", str(source), "-o", str(projection)], check=True)
    backend = tree / "libcugeo_geometry_cudf.so"
    for path in (backend, sdk):
        shutil.copy2(projection, path)
    sidecar = tree / "cugeo-geometry-cudf-build-identity.json"
    sidecar.write_text(json.dumps({"components": [{"name": "architecture", "properties": [
        {"key": "option.with_cugeo_proj", "value": "ON"},
        {"key": "cugeo_proj.library.realpath", "value": str(projection)},
        {"key": "cugeo_proj.library.sha256", "value": hashlib.sha256(projection.read_bytes()).hexdigest()}]}]}))
    return sidecar, [executable, backend, sdk, projection]


class MembershipTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.fixture = Fixture(self)

    def passes(self, done: subprocess.CompletedProcess) -> None:
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    def failure(self, expected: str, done: subprocess.CompletedProcess | None = None) -> None:
        done = done or self.fixture.check()
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertIn(expected, done.stdout)

    def problems(self, done: subprocess.CompletedProcess) -> list[str]:
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        return re.findall(r"(?m)^FAIL (.*)$", done.stdout)


class MembershipCheckTests(MembershipTestCase):
    def test_a_clean_run_passes_names_each_waived_skip_and_writes_the_listing(self) -> None:
        done = self.fixture.check()
        self.passes(done)
        self.assertIn("test-membership: 0 problems", done.stdout)
        self.assertEqual([line for line in done.stdout.splitlines() if line.startswith("SKIP ")],
                         ["SKIP python-qualification: test_a.Checks.test_may_skip: optional service absent "
                          "(waived: the optional service is absent on CI)"])
        self.assertNotIn("REMOVED", done.stdout)
        listing = self.fixture.listing()
        for row in (("cargo-test", f"{LIB}::tests::runs", "merge"), ("cargo-test", f"{LIB}::tests::ignored_one", "-"),
                    ("ctest-cugeo-geometry-cuda", "ok", "merge"), ("ctest-cugeo-geometry-cuda", "slow", "nightly"),
                    ("live-tests", "fixture::tests::ignored_one", "merge"),
                    ("python-qualification", "test_a.Checks.test_other", "merge")):
            self.assertIn(row, listing)
        self.assertEqual(sorted({row[0] for row in listing}), sorted(tables.suites()))

    def test_a_new_test_in_any_suite_passes_with_no_other_file_changed(self) -> None:
        self.fixture.edit(TEST_A, "    def test_other(self):",
                          "    def test_new(self):\n        pass\n\n    def test_other(self):")
        self.fixture.write("backends/cuda/CMakeLists.txt", SDK_TREE + add_test("new_entry", "fixture_client"))
        self.fixture.cargo_results[0][3]["tests::new"] = "ok"
        self.fixture.live.append({"test": "fixture::tests::new_live", "status": "PASS", "tier": "merge"})
        self.fixture.live_listed["fixture::tests::new_live"] = "merge"
        self.fixture.track()
        self.fixture.run_gate()
        self.passes(self.fixture.check())
        listing = self.fixture.listing()
        for row in (("python-qualification", "test_a.Checks.test_new", "merge"),
                    ("ctest-cugeo-geometry-cuda", "new_entry", "merge"), ("cargo-test", f"{LIB}::tests::new", "merge"),
                    ("live-tests", "fixture::tests::new_live", "merge")):
            self.assertIn(row, listing)

    def test_a_listed_test_left_out_of_its_run_fails_in_every_suite_kind(self) -> None:
        """A run that filters out a test its build lists at the run's tier: ctest -E, a unittest record without its
        row, a cargo log without its result line, a live summary without its entry."""
        self.fixture.ctest("ctest-cugeo-geometry-cuda", "merge", "-E", "^ok$")
        record = self.fixture.logs / "python-api.tests.tsv"
        record.write_text("".join(line for line in record.read_text().splitlines(keepends=True)
                                  if "test_round_trip" not in line or line.startswith("#")))
        del self.fixture.cargo_results[0][3]["tests::runs"]
        (self.fixture.logs / "cargo-test.log").write_text(cargo_log(self.fixture.cargo_results, self.fixture.deps))
        self.fixture.list_live({**self.fixture.live_listed, "fixture::tests::filtered": "merge"})
        problems = self.problems(self.fixture.check())
        api = next(test for test, _ in sources.unittest_tests(self.fixture.root, tables.suites()["python-api"]).items())
        for expected in (f"ctest-cugeo-geometry-cuda: ok: its build lists it at tier merge, {NOT_RUN}",
                         f"python-api: {api}: its build lists it at tier merge, {NOT_RUN}",
                         f"cargo-test: {LIB}::tests::runs: its build lists it at tier merge, {NOT_RUN}",
                         f"live-tests: fixture::tests::filtered: its build lists it at tier merge, {NOT_RUN}"):
            self.assertIn(expected, problems)

    def test_a_listed_ctest_entry_of_a_later_tier_fails_only_in_a_run_of_its_tier(self) -> None:
        self.assertNotIn("slow", records.ctest_record(self.fixture.logs / "ctest-cugeo-geometry-cuda.junit.xml"))
        self.passes(self.fixture.check())
        self.fixture.run_gate("nightly")
        self.passes(self.fixture.check("nightly"))
        for left, tier in (("slow", "nightly"), ("ok", "merge")):
            with self.subTest(left=left):
                self.fixture.ctest("ctest-cugeo-geometry-cuda", "nightly", "-E", f"^{left}$")
                self.failure(f"ctest-cugeo-geometry-cuda: {left}: its build lists it at tier {tier}, {NOT_RUN}",
                             self.fixture.check("nightly"))

    def test_an_empty_listing_fails(self) -> None:
        velox = self.fixture.tree("ctest-cugeo-geometry-velox")
        for suite, change, expected in (
                ("ctest-cugeo-geometry-velox", lambda: (self.fixture.write("backends/velox/CMakeLists.txt", EMPTY_TREE),
                                               self.fixture.configure("ctest-cugeo-geometry-velox")),
                 f"ctest-cugeo-geometry-velox: {CANNOT_LIST}: ctest-cugeo-geometry-velox: {velox} registers no test"),
                ("cargo-test", lambda: self.fixture.list_cargo("fixture", {}), "cargo-test: its build lists no test"),
                ("live-tests", lambda: self.fixture.list_live({}), "live-tests: its build lists no test")):
            with self.subTest(suite=suite):
                change()
                self.failure(expected)
                self.fixture.write("backends/velox/CMakeLists.txt", PLAIN_TREE.format(name="velox_ok"))
                self.fixture.configure("ctest-cugeo-geometry-velox")
                self.fixture.run_gate()
                self.passes(self.fixture.check())
        self.fixture.write(TEST_A, "import unittest\n")
        self.failure(f"python-qualification: {CANNOT_LIST}: python-qualification: its sources define no test")

    def test_an_unreadable_listing_fails(self) -> None:
        binary = self.fixture.deps / executable_name("fixture")
        cases = (
            ("no tree", lambda: shutil.rmtree(self.fixture.tree("ctest-cugeo-geometry-cudf-interop")),
             f"ctest-cugeo-geometry-cudf-interop: {CANNOT_LIST}: ctest-cugeo-geometry-cudf-interop: {self.fixture.tree('ctest-cugeo-geometry-cudf-interop')} is "
             "not a configured tree"),
            ("no cargo log", lambda: (self.fixture.logs / "cargo-test.log").unlink(),
             f"cargo-test: {CANNOT_LIST}: missing {self.fixture.logs / 'cargo-test.log'}"),
            ("cargo binary fails", lambda: binary.write_text("#!/bin/sh\necho broken >&2\nexit 101\n"),
             f"cargo-test: {CANNOT_LIST}: cargo-test: {binary} --list exited 101: broken"),
            ("cargo binary missing", lambda: binary.unlink(), f"cargo-test: {CANNOT_LIST}: "),
            ("cargo line", lambda: binary.write_text("#!/bin/sh\necho 'not a test line'\n"),
             f"cargo-test: {CANNOT_LIST}: cargo-test: {binary} --list printed a line that names no test: "
             "'not a test line'"),
            ("no live listing", lambda: (self.fixture.logs / "live/listing.tsv").unlink(),
             f"live-tests: {CANNOT_LIST}: missing {self.fixture.logs / 'live/listing.tsv'}"),
            ("live line", lambda: self.fixture.list_live({"not a label and tier": "weekly"}),
             f"live-tests: {CANNOT_LIST}: {self.fixture.logs / 'live/listing.tsv'}: a line that is no label and "
             "tier: 'not a label and tier\\tweekly'"),
            ("live twice", lambda: (self.fixture.logs / "live/listing.tsv").write_text(
                "fixture::tests::ignored_one\tmerge\n" * 2),
             f"live-tests: {CANNOT_LIST}: {self.fixture.logs / 'live/listing.tsv'} lists fixture::tests::ignored_one "
             "twice"))
        for label, change, expected in cases:
            with self.subTest(label):
                self.fixture.configure("ctest-cugeo-geometry-cudf-interop")
                self.fixture.run_gate()
                change()
                problems = self.problems(self.fixture.check())
                self.assertTrue(any(problem.startswith(expected) for problem in problems), (expected, problems))

    def test_a_test_the_run_names_that_its_build_does_not_list_fails(self) -> None:
        junit = self.fixture.logs / "ctest-cugeo-geometry-cudf.junit.xml"
        junit.write_text(junit.read_text().replace('name="cudf_ok"', 'name="cudf_gone"'))
        self.fixture.list_cargo("fixture", {"tests::ignored_one": True})
        self.fixture.list_live({"fixture::tests::other": "merge"})
        problems = self.problems(self.fixture.check())
        for expected in (f"ctest-cugeo-geometry-cudf: cudf_gone: {UNLISTED}", f"cargo-test: {LIB}::tests::runs: {UNLISTED}",
                         f"live-tests: fixture::tests::ignored_one: {UNLISTED}"):
            self.assertIn(expected, problems)

    def test_a_re_tiered_test_runs_at_the_tier_its_source_gives(self) -> None:
        self.fixture.write("backends/cuda/CMakeLists.txt", SDK_TREE.replace(
            'set_tests_properties(ok PROPERTIES LABELS "tier:merge")',
            'set_tests_properties(ok PROPERTIES LABELS "tier:nightly")') + add_test("other", "fixture_client"))
        self.fixture.run_gate()
        self.passes(self.fixture.check())
        self.assertIn(("ctest-cugeo-geometry-cuda", "ok", "nightly"), self.fixture.listing())
        self.fixture.live_listed["fixture::tests::ignored_one"] = "nightly"
        self.fixture.run_gate()
        self.failure("live-tests: fixture::tests::ignored_one: ran at tier merge, but its build lists it at nightly")

    def test_a_python_qualification_test_at_tier_nightly_fails(self) -> None:
        self.fixture.edit(TEST_A, "import unittest\n", TIERS_IMPORT)
        self.fixture.edit(TEST_A, "    def test_other(self):", "    @tiers.tier('nightly')\n    def test_other(self):")
        self.fixture.run_gate()
        self.failure("python-qualification: test_a.Checks.test_other: at tier nightly, but python-qualification has "
                     "no nightly tier: no job runs one; give the test tier merge")

    def test_a_python_documentation_test_at_tier_nightly_fails(self) -> None:
        self.fixture.edit("tests/documentation/test_docs.py", "import unittest\n", TIERS_IMPORT)
        self.fixture.edit("tests/documentation/test_docs.py", "    def test_round_trip(self):",
                          "    @tiers.tier('nightly')\n    def test_round_trip(self):")
        self.fixture.run_gate()
        self.failure("python-documentation: test_docs.Api.test_round_trip: at tier nightly, but python-documentation "
                     "has no nightly tier: no job runs one; give the test tier merge")

    def test_two_branches_one_adding_a_test_and_one_deleting_another_merge_cleanly_and_pass(self) -> None:
        self.fixture.git("commit", "-q", "-m", "base")
        self.fixture.git("branch", "-M", "main")
        self.fixture.git("checkout", "-q", "-b", "adds")
        self.fixture.write("backends/cuda/CMakeLists.txt", SDK_TREE + add_test("added", "fixture_client"))
        self.fixture.git("commit", "-q", "-am", "add a test")
        self.fixture.git("checkout", "-q", "-b", "deletes", "main")
        self.fixture.edit(TEST_A, "    def test_other(self):\n        pass\n", "")
        self.fixture.git("commit", "-q", "-am", "delete a test")
        for branch, changed in (("adds", "backends/cuda/CMakeLists.txt"), ("deletes", TEST_A)):
            self.assertEqual(self.fixture.git("diff", "--name-only", "main", branch).split(), [changed])
        self.fixture.git("merge", "-q", "--no-edit", "adds")
        self.fixture.run_gate()
        done = self.fixture.check()
        self.passes(done)
        listing = self.fixture.listing()
        self.assertIn(("ctest-cugeo-geometry-cuda", "added", "merge"), listing)
        self.assertNotIn(("python-qualification", "test_a.Checks.test_other", "merge"), listing)

    def test_a_deleted_test_passes_with_no_other_file_changed_and_the_check_names_it(self) -> None:
        base = self.fixture.work / "base-listing.tsv"
        self.passes(self.fixture.check())
        shutil.copy(self.fixture.logs / "test-listing.tsv", base)
        self.fixture.git("commit", "-q", "-m", "base")
        self.fixture.edit(TEST_A, "    def test_other(self):\n        pass\n", "")
        self.fixture.write("backends/cuda/CMakeLists.txt", SDK_TREE.replace(SDK_SLOW, ""))
        self.assertEqual(self.fixture.git("diff", "--name-only").split(),
                         ["backends/cuda/CMakeLists.txt", TEST_A])
        self.fixture.run_gate()
        done = self.fixture.check("merge", "--base-listing", str(base))
        self.passes(done)
        self.assertEqual([line for line in done.stdout.splitlines() if line.startswith("REMOVED ")],
                         ["REMOVED ctest-cugeo-geometry-cuda: slow", "REMOVED python-qualification: test_a.Checks.test_other"])
        self.assertIn("test-membership: 2 tests the base listing holds are no longer listed", done.stdout)
        done = self.fixture.check("merge", "--leave-out", "ctest-cugeo-geometry-cuda", "--base-listing", str(base))
        self.passes(done)
        self.assertNotIn("REMOVED ctest-cugeo-geometry-cuda", done.stdout)
        for text in ("suite\ttest\ttier\n", "suite\ttest\n"):
            with self.subTest(base=text):
                base.write_text(text)
                done = self.fixture.check("merge", "--base-listing", str(base))
                self.assertEqual(done.returncode, 2, done.stdout + done.stderr)

    def test_a_deletion_after_a_scoped_or_reused_base_is_still_named(self) -> None:
        """A suite a pipeline leaves out keeps its base rows in that pipeline's listing, and a suite whose pass
        another pipeline proved is compared through that pipeline's listing."""
        complete, scoped, deleted = (self.fixture.work / f"{name}.tsv" for name in ("complete", "scoped", "deleted"))
        self.passes(self.fixture.check())
        shutil.copy(self.fixture.logs / "test-listing.tsv", complete)
        done = self.fixture.check("merge", "--leave-out", "ctest-cugeo-geometry-cuda", "--base-listing", str(complete))
        self.passes(done)
        self.assertIn(("ctest-cugeo-geometry-cuda", "slow", "nightly"), self.fixture.listing())
        shutil.copy(self.fixture.logs / "test-listing.tsv", scoped)
        self.fixture.write("backends/cuda/CMakeLists.txt", SDK_TREE.replace(SDK_SLOW, ""))
        self.fixture.run_gate()
        removed = ["REMOVED ctest-cugeo-geometry-cuda: slow"]
        done = self.fixture.check("merge", "--base-listing", str(scoped))
        self.passes(done)
        self.assertEqual([line for line in done.stdout.splitlines() if line.startswith("REMOVED")], removed)
        shutil.copy(self.fixture.logs / "test-listing.tsv", deleted)
        for command in (("check", "--tier", "merge", "--leave-out", "ctest-cugeo-geometry-cuda"), ("carry",)):
            with self.subTest(command=command[0]):
                done = self.fixture.tool(*command, "--carried", str(deleted), "--base-listing", str(scoped),
                                         *([str(self.fixture.build)] if command[0] == "check" else []),
                                         str(self.fixture.logs))
                self.passes(done)
                self.assertIn(removed[0], done.stdout.splitlines())
                self.assertNotIn(("ctest-cugeo-geometry-cuda", "slow", "nightly"), self.fixture.listing())
        scoped.write_text("".join(line for line in scoped.read_text().splitlines(keepends=True)
                                  if not line.startswith("ctest-cugeo-geometry-cuda\t")))
        done = self.fixture.check("merge", "--base-listing", str(scoped))
        self.passes(done)
        self.assertIn("REMOVED not shown for ctest-cugeo-geometry-cuda: the base listing does not list it", done.stdout)

    def test_a_should_panic_cargo_test_counts_as_run(self) -> None:
        self.fixture.cargo_results[0][3].pop("tests::runs")
        self.fixture.cargo_results[0][3]["tests::runs - should panic"] = "ok"
        self.fixture.run_gate()
        self.passes(self.fixture.check())

    def test_a_skip_without_a_declaration_fails(self) -> None:
        self.fixture.undeclare("python-qualification", "test_a.Checks.test_may_skip")
        self.failure("python-qualification: test_a.Checks.test_may_skip: skipped (optional service absent) without "
                     "a declared skip (tests/membership/skips/python-qualification/test_a.Checks.test_may_skip.txt)")

    def test_a_declaration_that_no_listed_test_matches_fails(self) -> None:
        for suite, test in (("python-qualification", "test_a.Checks.test_gone"),
                            ("python-qualification", "test_a.Gone.*"), ("ctest-cugeo-geometry-cuda", "no_such_test")):
            with self.subTest(suite=suite, test=test):
                self.fixture.declare(suite, test)
                self.failure(f"{suite}: {test}: a declared skip, but its build lists no such test; delete "
                             f"tests/membership/skips/{suite}/{test}.txt")
                self.fixture.undeclare(suite, test)
        self.passes(self.fixture.check())

    def test_a_declaration_that_is_no_suite_test_file_is_unreadable(self) -> None:
        root = "tests/membership/skips"
        for path, text, expected in (
                (f"{root}/no-such-suite/t.txt", "why\n", "no-such-suite is no gate suite"),
                (f"{root}/python-qualification/t.md", "why\n", "not a <suite>/<test>.txt file"),
                (f"{root}/t.txt", "why\n", "not a <suite>/<test>.txt file"),
                (f"{root}/python-qualification/empty.txt", "\n", "needs one non-empty one-line reason"),
                (f"{root}/python-qualification/dash.txt", "-\n", "needs one non-empty one-line reason"),
                (f"{root}/python-qualification/two.txt", "one\ntwo\n", "needs one non-empty one-line reason")):
            with self.subTest(path=path):
                written = self.fixture.write(path, text)
                done = self.fixture.preflight()
                self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
                self.assertIn(expected, done.stderr)
                written.unlink()
                if written.parent.name == "no-such-suite":
                    written.parent.rmdir()
        shutil.rmtree(self.fixture.root / root)
        done = self.fixture.preflight()
        self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
        self.assertIn("missing", done.stderr)

    def test_a_ctest_skip_fails_until_a_declaration_waives_it(self) -> None:
        self.fixture.write("backends/cuda/CMakeLists.txt", SDK_TREE + add_test(
            "stub", '/bin/sh -c "echo SKIP no service && exit 77"', 'LABELS "tier:merge" SKIP_RETURN_CODE 77'))
        self.fixture.run_gate()
        self.failure("ctest-cugeo-geometry-cuda: stub: skipped")
        self.fixture.declare("ctest-cugeo-geometry-cuda", "st*")
        done = self.fixture.check()
        self.passes(done)
        self.assertIn("SKIP ctest-cugeo-geometry-cuda: stub:", done.stdout)

    def waiver_tree(self, line: str, declared: bool = True, statuses: str = "--exit-status 9") -> None:
        """A cudf-interop tree with `waived`, an entry that runs the fixture's `run_compute_sanitizer.sh`, which
        prints `line` and exits 77; with `declared`, its command declares the external defect lib-read with
        `statuses`."""
        self.fixture.write("backends/cudf-interop/run_compute_sanitizer.sh", f"printf '%b\\n' '{line}'\nexit 77\n")
        waiver = f"--external-defect lib-read {statuses} --signature x -- " if declared else ""
        self.fixture.write("backends/cudf-interop/CMakeLists.txt", INTEROP_TREE + add_test(
            "waived", f"/bin/sh ${{CMAKE_CURRENT_SOURCE_DIR}}/run_compute_sanitizer.sh {waiver}sanitizer run",
            'LABELS "tier:merge" SKIP_RETURN_CODE 77'))
        self.fixture.track()
        self.fixture.configure("ctest-cugeo-geometry-cudf-interop")
        self.fixture.run_gate()

    def test_a_declared_external_defect_waives_a_skip_only_with_its_waiver_line(self) -> None:
        waived = "SANITIZER EXTERNAL DEFECT WAIVED: lib-read: the output matches"
        self.waiver_tree(waived, statuses="--exit-status 9 --exit-status 11")
        self.passes(self.fixture.check())
        self.waiver_tree(waived)
        done = self.fixture.check()
        self.passes(done)
        self.assertIn("SKIP ctest-cugeo-geometry-cudf-interop: waived: SKIP_RETURN_CODE=77 (waived: its output matched the "
                      "external defect lib-read in this run)", done.stdout)
        self.fixture.declare("ctest-cugeo-geometry-cudf-interop", "*", "any skip")
        for line in ("SKIP compute-sanitizer not found", waived.replace("lib-read", "lib-other"),
                     f"{waived}\\n{waived}", "  " + waived):
            with self.subTest(line=line):
                self.waiver_tree(line)
                self.failure("ctest-cugeo-geometry-cudf-interop: waived: skipped (SKIP_RETURN_CODE=77) without the waiver line of "
                             "the external defect lib-read it declares")

    def test_an_undeclared_skip_with_a_waiver_line_fails_without_a_declaration(self) -> None:
        self.waiver_tree("SANITIZER EXTERNAL DEFECT WAIVED: lib-read: the output matches", declared=False)
        self.failure("ctest-cugeo-geometry-cudf-interop: waived: skipped (SKIP_RETURN_CODE=77) without a declared skip "
                     "(tests/membership/skips/ctest-cugeo-geometry-cudf-interop/waived.txt)")

    def test_a_malformed_waiver_is_unreadable(self) -> None:
        for statuses, expected in (("", "a sanitizer waiver needs"),
                                   ("--exit-status 9 --exit-status 9", "a sanitizer waiver repeats")):
            with self.subTest(statuses=statuses):
                self.waiver_tree("SANITIZER EXTERNAL DEFECT WAIVED: lib-read: the output matches",
                                 statuses=statuses)
                self.failure(f"ctest-cugeo-geometry-cudf-interop: no usable run record: ctest-cugeo-geometry-cudf-interop: waived: {expected}")

    def test_no_skip_of_a_whole_device_suite_passes_and_no_declaration_may_name_it(self) -> None:
        # Both cudf-interop suites read one tree; its whole-gpu test exits 77, as the initchecks' stub does
        # without compute-sanitizer.
        self.fixture.write("backends/cudf-interop/CMakeLists.txt", INTEROP_TREE + add_test(
            "initcheck", "/bin/sh -c \"exit 77\"", 'LABELS "tier:merge;whole-gpu" SKIP_RETURN_CODE 77'))
        self.fixture.track()
        self.fixture.configure("ctest-cugeo-geometry-cudf-interop")
        self.fixture.run_gate()
        expected = ("ctest-cugeo-geometry-cudf-interop-whole-gpu: initcheck: skipped (SKIP_RETURN_CODE=77) in a whole-device suite, "
                    "whose every test must execute")
        self.failure(expected)
        self.fixture.declare("ctest-cugeo-geometry-cudf-interop-whole-gpu", "init*", "no compute-sanitizer")
        done = self.fixture.check()
        self.failure(expected, done)
        declaration = "tests/membership/skips/ctest-cugeo-geometry-cudf-interop-whole-gpu/init*.txt"
        self.assertIn(f"{declaration}: ctest-cugeo-geometry-cudf-interop-whole-gpu is a whole-device suite, whose every test must "
                      "execute; delete the declaration", done.stdout)
        self.failure(f"{declaration}: ", self.fixture.preflight())

    def test_a_test_of_a_later_tier_skips_without_a_row_and_fails_when_it_runs(self) -> None:
        self.fixture.edit(TEST_A, "    def test_other(self):", "    @tiers.tier('on-demand')\n    def test_later(self):"
                          "\n        pass\n\n    def test_other(self):")
        self.fixture.edit(TEST_A, "import unittest\n", TIERS_IMPORT)
        self.fixture.run_gate()
        self.passes(self.fixture.check())
        self.fixture.ctest("ctest-cugeo-geometry-cuda", "nightly")
        self.failure("ctest-cugeo-geometry-cuda: slow: ran in a merge run but its tier is nightly")

    def test_a_record_that_lists_no_test_fails(self) -> None:
        (self.fixture.logs / "ctest-cugeo-geometry-cudf-interop.junit.xml").write_text('<testsuite tests="0"></testsuite>\n')
        self.failure("ctest-cugeo-geometry-cudf-interop: the run record lists no test")

    def test_a_missing_run_record_fails(self) -> None:
        for record in ("python-api.tests.tsv", "live/summary.json"):
            with self.subTest(record=record):
                moved = self.fixture.work / "moved"
                (self.fixture.logs / record).rename(moved)
                self.failure("no usable run record: missing")
                moved.rename(self.fixture.logs / record)

    def test_a_left_out_suite_needs_no_tree_record_control_or_coverage(self) -> None:
        self.fixture.edit("tests/membership/negative-controls.tsv", "guard\tsuite\ttest\n",
                          f"guard\tsuite\ttest\n{coverage.GUARDS[0]}\tctest-cugeo-geometry-velox\tvelox_ok\n")
        self.fixture.track()
        shutil.rmtree(self.fixture.tree("ctest-cugeo-geometry-velox"))
        (self.fixture.logs / "ctest-cugeo-geometry-velox.junit.xml").unlink()
        done = self.fixture.check()
        self.failure(f"ctest-cugeo-geometry-velox: {CANNOT_LIST}", done)
        self.assertIn("backends/velox/CMakeLists.txt: runs in no gate suite", done.stdout)
        self.assertIn("negative-controls.tsv: ctest-cugeo-geometry-velox velox_ok: the control did not run", done.stdout)
        leave = ("--leave-out", "ctest-cugeo-geometry-velox")
        self.passes(self.fixture.check("merge", *leave))
        self.assertNotIn("ctest-cugeo-geometry-velox", {row[0] for row in self.fixture.listing()})
        (self.fixture.logs / "python-api.tests.tsv").unlink()
        self.failure("python-api: no usable run record", self.fixture.check("merge", *leave))

    def test_a_check_of_one_suite_still_fails_its_skipped_or_missing_tests(self) -> None:
        # A scoped gate runs python-qualification alone and leaves every other membership suite out of the check,
        # with neither their trees nor their records.
        leave = [argument for name in tables.suites() if name != "python-qualification"
                 for argument in ("--leave-out", name)]
        shutil.rmtree(self.fixture.build)
        for record in ("cargo-test.log", "live", "python-api.tests.tsv", "python-stage-oracle.tests.tsv",
                       *(f"{name}.junit.xml" for name, suite in tables.suites().items() if suite.kind == "ctest")):
            path = self.fixture.logs / record
            shutil.rmtree(path) if path.is_dir() else path.unlink()
        self.passes(self.fixture.check("merge", *leave))
        self.fixture.undeclare("python-qualification", "test_a.Checks.test_may_skip")
        self.failure("python-qualification: test_a.Checks.test_may_skip: skipped (optional service absent) without "
                     "a declared skip", self.fixture.check("merge", *leave))
        self.fixture.declare("python-qualification", "test_a.Checks.test_may_skip", SKIP_REASON)
        record = self.fixture.logs / "python-qualification.tests.tsv"
        record.write_text("".join(line for line in record.read_text().splitlines(keepends=True)
                                  if "test_other" not in line))
        self.failure(f"python-qualification: test_a.Checks.test_other: its build lists it at tier merge, {NOT_RUN}",
                     self.fixture.check("merge", *leave))

    def test_a_scoped_check_skips_the_unrun_file_rule_that_a_full_check_keeps(self) -> None:
        # cugeo-geometry-cudf's tree adds a directory outside its source, as it adds common/metadata: a full run
        # covers that directory's add_test file, and a scope leaves the tree out and builds none.
        self.fixture.write("common/shared/CMakeLists.txt", add_test("shared_ok", TRUE))
        self.fixture.edit("backends/cudf/CMakeLists.txt", "enable_testing()\n",
                          'enable_testing()\nadd_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../../common/shared" '
                          "shared)\n")
        self.fixture.track()
        self.fixture.configure("ctest-cugeo-geometry-cudf")
        self.fixture.run_gate()
        self.passes(self.fixture.check())
        orphan = "tests/test_orphan.py"
        self.fixture.write(orphan, UNIT)
        self.fixture.track()
        unrun = f"{orphan}: runs in no gate suite and is not in unrun.tsv"
        shared = "common/shared/CMakeLists.txt: runs in no gate suite and is not in unrun.tsv"
        self.failure(unrun)
        leave = [argument for name in tables.suites() if name != "python-qualification"
                 for argument in ("--leave-out", name)]
        done = self.fixture.check("merge", *leave)
        self.failure(unrun, done)
        self.assertNotIn(shared, done.stdout)
        shutil.rmtree(self.fixture.build)
        done = self.fixture.check("merge", *leave)
        self.failure(unrun, done)
        self.assertIn(shared, done.stdout)
        self.passes(self.fixture.check("merge", "--scoped", *leave))

    def test_an_unregistered_backend_test_fails_a_check_that_leaves_its_built_tree_out(self) -> None:
        # The check of a derived selection, which tools/ci_gate.py narrows after building every tree: no --scoped,
        # and every membership suite outside the selection left out. A left-out tree that is built counts the files
        # its listing registers, not every file under its source, so a test file no tree registers still fails.
        orphan = "backends/cudf/tests/test_unregistered.py"
        self.fixture.write(orphan, UNIT)
        self.fixture.track()
        unrun = f"{orphan}: runs in no gate suite and is not in unrun.tsv"
        for selected in ("python-qualification", "ctest-cugeo-geometry-cudf"):
            with self.subTest(selected=selected):
                leave = [argument for name in tables.suites() if name not in ("python-qualification", selected)
                         for argument in ("--leave-out", name)]
                self.failure(unrun, self.fixture.check("merge", *leave))
        leave = [argument for name in tables.suites() if name != "python-qualification"
                 for argument in ("--leave-out", name)]
        (self.fixture.tree("ctest-cugeo-geometry-cudf") / "CMakeCache.txt").unlink()
        self.failure("ctest-cugeo-geometry-cudf: left out, but its built tree cannot be listed",
                     self.fixture.check("merge", *leave))

    def test_a_left_out_name_that_is_no_suite_is_a_usage_error(self) -> None:
        done = self.fixture.tool("preflight", "--leave-out", "cargo-fmt", str(self.fixture.build))
        self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
        self.assertIn("--leave-out", done.stderr)

    def test_an_unknown_status_or_outcome_fails(self) -> None:
        junit = self.fixture.logs / "ctest-cugeo-geometry-cudf-interop.junit.xml"
        junit.write_text(junit.read_text().replace('status="run"', 'status="maybe"'))
        self.failure("ctest-cugeo-geometry-cudf-interop: no usable run record")
        self.fixture.run_gate()
        unit = self.fixture.logs / "python-api.tests.tsv"
        unit.write_text(unit.read_text().replace("\tpass\t", "\tmaybe\t"))
        self.failure("unknown outcome 'maybe'")
        self.fixture.run_gate()
        self.fixture.live[0]["status"] = "MAYBE"
        (self.fixture.logs / "live/summary.json").write_text(json.dumps(self.fixture.live))
        self.failure("unknown status 'MAYBE'")

    def test_an_untiered_ctest_entry_fails(self) -> None:
        self.fixture.write("backends/cudf-interop/CMakeLists.txt", INTEROP_TREE
                           + add_test("untiered", TRUE, 'LABELS "gpu"'))
        self.fixture.run_gate()
        self.failure("ctest-cugeo-geometry-cudf-interop: untiered: tier labels [], expected exactly one of merge, nightly, on-demand")

    def test_a_record_or_tree_of_another_checkout_fails(self) -> None:
        other = self.fixture.work / "other"
        shutil.copytree(self.fixture.root / "backends/cudf-interop", other)
        self.fixture.configure("ctest-cugeo-geometry-cudf-interop", source=other)
        self.fixture.build_tree("ctest-cugeo-geometry-cudf-interop")
        self.failure(f"ctest-cugeo-geometry-cudf-interop: {CANNOT_LIST}: ctest-cugeo-geometry-cudf-interop: "
                     f"{self.fixture.tree('ctest-cugeo-geometry-cudf-interop')} was configured from {other}")
        self.failure(f"was configured from {other}", self.fixture.preflight())
        self.fixture.configure("ctest-cugeo-geometry-cudf-interop")
        self.fixture.run_gate()
        record = self.fixture.logs / "python-api.tests.tsv"
        record.write_text(record.read_text().replace(str(self.fixture.root.resolve()), "/elsewhere"))
        self.failure("was recorded in the checkout /elsewhere")
        self.fixture.cargo_results[0] = (self.fixture.work / "crates/fixture", *self.fixture.cargo_results[0][1:])
        self.fixture.run_gate()
        self.failure(f"cargo-test: {CANNOT_LIST}: cargo built the package")

    def test_an_ignored_cargo_test_that_nothing_runs_fails_until_waived(self) -> None:
        self.fixture.live = [{"test": "fixture::tests::other", "status": "PASS", "tier": "merge"}]
        self.fixture.live_listed = {"fixture::tests::other": "merge"}
        self.fixture.run_gate()
        self.failure(f"cargo-test: {LIB}::tests::ignored_one: #[ignore] and run by no live test or ctest entry")
        self.fixture.declare("cargo-test", f"{LIB}::tests::ignored_one", "needs a service the gate lacks")
        done = self.fixture.check()
        self.passes(done)
        self.assertIn(f"SKIP cargo-test: {LIB}::tests::ignored_one: ignored (waived: needs a service", done.stdout)

    def test_an_ignored_cargo_test_filtered_out_of_its_run_needs_a_runner_all_the_same(self) -> None:
        """Ownership of an ``#[ignore]`` test comes from the build's listing, not from the run's results."""
        self.fixture.run_gate()
        del self.fixture.cargo_results[0][3]["tests::ignored_one"]
        (self.fixture.logs / "cargo-test.log").write_text(cargo_log(self.fixture.cargo_results, self.fixture.deps))
        self.passes(self.fixture.check())
        self.fixture.live = [{"test": "fixture::tests::other", "status": "PASS", "tier": "merge"}]
        self.fixture.live_listed = {"fixture::tests::other": "merge"}
        (self.fixture.logs / "live/summary.json").write_text(json.dumps(self.fixture.live))
        self.fixture.list_live(self.fixture.live_listed)
        self.failure(f"cargo-test: {LIB}::tests::ignored_one: #[ignore] and run by no live test or ctest entry")

    def test_a_test_file_no_suite_runs_fails_until_unrun_names_it(self) -> None:
        for path in ("tests/test_orphan.py", "backends/orphan/CMakeLists.txt"):
            with self.subTest(path=path):
                self.fixture.write(path, "add_test(NAME orphan COMMAND x)\n" if path.endswith(".txt") else UNIT)
                self.fixture.track()
                self.failure(f"{path}: runs in no gate suite and is not in unrun.tsv")
                self.fixture.edit("tests/membership/unrun.tsv", "path\treason\n",
                                  f"path\treason\n{path}\tno gate lane builds it\n")
                self.passes(self.fixture.check())

    def test_a_negative_control_that_skipped_or_did_not_run_fails(self) -> None:
        controls = "tests/membership/negative-controls.tsv"
        for test, expected in (("test_may_skip", "the control skipped (optional service absent)"),
                               ("test_gone", "the control did not run")):
            with self.subTest(test=test):
                self.fixture.edit(controls, "test_bad_input_fails\n", f"{test}\n")
                self.failure(f"negative-controls.tsv: python-qualification test_a.Checks.{test}: {expected}")
                self.fixture.edit(controls, f"{test}\n", "test_bad_input_fails\n")

    def test_a_test_name_or_id_given_twice_fails(self) -> None:
        """One name registered in two directories of a tree: one result would hide the other's skip."""
        self.fixture.write("backends/cudf-interop/sub/CMakeLists.txt", add_test(
            "interop_ok", '/bin/sh -c "echo SKIP absent && exit 77"', 'LABELS "tier:merge" SKIP_RETURN_CODE 77'))
        self.fixture.write("backends/cudf-interop/CMakeLists.txt", INTEROP_TREE
                           + "add_subdirectory(sub)\n")
        self.fixture.track()
        self.fixture.run_gate()
        expected = "registers a test name twice, so one result hides another: ['interop_ok']"
        self.failure(expected)
        self.failure(expected, self.fixture.preflight())
        self.fixture.write("backends/cudf-interop/CMakeLists.txt", INTEROP_TREE)
        (self.fixture.root / "backends/cudf-interop/sub/CMakeLists.txt").unlink()
        self.fixture.track()
        self.fixture.run_gate()
        self.passes(self.fixture.check())
        junit = self.fixture.logs / "ctest-cugeo-geometry-cudf-interop.junit.xml"
        text = junit.read_text()
        case = text[text.index("<testcase"):text.index("</testcase>") + len("</testcase>")]
        unit = self.fixture.logs / "python-api.tests.tsv"
        row = unit.read_text().splitlines()[-1]
        live = self.fixture.live[0]
        for name, write, message in (
                ("junit", lambda: junit.write_text(text.replace(case, case + case)), "has two results"),
                ("unittest", lambda: unit.write_text(unit.read_text() + row.replace("\tpass\t", "\tskip\t") + "\n"),
                 "has two rows"),
                ("live", lambda: (self.fixture.logs / "live/summary.json").write_text(json.dumps([live, live])),
                 "has two entries"),
                ("cargo listing", lambda: (self.fixture.logs / "cargo-test.log").write_text(cargo_log(
                    self.fixture.cargo_results * 2, self.fixture.deps)), f"two test binaries list {LIB}::tests::")):
            with self.subTest(record=name):
                self.fixture.run_gate()
                write()
                self.failure(message)


class BudgetTests(MembershipTestCase):
    """A merge-tier ctest entry over 60 s in a merge run is reported as SLOW; over 90 s without the label
    budget:exempt it is also flagged OVER; the check never fails on time. The fixture's real ctest records carry
    the entry's seconds, which these tests overwrite."""

    SUITE = "ctest-cugeo-geometry-cuda"

    def take(self, test: str, seconds: str, suite: str = SUITE) -> None:
        """Rewrite the ``time`` of `test` in `suite`'s JUnit file."""
        junit = self.fixture.logs / f"{suite}.junit.xml"
        text = junit.read_text()
        rewritten = re.sub(rf'(<testcase name="{test}"[^>]* time=")[^"]*"', rf'\g<1>{seconds}"', text)
        self.assertNotEqual(rewritten, text)
        junit.write_text(rewritten)

    def lines(self, done: subprocess.CompletedProcess, kind: str) -> list[str]:
        return [line for line in done.stdout.splitlines() if line.startswith(f"{kind} ")]

    def test_an_entry_over_90_seconds_is_flagged_naming_the_entry_and_its_time_and_the_check_passes(self) -> None:
        self.take("ok", "95.25")
        done = self.fixture.check()
        self.passes(done)
        self.assertIn("test-membership: 0 problems", done.stdout)
        self.assertEqual(self.lines(done, "SLOW"), ["SLOW ctest-cugeo-geometry-cuda: ok: 95.2 s"])
        self.assertEqual(self.lines(done, "OVER"), ["OVER ctest-cugeo-geometry-cuda: ok: 95.2 s"])

    def test_an_entry_between_60_and_90_seconds_is_reported_and_not_flagged(self) -> None:
        for seconds, slow, over in (("60", False, False), ("60.01", True, False), ("72.5", True, False),
                                    ("90", True, False), ("90.01", True, True)):
            with self.subTest(seconds=seconds):
                self.take("ok", seconds)
                done = self.fixture.check()
                self.passes(done)
                line = f"ctest-cugeo-geometry-cuda: ok: {float(seconds):.1f} s"
                self.assertEqual(self.lines(done, "SLOW"), [f"SLOW {line}"] if slow else [])
                self.assertEqual(self.lines(done, "OVER"), [f"OVER {line}"] if over else [])

    def test_slow_entries_are_reported_slowest_first_across_suites(self) -> None:
        self.take("ok", "61")
        self.take("cudf_ok", "80", "ctest-cugeo-geometry-cudf")
        done = self.fixture.check()
        self.passes(done)
        self.assertEqual(self.lines(done, "SLOW"),
                         ["SLOW ctest-cugeo-geometry-cudf: cudf_ok: 80.0 s", "SLOW ctest-cugeo-geometry-cuda: ok: 61.0 s"])

    def test_only_the_label_exempts_an_entry_over_90_seconds(self) -> None:
        self.fixture.write("backends/cuda/CMakeLists.txt", SDK_TREE + add_test(
            "exempt", "fixture_client", 'LABELS "budget:exempt;tier:merge"'))
        self.fixture.track()
        self.fixture.configure("ctest-cugeo-geometry-cuda")
        self.fixture.run_gate()
        self.take("exempt", "400")
        done = self.fixture.check()
        self.passes(done)
        self.assertEqual(self.lines(done, "SLOW"), ["SLOW ctest-cugeo-geometry-cuda: exempt: 400.0 s (budget:exempt)"])
        self.assertEqual(self.lines(done, "OVER"), [])
        self.take("ok", "400")
        done = self.fixture.check()
        self.passes(done)
        self.assertEqual(self.lines(done, "OVER"), ["OVER ctest-cugeo-geometry-cuda: ok: 400.0 s"])

    def test_an_entry_of_a_later_tier_or_in_a_later_run_is_not_budgeted(self) -> None:
        self.fixture.run_gate("nightly")
        self.take("slow", "900")
        self.take("ok", "900")
        done = self.fixture.check("nightly")
        self.passes(done)
        self.assertEqual([*self.lines(done, "SLOW"), *self.lines(done, "OVER")], [])

    def test_a_skipped_entry_is_not_budgeted(self) -> None:
        self.fixture.write("backends/cuda/CMakeLists.txt", SDK_TREE + add_test(
            "stub", '/bin/sh -c "exit 77"', 'LABELS "tier:merge" SKIP_RETURN_CODE 77'))
        self.fixture.declare("ctest-cugeo-geometry-cuda", "stub")
        self.fixture.track()
        self.fixture.configure("ctest-cugeo-geometry-cuda")
        self.fixture.run_gate()
        self.take("stub", "400")
        done = self.fixture.check()
        self.passes(done)
        self.assertEqual([*self.lines(done, "SLOW"), *self.lines(done, "OVER")], [])

    def take_unit(self, test: str, seconds: str, suite: str = "python-api") -> str:
        """Rewrite the ``seconds`` of the row of the test whose ID ends with `test` in `suite`'s record; its ID."""
        record = self.fixture.logs / f"{suite}.tests.tsv"
        lines, found = record.read_text().splitlines(), []
        for number, line in enumerate(lines):
            fields = line.split("\t")
            if len(fields) == 7 and fields[0].endswith(test):
                fields[5] = seconds
                lines[number] = "\t".join(fields)
                found.append(fields[0])
        self.assertEqual(len(found), 1, found)
        record.write_text("\n".join(lines) + "\n")
        return found[0]

    def test_a_unittest_test_is_budgeted_like_a_ctest_entry(self) -> None:
        for seconds, slow, over in (("60", False, False), ("60.01", True, False), ("90", True, False),
                                    ("95.25", True, True)):
            with self.subTest(seconds=seconds):
                self.fixture.run_gate()
                test = self.take_unit("Api.test_round_trip", seconds)
                done = self.fixture.check()
                self.passes(done)
                line = f"python-api: {test}: {float(seconds):.1f} s"
                self.assertEqual(self.lines(done, "SLOW"), [f"SLOW {line}"] if slow else [])
                self.assertEqual(self.lines(done, "OVER"), [f"OVER {line}"] if over else [])

    def test_unittest_and_ctest_entries_share_one_slowest_first_report(self) -> None:
        self.take("ok", "61")
        test = self.take_unit("Api.test_round_trip", "80")
        done = self.fixture.check()
        self.passes(done)
        self.assertEqual(self.lines(done, "SLOW"), [f"SLOW python-api: {test}: 80.0 s", "SLOW ctest-cugeo-geometry-cuda: ok: 61.0 s"])

    def test_only_budget_exempt_with_a_reason_exempts_a_unittest_test_over_90_seconds(self) -> None:
        source = (TIERS_IMPORT + "from tiers import tier\n\n\n"
                  "class Api(unittest.TestCase):\n    @tier(\"merge\", budget_exempt=\"needs a full pass\")\n"
                  "    def test_round_trip(self):\n        pass\n\n    def test_plain(self):\n        pass\n")
        self.fixture.write("tests/test_cugeo.py", source)
        self.fixture.track()
        self.fixture.run_gate()
        exempt = self.take_unit("Api.test_round_trip", "400")
        plain = self.take_unit("Api.test_plain", "400")
        done = self.fixture.check()
        self.passes(done)
        self.assertEqual(self.lines(done, "SLOW"), [f"SLOW python-api: {exempt}: 400.0 s (budget:exempt)",
                                                    f"SLOW python-api: {plain}: 400.0 s"])
        self.assertEqual(self.lines(done, "OVER"), [f"OVER python-api: {plain}: 400.0 s"])

    def test_an_exemption_that_is_no_literal_reason_on_a_merge_test_fails(self) -> None:
        for decorator in ('tier("nightly", budget_exempt="why")', 'tier("merge", budget_exempt="")',
                          'tier("merge", budget_exempt=REASON)', 'tier("merge", exempt="why")'):
            with self.subTest(decorator=decorator):
                self.fixture.write("tests/test_cugeo.py", TIERS_IMPORT + "from tiers import tier\nREASON = 'why'\n\n\n"
                                   f"class Api(unittest.TestCase):\n    @{decorator}\n    def test_round_trip(self):\n"
                                   "        pass\n")
                self.failure("a tier decorator's only keyword is budget_exempt")

    def test_a_second_tier_decorator_on_a_test_or_class_fails_whatever_its_exemption(self) -> None:
        for stack in ('@tier("merge")\n    @tier("merge", budget_exempt=REASON)', '@tier("merge")\n    @tier("merge", budget_exempt="")',
                      '@tier("merge", budget_exempt="why")\n    @tier("merge")', '@tier("nightly")\n    @tier("merge")'):
            with self.subTest(stack=stack):
                self.fixture.write("tests/test_cugeo.py", TIERS_IMPORT + "from tiers import tier\nREASON = 'why'\n\n\n"
                                   f"class Api(unittest.TestCase):\n    {stack}\n    def test_round_trip(self):\n        pass\n")
                self.failure("more than one tier decorator")
        self.fixture.write("tests/test_cugeo.py", TIERS_IMPORT + "from tiers import tier\n\n\n"
                           '@tier("merge")\n@tier("nightly")\nclass Api(unittest.TestCase):\n    def test_round_trip(self):\n        pass\n')
        self.failure("more than one tier decorator")

    def test_a_unittest_test_that_skipped_or_is_of_a_later_tier_is_not_budgeted(self) -> None:
        self.fixture.write("tests/test_cugeo.py", "import unittest\n\n\nclass Api(unittest.TestCase):\n"
                           "    @unittest.skip('why')\n    def test_round_trip(self):\n        pass\n")
        self.fixture.declare("python-api", "tests.test_cugeo.Api.test_round_trip")
        self.fixture.run_gate()
        self.take_unit("Api.test_round_trip", "900")
        done = self.fixture.check()
        self.passes(done)
        self.assertEqual([*self.lines(done, "SLOW"), *self.lines(done, "OVER")], [])
        self.fixture.run_gate("nightly")
        self.take_unit("Api.test_round_trip", "900")
        done = self.fixture.check("nightly")
        self.passes(done)
        self.assertEqual([*self.lines(done, "SLOW"), *self.lines(done, "OVER")], [])

    def test_an_unusable_unittest_duration_fails(self) -> None:
        for seconds in ("soon", "nan", "-1", "inf", "", "-"):
            with self.subTest(seconds=seconds):
                self.fixture.run_gate()
                self.take_unit("Api.test_round_trip", seconds)
                self.failure("is no duration")

    def test_an_unusable_ctest_record_fails_the_budget_check_too(self) -> None:
        junit = self.fixture.logs / "ctest-cugeo-geometry-cuda.junit.xml"
        text = junit.read_text()
        for name, write, message in (
                ("missing", lambda: junit.unlink(), "no usable run record: missing"),
                ("unparseable", lambda: junit.write_text(text[:len(text) // 2]), "no usable run record"),
                ("no test", lambda: junit.write_text('<testsuite tests="0"></testsuite>\n'),
                 "ctest-cugeo-geometry-cuda: the run record lists no test"),
                ("no time", lambda: junit.write_text(re.sub(r' time="[^"]*"', "", text)), "is no duration"),
                ("not a time", lambda: junit.write_text(re.sub(r' time="[^"]*"', ' time="soon"', text)),
                 "is no duration"),
                ("nan", lambda: junit.write_text(re.sub(r' time="[^"]*"', ' time="nan"', text)), "is no duration"),
                ("negative", lambda: junit.write_text(re.sub(r' time="[^"]*"', ' time="-1"', text)),
                 "is no duration")):
            with self.subTest(record=name):
                write()
                self.failure(message)
                junit.write_text(text)


class SourceListingTests(MembershipTestCase):
    """A unittest suite's listing is read from its sources: a source the check cannot read fails the check,
    naming the file and line."""

    def test_sources_it_cannot_read_fail_naming_the_file_and_line(self) -> None:
        unit = UNIT.replace("import unittest\n", "import unittest\nfrom helpers import make_base, extra\n")
        # (label, source, the text of the line the failure names, what the failure says)
        for label, text, at, expected in (
                ("syntax", unit + "\ndef broken(:\n", "def broken(:", "does not parse"),
                ("load_tests", unit + "\n\ndef load_tests(loader, tests, pattern):\n    return tests\n",
                 "def load_tests", "load_tests decides the module's tests at run time"),
                ("compound load_tests", unit + "\nif True:\n    def load_tests(loader, tests, pattern):\n"
                 "        return tests\n", "def load_tests", "load_tests decides the module's tests at run time"),
                ("global", unit + "\n\ndef reset():\n    global Checks\n    Checks = None\n", "global Checks",
                 "a global statement may rebind the module's names at run time"),
                ("setattr", unit + "\nsetattr(Checks, 'test_made', lambda self: None)\n", "setattr(",
                 "a top-level setattr call may define tests"),
                ("type", unit + "\nMade = type('Made', (unittest.TestCase,), {})\n", "Made = ",
                 "a top-level type call may define tests"),
                ("conditional", unit + "\nif True:\n    class Late(unittest.TestCase):\n        pass\n", "class Late",
                 "a class defined under a top-level if statement"),
                ("base", unit + "\n\nclass Made(make_base()):\n    def test_x(self):\n        pass\n", "class Made",
                 "Made's base make_base() is not a class this check can read"),
                ("decorator", unit + "\n\n@extra\nclass More(unittest.TestCase):\n    pass\n", "@extra",
                 "More's decorator extra may add tests"),
                ("metaclass", unit + "\n\nclass More(unittest.TestCase, metaclass=type):\n    pass\n", "class More",
                 "More passes class keywords such as a metaclass"),
                ("tier", unit + "\n\nclass More(unittest.TestCase):\n    @tiers.tier(LATER)\n    def test_x(self):"
                 "\n        pass\n", "@tiers.tier(LATER)",
                 "a tier decorator whose argument is no literal tier of merge, nightly, on-demand"),
                ("attribute", unit + "\n\nclass More(unittest.TestCase):\n    test_x = extra\n", "test_x = ",
                 "test_x is assigned a value that may be a test"),
                ("body", unit + "\n\nclass More(unittest.TestCase):\n    for name in 'ab':\n        pass\n", "for name",
                 "More's body runs a for statement, which may define tests"),
                ("rebound", unit + "\nChecks = extra\n", "Checks = ", "rebinds or deletes Checks, a test case"),
                ("deleted", unit + "\ndel Checks\n", "del Checks", "rebinds or deletes Checks, a test case"),
                ("star", "from helpers import *\n" + UNIT, "import *",
                 "a star import binds names only an import shows")):
            with self.subTest(label):
                self.fixture.write(TEST_A, text)
                line = next(number for number, written in enumerate(text.splitlines(), 1) if at in written)
                said, path = self.unreadable(), self.fixture.root / TEST_A
                if label == "syntax":
                    self.assertTrue(said.startswith(f"{path}: does not parse: "), said)
                    self.assertIn(f"line {line}", said)
                else:
                    self.assertEqual(said, f"{path}:{line}: {expected}")
        self.fixture.write(TEST_A, "import unittest\n")
        self.assertEqual(self.unreadable(), "python-qualification: its sources define no test")

    def test_a_test_case_name_a_later_def_or_compound_statement_binds_or_deletes_fails_where_the_loader_drops_it(
            self) -> None:
        unit = UNIT + "\n\nclass Kept(unittest.TestCase):\n    def test_kept(self):\n        pass\n"
        # (label, source, the text of the line the failure names)
        for label, text, at in (
                ("def", unit + "\n\ndef Checks():\n    pass\n", "def Checks"),
                ("async def", unit + "\n\nasync def Checks():\n    pass\n", "async def Checks"),
                ("compound assignment", unit + "\nif True:\n    Checks = None\n", "    Checks = None"),
                ("compound del", unit + "\ntry:\n    del Checks\nexcept NameError:\n    pass\n", "    del Checks"),
                ("compound import", unit + "\nfor _ in [1]:\n    from unittest import mock as Checks\n",
                 "import mock as Checks"),
                ("walrus", unit + "\nprint(Checks := None)\n", "print(Checks")):
            with self.subTest(label):
                self.fixture.write(TEST_A, text)
                shutil.rmtree(self.fixture.logs, ignore_errors=True)
                self.fixture.logs.mkdir(parents=True)
                done = self.fixture.tool("unittest", "python-qualification", str(self.fixture.logs))
                observed, _ = unittests.unittest_record(self.fixture.root,
                                                        self.fixture.logs / "python-qualification.tests.tsv")
                self.assertEqual(set(observed), {"test_a.Kept.test_kept"}, done.stdout + done.stderr)
                line = next(number for number, written in enumerate(text.splitlines(), 1) if at in written)
                self.assertEqual(self.unreadable(), f"{self.fixture.root / TEST_A}:{line}: rebinds or deletes "
                                                    "Checks, a test case")

    def test_a_test_case_name_rebound_through_a_star_a_global_or_the_module_object_fails_where_the_loader_drops_it(
            self) -> None:
        kept = "\n\nclass Kept(unittest.TestCase):\n    def test_kept(self):\n        pass\n"
        unit = UNIT + kept
        imported = "import unittest\nfrom helper_cases import Checks\n" + kept
        directory = Path(TEST_A).parent
        self.fixture.write(f"{directory}/helper_cases.py", UNIT)
        self.fixture.write(f"{directory}/helpers.py", "Checks = None\n")
        star = "a star import binds names only an import shows"
        dynamic = "may rebind the module's names at run time"
        # (label, source, the text of the line the failure names, what the failure says)
        for label, text, at, expected in (
                ("compound star", unit + "\nif True:\n    from helpers import *\n", "import *", star),
                ("global of an imported case", imported + "\n\ndef drop():\n    global Checks\n    Checks = None\n"
                 "\n\ndrop()\n", "global Checks", f"a global statement {dynamic}"),
                ("global load_tests", unit + "\n\ndef install():\n    global load_tests\n\n"
                 "    def load_tests(loader, tests, pattern):\n        return loader.loadTestsFromTestCase(Kept)\n"
                 "\n\ninstall()\n", "global load_tests", f"a global statement {dynamic}"),
                ("globals", unit + "\nglobals()['Checks'] = None\n", "globals()", f"globals {dynamic}"),
                ("module by __name__", unit + "\nimport sys\nsys.modules[__name__].Checks = None\n", "sys.modules",
                 f"__name__ {dynamic}"),
                ("module by import", unit + "\nimport test_a\ntest_a.Checks = None\n", "test_a.Checks",
                 written("test_a")),
                ("class attribute",
                 unit + "\ndel Checks.test_bad_input_fails, Checks.test_may_skip, Checks.test_other\n",
                 "del Checks", written("Checks")),
                ("computed delattr", unit + "\nfor name in ['test_bad_input_fails', 'test_may_skip', 'test_other']:\n"
                 "    delattr(Checks, name)\n", "delattr(", written("Checks")),
                ("computed receiver", unit + "\ndel (Checks if True else Kept).test_other\n", "del (Checks",
                 written("Checks if True else Kept")),
                ("parameter receiver", unit + "\n\ndef drop(case):\n    del case.test_other\n\n\ndrop(Checks)\n",
                 "del case", written("case")),
                ("module entry",
                 unit + "\nimport sys\nimport types\nsys.modules['test_a'] = types.ModuleType('test_a')\n",
                 "sys.modules[", written("sys.modules"))):
            with self.subTest(label):
                self.fixture.write(TEST_A, text)
                shutil.rmtree(self.fixture.logs, ignore_errors=True)
                self.fixture.logs.mkdir(parents=True)
                done = self.fixture.tool("unittest", "python-qualification", str(self.fixture.logs))
                observed, _ = unittests.unittest_record(self.fixture.root,
                                                        self.fixture.logs / "python-qualification.tests.tsv")
                remaining = {"test_a.Kept.test_kept", "test_a.Checks.test_bad_input_fails",
                             "test_a.Checks.test_may_skip"}
                loaded = {"computed receiver": remaining, "parameter receiver": remaining,
                          "module entry": set()}.get(label, {"test_a.Kept.test_kept"})
                self.assertEqual(set(observed), loaded, done.stdout + done.stderr)
                line = next(number for number, written in enumerate(text.splitlines(), 1) if at in written)
                self.assertEqual(self.unreadable(), f"{self.fixture.root / TEST_A}:{line}: {expected}")

    def unreadable(self) -> str:
        """What the check says it cannot read of python-qualification's sources: one problem."""
        prefix = f"python-qualification: {CANNOT_LIST}: "
        problems = [problem for problem in self.problems(self.fixture.check()) if problem.startswith(prefix)]
        self.assertEqual(len(problems), 1, problems)
        return problems[0].removeprefix(prefix)

    def test_a_left_out_suite_s_sources_are_not_read(self) -> None:
        self.fixture.write(TEST_A, UNIT + "\ndef broken(:\n")
        self.passes(self.fixture.check("merge", "--leave-out", "python-qualification"))


class SourcesTests(unittest.TestCase):
    """membership.sources reads the tests and tiers that the tool's unittest runner loads, as `python -m unittest`
    loads them, from sources that inherit, mix in, import, alias and nest test cases."""

    SHAPES = textwrap.dedent(f"""\
        import sys
        import unittest
        from unittest import TestCase as Case
        sys.path.insert(0, {str(ROOT / 'tools')!r})
        from tiers import tier


        class Shared:
            def test_shared(self):
                pass

            def helper(self):
                pass


        @tier("nightly")
        class Base(unittest.TestCase):
            def test_base(self):
                pass

            @tier("on-demand")
            def test_on_demand(self):
                pass

            @tier("merge")
            def test_merge(self):
                pass


        class Derived(Shared, Base):
            test_on_demand = None

            def test_base(self):
                pass

            @property
            def test_property(self):
                return 1

            def runTest(self):
                pass


        class Only(Case):
            def runTest(self):
                pass


        Alias = Only


        class NotACase(RuntimeError):
            def test_not_loaded(self):
                pass
        """)
    IMPORTS = textwrap.dedent("""\
        import helper_cases
        from test_shapes import Base
        from helper_cases import Helper as Renamed


        class FromModule(helper_cases.Helper):
            def test_own(self):
                pass
        """)
    HELPER = "import unittest\n\n\nclass Helper(unittest.TestCase):\n    def test_helper(self):\n        pass\n"
    INNER = "import unittest\n\n\nclass Inner(unittest.TestCase):\n    def test_inner(self):\n        pass\n"

    def test_the_sources_give_the_tests_and_tiers_the_runner_loads(self) -> None:
        fixture = Fixture(self, gate=False)
        directory = "tests/qualification"
        for path, text in (("test_shapes.py", self.SHAPES), ("test_imports.py", self.IMPORTS),
                           ("helper_cases.py", self.HELPER), ("pkg/__init__.py", ""), ("pkg/test_inner.py", self.INNER),
                           ("plain/test_hidden.py", self.INNER.replace("Inner", "Hidden"))):
            fixture.write(f"{directory}/{path}", text)
        done = fixture.tool("unittest", "python-qualification", str(fixture.logs))
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        observed, _ = unittests.unittest_record(fixture.root, fixture.logs / "python-qualification.tests.tsv")
        loaded = {test: seen.tier for test, seen in observed.items()}
        self.assertEqual(sources.unittest_tests(fixture.root, tables.suites()["python-qualification"]), loaded)
        for test, tier in (("test_shapes.Derived.test_base", "nightly"), ("test_shapes.Derived.test_shared", "nightly"),
                           ("test_shapes.Base.test_on_demand", "on-demand"),
                           ("test_shapes.Derived.test_merge", "merge"), ("test_shapes.Only.runTest", "merge"),
                           ("helper_cases.Helper.test_helper", "merge"),
                           ("test_imports.FromModule.test_helper", "merge"),
                           ("pkg.test_inner.Inner.test_inner", "merge")):
            self.assertEqual(loaded.get(test), tier, test)
        for test in ("test_shapes.Derived.test_on_demand", "test_shapes.Derived.test_property",
                     "test_shapes.Derived.runTest", "test_shapes.NotACase.test_not_loaded",
                     "plain.test_hidden.Hidden.test_inner"):
            self.assertNotIn(test, loaded)


class ListTests(unittest.TestCase):
    """`list` checks the listing rules that read only the checkout, with no build directory and no run."""

    def setUp(self) -> None:
        self.fixture = Fixture(self, gate=False)

    def test_a_clean_checkout_passes_without_a_build_directory(self) -> None:
        done = self.fixture.tool("list")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertFalse(self.fixture.build.exists())

    def test_an_unlisted_test_file_an_unreadable_source_and_a_stale_skip_fail(self) -> None:
        self.fixture.write("tests/test_unlisted.py", UNIT)
        self.fixture.write(TEST_A, UNIT + "\ndef broken(:\n")
        self.fixture.declare("python-api", "test_gone.Missing.test_x")
        self.fixture.track()
        done = self.fixture.tool("list")
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        for expected in ("tests/test_unlisted.py: runs in no gate suite and is not in unrun.tsv",
                         "python-qualification: its build's test listing cannot be read", "does not parse",
                         "python-api: test_gone.Missing.test_x: a declared skip, but its build lists no such test"):
            self.assertIn(expected, done.stdout)


class PreflightTests(MembershipTestCase):
    def test_a_built_tree_of_this_checkout_passes(self) -> None:
        done = self.fixture.preflight()
        self.passes(done)
        self.assertIn("test-membership preflight: 0 problems", done.stdout)

    def test_a_stale_tree_fails(self) -> None:
        self.fixture.edit("backends/cuda/client.c", "return 0;", "return 0; /* changed */")
        done = self.fixture.preflight()
        self.failure("ctest-cugeo-geometry-cuda: ", done)
        self.assertIn("is not up to date: ninja would still run: output CMakeFiles/fixture_client.dir/client.c.o "
                      "older than most recent input", done.stdout)
        self.fixture.build_tree("ctest-cugeo-geometry-cuda")
        self.passes(self.fixture.preflight())

    def test_a_tree_whose_build_never_ran_fails(self) -> None:
        self.fixture.configure("ctest-cugeo-geometry-cuda")
        done = self.fixture.preflight()
        self.failure("is not up to date: ninja would still run: deps for 'CMakeFiles/fixture_client.dir/client.c.o' "
                     "are missing", done)

    def test_an_unbuilt_or_stale_output_a_test_names_fails(self) -> None:
        tree = self.fixture.tree("ctest-cugeo-geometry-cuda")
        injector = SDK_TREE + textwrap.dedent("""\
            add_library(cugeo_geometry_cuda_runtime_faults SHARED faults.c)
            set_target_properties(cugeo_geometry_cuda_runtime_faults PROPERTIES EXCLUDE_FROM_ALL TRUE)
            add_test(NAME preloads COMMAND fixture_client)
            set_tests_properties(preloads PROPERTIES LABELS "tier:merge"
              ENVIRONMENT "LD_PRELOAD=$<TARGET_FILE:cugeo_geometry_cuda_runtime_faults>")
            """)
        self.fixture.write("backends/cuda/CMakeLists.txt", injector)
        self.fixture.build_tree("ctest-cugeo-geometry-cuda")
        self.failure("ninja would still run: deps for 'CMakeFiles/cugeo_geometry_cuda_runtime_faults.dir/faults.c.o' are "
                     "missing",
                     self.fixture.preflight())
        subprocess.run(["ninja", "-C", str(tree), "libcugeo_geometry_cuda_runtime_faults.so"], capture_output=True,
                       check=True)
        self.passes(self.fixture.preflight())
        client = textwrap.dedent("""\
            add_executable(fixture_excluded client.c)
            set_target_properties(fixture_excluded PROPERTIES EXCLUDE_FROM_ALL TRUE)
            """) + add_test("excluded", "fixture_excluded")
        self.fixture.write("backends/cuda/CMakeLists.txt", injector + client)
        self.fixture.build_tree("ctest-cugeo-geometry-cuda")
        self.failure("ctest-cugeo-geometry-cuda: excluded: ctest finds no command to run; its executable is not built",
                     self.fixture.preflight())
        subprocess.run(["ninja", "-C", str(tree), "fixture_excluded"], capture_output=True, check=True)
        self.passes(self.fixture.preflight())
        self.fixture.edit("backends/cuda/client.c", "return 0;", "return 0; /* changed */")
        subprocess.run(["ninja", "-C", str(tree), "fixture_client", "libcugeo_geometry_cuda_runtime_faults.so"],
                       capture_output=True, check=True)
        self.failure("output CMakeFiles/fixture_excluded.dir/client.c.o older than most recent input",
                     self.fixture.preflight())

    def test_a_utility_target_that_runs_on_every_build_leaves_a_tree_up_to_date(self) -> None:
        self.fixture.write("backends/cuda/CMakeLists.txt", SDK_TREE + textwrap.dedent("""\
            add_custom_target(verify_sources COMMAND "${CMAKE_COMMAND}" -E true VERBATIM)
            add_dependencies(fixture_client verify_sources)
            add_custom_target(always ALL COMMAND "${CMAKE_COMMAND}" -E true VERBATIM)
            """))
        self.fixture.build_tree("ctest-cugeo-geometry-cuda")
        self.passes(self.fixture.preflight())

    def test_a_tree_of_another_generator_fails(self) -> None:
        self.fixture.configure("ctest-cugeo-geometry-cudf-interop", generator="Unix Makefiles")
        self.failure("ctest-cugeo-geometry-cudf-interop: ", done := self.fixture.preflight())
        self.assertIn("was configured for 'Unix Makefiles'; the gate builds with 'Ninja'", done.stdout)

    def test_a_missing_cugeo_geometry_velox_tree_fails_naming_its_builder(self) -> None:
        shutil.rmtree(self.fixture.tree("ctest-cugeo-geometry-velox"))
        tree = self.fixture.tree("ctest-cugeo-geometry-velox")
        self.failure(f"ctest-cugeo-geometry-velox: {tree} is not a configured tree; build it with "
                     "tools/build_native.sh --prefix <build-dir> --velox-rapids <patched-cudf>/rapids velox",
                     self.fixture.preflight())

    def test_a_left_out_suite_has_no_tree_read_and_another_missing_tree_still_fails(self) -> None:
        shutil.rmtree(self.fixture.tree("ctest-cugeo-geometry-velox"))
        self.passes(self.fixture.tool("preflight", "--leave-out", "ctest-cugeo-geometry-velox", str(self.fixture.build)))
        shutil.rmtree(self.fixture.tree("ctest-cugeo-geometry-cudf-interop"))
        done = self.fixture.tool("preflight", "--leave-out", "ctest-cugeo-geometry-velox", str(self.fixture.build))
        self.failure(f"ctest-cugeo-geometry-cudf-interop: {self.fixture.tree('ctest-cugeo-geometry-cudf-interop')} is not a configured tree", done)
        self.assertNotIn("ctest-cugeo-geometry-velox", done.stdout)

    def test_a_command_form_native_suite_refuses_fails(self) -> None:
        self.fixture.write("backends/cuda/CMakeLists.txt", SDK_TREE + add_test(
            "preloads", "fixture_client", 'LABELS "tier:merge" ENVIRONMENT "LD_PRELOAD=$<TARGET_FILE:fixture_faults>"'))
        self.fixture.build_tree("ctest-cugeo-geometry-cuda")
        self.failure("ctest-cugeo-geometry-cuda: native test loads an unapproved library: preloads: libfixture_faults.so: "
                     "tools/native/native_suite.py refuses this test", self.fixture.preflight())

    def test_a_guard_without_a_negative_control_fails(self) -> None:
        self.fixture.write("tools/check_new.py", "#!/usr/bin/env python3\n")
        self.fixture.track()
        self.failure("tools/check_new.py: no negative control in negative-controls.tsv", self.fixture.preflight())

    def test_an_unrun_row_or_control_naming_no_tracked_file_fails(self) -> None:
        self.fixture.edit("tests/membership/unrun.tsv", "path\treason\n", "path\treason\ntests/test_gone.py\tgone\n")
        self.fixture.edit("tests/membership/negative-controls.tsv", "guard\tsuite\ttest\n",
                          "guard\tsuite\ttest\ntools/check_gone.py\tnone\tgone\n")
        done = self.fixture.preflight()
        self.failure("unrun.tsv: tests/test_gone.py: not a tracked file", done)
        self.assertIn("negative-controls.tsv: tools/check_gone.py: not a tracked file", done.stdout)

    def test_a_declared_skip_without_a_reason_is_unreadable(self) -> None:
        self.fixture.declare("python-qualification", "test_a.Checks.test_may_skip", "-")
        done = self.fixture.preflight()
        self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
        self.assertIn("needs one non-empty one-line reason", done.stderr)


    def test_a_configuration_cmake_would_regenerate_fails(self) -> None:
        """An edit of only CMakeLists.txt, only an included .cmake file, or a new file a CONFIGURE_DEPENDS glob
        matches: each makes the next build regenerate, which a dry run of a copy of build.ninja does not show."""
        for name, change in (
                ("CMakeLists.txt", lambda: self.fixture.edit("backends/cuda/CMakeLists.txt",
                                                             "enable_testing()\n", "enable_testing()\n# changed\n")),
                ("extra.cmake", lambda: self.fixture.edit("backends/cuda/extra.cmake", "TRUE", "ON")),
                ("glob", lambda: self.fixture.write("backends/cuda/extra_a.c",
                                                    "int extra_a(void) { return 0; }\n"))):
            with self.subTest(change=name):
                change()
                done = self.fixture.preflight()
                source = self.fixture.root.resolve() / "backends/cuda" / name
                expected = ("a CONFIGURE_DEPENDS glob" if name == "glob"
                            else f"build.ninja is older than its input {source}")
                self.failure(expected, done)
                self.assertIn("; CMake would regenerate", done.stdout)
                self.fixture.build_tree("ctest-cugeo-geometry-cuda")
                self.passes(self.fixture.preflight())

    def test_a_preload_that_is_no_build_output_fails(self) -> None:
        tree = os.path.realpath(self.fixture.tree("ctest-cugeo-geometry-cuda"))
        self.fixture.write("backends/cuda/CMakeLists.txt", SDK_TREE + add_test(
            "preloads", "fixture_client",
            f'LABELS "tier:merge" ENVIRONMENT "LD_PRELOAD={tree}/libcugeo_geometry_cuda_runtime_faults.so"'))
        self.fixture.build_tree("ctest-cugeo-geometry-cuda")
        self.failure(f"preloads: preloads {tree}/libcugeo_geometry_cuda_runtime_faults.so, which is no build output of",
                     self.fixture.preflight())

    def test_a_file_a_test_runs_from_the_tree_must_be_a_build_output(self) -> None:
        stray = textwrap.dedent("""\
            file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/stray.sh" "#!/bin/sh\\n")
            file(CHMOD "${CMAKE_CURRENT_BINARY_DIR}/stray.sh" PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE)
            """) + add_test("stray", "${CMAKE_CURRENT_BINARY_DIR}/stray.sh")
        self.fixture.write("backends/cudf-interop/CMakeLists.txt", INTEROP_TREE + stray)
        self.fixture.build_tree("ctest-cugeo-geometry-cudf-interop")
        self.failure("stray.sh, which is no build output of", self.fixture.preflight())

    def test_a_missing_generated_output_under_cmakefiles_fails(self) -> None:
        self.fixture.write("backends/cuda/CMakeLists.txt", SDK_TREE + textwrap.dedent("""\
            add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/generated.txt"
              COMMAND "${CMAKE_COMMAND}" -E touch "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/generated.txt" VERBATIM)
            add_custom_target(generated ALL DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/generated.txt")
            """))
        self.fixture.build_tree("ctest-cugeo-geometry-cuda")
        self.passes(self.fixture.preflight())
        (self.fixture.tree("ctest-cugeo-geometry-cuda") / "CMakeFiles/generated.txt").unlink()
        self.failure("ninja would still run: output CMakeFiles/generated.txt doesn't exist", self.fixture.preflight())

    def test_a_fail_open_line_fails(self) -> None:
        self.fixture.write("tools/probe.sh", "make |" + "| true\n")
        self.fixture.track()
        self.failure("R1 tools/probe.sh:1", self.fixture.preflight())

    def test_an_upstream_internal_name_fails(self) -> None:
        self.fixture.write("docs/probe.md", "see " + "Edge" + "NodingBuilder\n")
        self.fixture.track()
        self.failure("U1 docs/probe.md:1: names " + "Edge" + "NodingBuilder", self.fixture.preflight())

    def test_a_const_structured_binding_copied_in_a_range_for_fails_after_line_splices(self) -> None:
        loop = "for (const auto [a, b] : pairs) {}"
        self.fixture.write("backends/probe_loop.cpp", f"/* a *\\\n/\n{loop}\n")
        self.fixture.track()
        self.failure("R3 backends/probe_loop.cpp:3", self.fixture.preflight())
        self.fixture.write("backends/probe_loop.cpp",
                           f'/\\\n/ {loop}\nauto s = R\\\n"x(\n{loop})x";\n%: define LOOP {loop}\n')
        self.fixture.track()
        self.passes(self.fixture.preflight())

    def test_a_fail_open_line_outside_the_project_directory_fails(self) -> None:
        shutil.rmtree(self.fixture.root / ".git")
        (self.fixture.root / ".gitlab/issues.json").unlink()
        subprocess.run(["git", "init", "-q", str(self.fixture.work)], check=True)
        hook = self.fixture.work / ".githooks/bootstrap.py"
        hook.parent.mkdir()
        hook.write_text("import sys\n")
        (self.fixture.work / ".gitlab").mkdir()
        (self.fixture.work / ".gitlab/issues.json").write_text(TRACKER_CONFIG)
        subprocess.run(["git", "-C", str(self.fixture.work), "add", "--", "repo", ".githooks", ".gitlab"], check=True)
        self.passes(self.fixture.preflight())
        hook.write_text("run() |" + "| true\n")
        subprocess.run(["git", "-C", str(self.fixture.work), "add", "--", ".githooks"], check=True)
        self.failure("R1 ../.githooks/bootstrap.py:1", self.fixture.preflight())

    def test_a_tracker_reference_in_any_library_fails(self) -> None:
        shutil.rmtree(self.fixture.root / ".git")
        (self.fixture.root / ".gitlab/issues.json").unlink()
        subprocess.run(["git", "init", "-q", str(self.fixture.work)], check=True)
        (self.fixture.work / ".gitlab").mkdir()
        (self.fixture.work / ".gitlab/issues.json").write_text(TRACKER_CONFIG)
        page = self.fixture.work / "cugeo-raster/docs/page.md"
        page.parent.mkdir(parents=True)
        page.write_text("Source: https://tracker.example/other/source\n"
                        "File: https://tracker.example/group/project/-/blob/main/file.py\n"
                        "Source query: https://example.org/?q=group/project%2012\n"
                        "Source userinfo: https://user)name(@external.example/?q=group/project%2012\n")
        subprocess.run(["git", "-C", str(self.fixture.work), "add", "--", "repo", ".gitlab", "cugeo-raster"],
                       check=True)
        self.passes(self.fixture.preflight())
        page.write_text("Not measured (#" + "12).\n")
        subprocess.run(["git", "-C", str(self.fixture.work), "add", "--", "cugeo-raster"], check=True)
        self.failure("T2 cugeo-raster/docs/page.md:1", self.fixture.preflight())
        for kind, representation in (("issues", "atom"), ("merge_requests", "atom"),
                                     ("milestones", "json"), ("work_items", "ics")):
            url = f"https://tracker.example/group/project/-/{kind}/12"
            for text in (url, url.replace("https://", "https://user(name)@"),
                         f"[source](https://example.org/source),[tracker]({url})",
                         f"https://tracker.example/group/project/-/{kind}.{representation}"):
                page.write_text(f"Not measured.\n\n{text}\n")
                subprocess.run(["git", "-C", str(self.fixture.work), "add", "--", "cugeo-raster"], check=True)
                self.failure("T1 cugeo-raster/docs/page.md:3", self.fixture.preflight())
        (self.fixture.work / ".gitlab/issues.json").unlink()
        subprocess.run(["git", "-C", str(self.fixture.work), "add", "-A", "--", ".gitlab"], check=True)
        self.passes(self.fixture.preflight())
        page.write_text("Not measured (#" + "12).\n")
        subprocess.run(["git", "-C", str(self.fixture.work), "add", "--", "cugeo-raster"], check=True)
        self.failure("T2 cugeo-raster/docs/page.md:1", self.fixture.preflight())

    def test_trees_reached_through_symlinks_are_checked_as_the_directories_they_reach(self) -> None:
        link = self.fixture.work / "linked-build"
        link.mkdir()
        for tree in self.fixture.build.iterdir():
            (link / tree.name).symlink_to(tree, target_is_directory=True)
        self.passes(self.fixture.tool("preflight", str(link)))
        self.fixture.write("backends/cuda/CMakeLists.txt", SDK_TREE + textwrap.dedent("""\
            add_library(cugeo_geometry_cuda_runtime_faults SHARED faults.c)
            set_target_properties(cugeo_geometry_cuda_runtime_faults PROPERTIES EXCLUDE_FROM_ALL TRUE)
            add_test(NAME preloads COMMAND fixture_client)
            set_tests_properties(preloads PROPERTIES LABELS "tier:merge"
              ENVIRONMENT "LD_PRELOAD=$<TARGET_FILE:cugeo_geometry_cuda_runtime_faults>")
            """))
        self.fixture.build_tree("ctest-cugeo-geometry-cuda")
        self.failure("CMakeFiles/cugeo_geometry_cuda_runtime_faults.dir/faults.c.o", self.fixture.tool("preflight", str(link)))


class GateSuiteRegistryTests(unittest.TestCase):
    """The suites tools/run_all_suites.sh requires are exactly the membership suites plus UNCHECKED, so a new
    gate suite cannot reach the gate without a listing or a reason."""

    def test_every_gate_suite_has_a_listing_or_a_reason(self) -> None:
        listed = subprocess.run(["bash", str(ROOT / "tools/run_all_suites.sh"), "--list-suites"], cwd="/",
                                capture_output=True, text=True, check=True).stdout.split()
        self.assertEqual(len(listed), len(set(listed)), listed)
        known = set(tables.suites()) | set(tables.UNCHECKED)
        self.assertEqual(sorted(set(listed) - known), [], "gate suites with no listing and no UNCHECKED reason")
        self.assertEqual(sorted(known - set(listed)), [], "membership suites or reasons for suites the gate never runs")


def write_transform_workflow(fixture) -> None:
    """Write passing stand-ins for the workflow tests `tables.TRANSFORM_PYTHON` selects beside InstalledTransform."""
    classes = {}
    for name in tables.TRANSFORM_PYTHON:
        module, owner, method = name.rsplit(".", 2)
        if module != "tests.test_cugeo":
            classes.setdefault((module, owner), []).append(method)
    for (module, owner), methods in classes.items():
        fixture.write(module.replace(".", "/") + ".py", f"import unittest\nclass {owner}(unittest.TestCase):\n" +
                      "".join(f"    def {method}(self): pass\n" for method in methods))


class TransformQualificationTests(unittest.TestCase):
    def test_partial_membership_checks_only_selected_tests_and_refuses_skipped_required_execution(self) -> None:
        from unittest.mock import patch
        fixture = Fixture(self, gate=False)
        fixture.write("tests/__init__.py", "")
        fixture.write("tests/test_cugeo.py", "import unittest\nclass InstalledTransform(unittest.TestCase):\n    def test_wheel_uses_selected_native_transform_capability(self): pass\n")
        write_transform_workflow(fixture)
        fixture.write("backends/cudf/CMakeLists.txt",
                      PLAIN_TREE.format(name=tables.NATIVE_TRANSFORM) + add_test("unrelated_control", TRUE) +
                      add_test(tables.NATIVE_TRANSFORM + "_memcheck", TRUE) +
                      add_test(tables.NATIVE_TRANSFORM + "_initcheck", TRUE))
        fixture.configure("ctest-cugeo-geometry-cudf")
        fixture.declare("ctest-cugeo-geometry-cudf", "unrelated_control")
        control = fixture.root / "tests/membership/negative-controls.tsv"
        control.write_text(control.read_text().replace("python-qualification\ttest_a.Checks.test_bad_input_fails",
                                                       "ctest-cugeo-geometry-cudf\tunrelated_control", 1).replace(
                          "python-qualification\ttest_a.Checks.test_bad_input_fails",
                          "ctest-cugeo-geometry-cudf\t" + tables.NATIVE_TRANSFORM + "_memcheck", 1))
        fixture.track()
        leave = [argument for name in tables.suites() if name not in ("python-api", "ctest-cugeo-geometry-cudf")
                 for argument in ("--leave-out", name)]
        with patch.dict(os.environ, {"CUGEO_CI_PROJ_PREFIX": "/installed"}):
            fixture.logs.mkdir(exist_ok=True)
            fixture.ctest("ctest-cugeo-geometry-cudf")
            projection_artifacts(fixture.build)
            checked = subprocess.run([sys.executable, str(ROOT / "tools/membership/qualification.py"), str(fixture.build),
                                      str(fixture.logs / "ctest-cugeo-geometry-cudf.identity.json")], capture_output=True, text=True)
            self.assertEqual(checked.returncode, 0, checked.stdout + checked.stderr)
            ran = fixture.tool("unittest", "python-api", str(fixture.logs))
            self.assertEqual(ran.returncode, 0, ran.stdout + ran.stderr)
            refused = fixture.check("merge", *leave)
            self.assertEqual(refused.returncode, 2, refused.stdout + refused.stderr)
            done = fixture.check("merge", "--scoped", *leave)
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            evidence = fixture.logs / "ctest-cugeo-geometry-cudf.identity.json"
            original_evidence = evidence.read_text()
            for broken in (None, "{}", '{"refusal":"native check failed"}',
                           original_evidence.replace('"sha256": "', '"sha256": "bad', 1)):
                with self.subTest(evidence=broken):
                    if broken is None:
                        evidence.unlink()
                    else:
                        evidence.write_text(broken)
                    refused = fixture.check("merge", "--scoped", *leave)
                    self.assertEqual(refused.returncode, 1, refused.stdout + refused.stderr)
            evidence.write_text(original_evidence)
            import xml.etree.ElementTree as ET
            report = fixture.logs / "ctest-cugeo-geometry-cudf.junit.xml"
            original = report.read_text()
            for selected in ET.fromstring(original).iter("testcase"):
                with self.subTest(required_native=selected.get("name")):
                    data = ET.fromstring(original)
                    case, = [case for case in data.iter("testcase") if case.get("name") == selected.get("name")]
                    case.set("status", "notrun")
                    report.write_text(ET.tostring(data, encoding="unicode"))
                    fixture.declare("ctest-cugeo-geometry-cudf", selected.get("name"))
                    refused = fixture.check("merge", "--scoped", *leave)
                    self.assertEqual(refused.returncode, 1, refused.stdout + refused.stderr)
                    self.assertIn("required test skipped", refused.stdout)
            data = ET.fromstring(original)
            case, = [case for case in data.iter("testcase") if case.get("name") == tables.NATIVE_TRANSFORM + "_memcheck"]
            case.set("status", "notrun")
            report.write_text(ET.tostring(data, encoding="unicode"))
            fixture.declare("ctest-cugeo-geometry-cudf", tables.NATIVE_TRANSFORM + "_memcheck")
            controlled = fixture.check("merge", "--scoped", *leave)
            self.assertEqual(controlled.returncode, 1, controlled.stdout + controlled.stderr)
            self.assertIn("the control skipped", controlled.stdout)
            report.write_text(original)
            fixture.declare("python-api", tables.INSTALLED_TRANSFORM)
            record = fixture.logs / "python-api.tests.tsv"
            record.write_text(record.read_text().replace("\tpass\t", "\tskip\t"))
            failed = fixture.check("merge", "--scoped", *leave)
            self.assertEqual(failed.returncode, 1, failed.stdout + failed.stderr)
            self.assertIn("required test skipped", failed.stdout)

    def test_native_transform_listing_cannot_include_unrelated_tests_or_lose_its_anchor(self) -> None:
        from dataclasses import replace
        from membership import ctest
        from unittest.mock import patch
        fixture = Fixture(self, gate=False)
        fixture.write("backends/cudf/CMakeLists.txt",
                      PLAIN_TREE.format(name=tables.NATIVE_TRANSFORM) +
                      "".join(add_test(tables.NATIVE_TRANSFORM + suffix, TRUE) for suffix in
                              ("_memcheck", "_initcheck", "_near_miss", "_memcheck_extra")) +
                      add_test("prefix_" + tables.NATIVE_TRANSFORM, TRUE))
        fixture.configure("ctest-cugeo-geometry-cudf")
        with patch.dict(os.environ, {"CUGEO_CI_PROJ_PREFIX": "/installed"}):
            suite = tables.suites()["ctest-cugeo-geometry-cudf"]
            selected = ctest.listing(fixture.root, suite, fixture.tree(suite.name),
                                     tuple(tables.ctest_selection(suite, "merge")))
            self.assertEqual({case["name"] for case in selected},
                             {tables.NATIVE_TRANSFORM + suffix for suffix in ("", "_memcheck", "_initcheck")})
            with self.assertRaises(tables.Unreadable):
                ctest.listing(fixture.root, replace(suite, required=(tables.NATIVE_TRANSFORM + "_renamed",)),
                              fixture.tree(suite.name))

    def test_required_test_skip_cannot_be_waived_or_moved_out_of_the_run_tier(self) -> None:
        from test_membership import compare
        selected = tables.INSTALLED_TRANSFORM
        for listed in ({selected: "merge"}, {selected: "nightly"}, {}):
            with self.subTest(listed=listed):
                problems = []
                compare("python-api", "unittest", listed,
                        {selected: tables.Observed("merge", False, "optional absent", False)}, "merge",
                        {("python-api", selected): "optional absent"}, problems, [], required=(selected,))
                self.assertTrue(problems, "a required Transform test must execute in this run")

    def test_required_identity_cannot_disappear_from_an_otherwise_valid_inventory(self) -> None:
        from test_membership import compare
        problems = []
        compare("python-api", "unittest", {"another.test": "merge"},
                {"another.test": tables.Observed("merge", True, "pass", True)}, "merge",
                {}, problems, [], required=(tables.INSTALLED_TRANSFORM,))
        self.assertTrue(problems)

    def test_native_identity_checks_real_artifacts_capability_digest_and_sdk(self) -> None:
        from membership.qualification import native_identity, archived_identity
        with tempfile.TemporaryDirectory() as directory:
            build = Path(directory)
            sidecar, artifacts = projection_artifacts(build)
            original = sidecar.read_text()
            checked = native_identity(build)
            self.assertEqual([record["path"] for record in checked], [str(path.resolve()) for path in artifacts])
            archive = build / "identity.json"
            archive.write_text(json.dumps({"artifacts": checked}))
            self.assertEqual(archived_identity(build, archive)["artifacts"], checked)
            for changed in (original.replace('"ON"', '"OFF"'),
                            original.replace(checked[-1]["sha256"], "0" * 64)):
                with self.subTest(identity=changed):
                    sidecar.write_text(changed)
                    with self.assertRaises(RuntimeError):
                        native_identity(build)
            sidecar.write_text(original)
            artifacts[2].unlink()
            with self.assertRaises(FileNotFoundError):
                native_identity(build)

    def test_native_guard_rejects_a_linked_foreign_engine_before_any_execution(self) -> None:
        from membership.qualification import binary_identity
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "dependency.c"
            source.write_text("int fixture_dependency(void) { return 1; }\n")
            compiler = os.environ.get("CC", "cc")
            dependency = root / "libgeos_qualification.so"
            subprocess.run([compiler, "-shared", "-fPIC", str(source), "-o", str(dependency)], check=True)
            source.write_text("extern int fixture_dependency(void); int fixture_call(void) { return fixture_dependency(); }\n")
            library = root / "libfixture.so"
            subprocess.run([compiler, "-shared", "-fPIC", str(source), "-L" + str(root),
                            "-lgeos_qualification", "-Wl,-rpath," + str(root), "-o", str(library)], check=True)
            with self.assertRaisesRegex(RuntimeError, "invalid native closure"):
                binary_identity(library)

    def test_file_arguments_preserve_imported_test_classes_as_unittest_loads_them(self) -> None:
        fixture = Fixture(self, gate=False)
        fixture.write("tests/__init__.py", "")
        fixture.write("helpers.py", "import unittest\nclass Imported(unittest.TestCase):\n    def test_external(self): pass\n")
        fixture.write("tests/test_cugeo.py", "from helpers import Imported\n")
        done = fixture.tool("unittest", "python-api", str(fixture.logs))
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        observed, _ = unittests.unittest_record(fixture.root, fixture.logs / "python-api.tests.tsv")
        self.assertIn("helpers.Imported.test_external", observed)
        self.assertEqual(sources.unittest_tests(fixture.root, tables.suites()["python-api"]),
                         {test: seen.tier for test, seen in observed.items()})

    def test_dotted_listing_rejects_misnamed_repeated_and_missing_required_tests(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "checks.py").write_text("import unittest\nclass Checks(unittest.TestCase):\n    def test_selected(self): pass\n    def test_unrelated(self): pass\n")
            selected = "checks.Checks.test_selected"
            suite = tables.Suite("selected", "unittest", (selected,), required=(selected,))
            self.assertEqual(sources.unittest_tests(root, suite), {selected: "merge"})
            from dataclasses import replace
            for broken in (replace(suite, argv=(selected + "_renamed",)),
                           replace(suite, argv=("checks", selected)),
                           replace(suite, required=(selected + "_renamed",))):
                with self.subTest(broken=broken), self.assertRaises(tables.Unreadable):
                    sources.unittest_tests(root, broken)

    def test_native_guard_rejects_reference_symbols_without_executing_them(self) -> None:
        from membership.qualification import binary_identity
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "sentinel.cpp"
            library = root / "libsentinel.so"
            for definition in ('extern "C" int GEOSQualificationSentinel() { return 0; }',
                               'namespace cugeo_geometry_execution::postgis::client { int sentinel() { return 0; } }',
                               'namespace tokio_postgres { int sentinel() { return 0; } }'):
                with self.subTest(definition=definition):
                    source.write_text(definition + "\n")
                    subprocess.run([os.environ.get("CXX", "c++"), "-shared", "-fPIC", str(source), "-o", str(library)], check=True)
                    with self.assertRaisesRegex(RuntimeError, "reference-engine symbols"):
                        binary_identity(library)
            subprocess.run(["strip", "--strip-all", str(library)], check=True)
            with self.assertRaisesRegex(RuntimeError, "cannot inspect defined symbols"):
                binary_identity(library)

    def test_reference_guard_rejects_imports_and_execution_before_they_happen(self) -> None:
        for statement in ("import shapely", "import reference", "import pyproj",
                          "sys.modules['shapely'] = object(); guard()",
                          "subprocess.run(['/absent/psql'])", "os.system('psql --version')",
                          "subprocess.run(['bash', '-c', 'geosop --help'])"):
            with self.subTest(statement=statement):
                done = subprocess.run([sys.executable, "-c",
                    f"import sys, os, subprocess; sys.path.insert(0, {str(ROOT / 'tools')!r}); "
                    "from membership.qualification import guard; guard(); " + statement],
                    capture_output=True, text=True)
                self.assertNotEqual(done.returncode, 0, done.stdout + done.stderr)
                self.assertIn("Transform qualification", done.stderr)

    def test_on_registry_selects_the_transform_tests_without_changing_off_registry(self) -> None:
        from unittest.mock import patch
        with patch.dict(os.environ, {"CUGEO_CI_PROJ_PREFIX": ""}):
            standard = tables.suites()
            self.assertIn("tests/test_cugeo.py", standard["python-api"].argv)
            self.assertEqual(standard["ctest-cugeo-geometry-cudf"].select, ())
        with patch.dict(os.environ, {"CUGEO_CI_PROJ_PREFIX": "/installed"}):
            selected = tables.suites()
            self.assertEqual(set(selected), set(standard))
            self.assertEqual(selected["python-api"].argv, tables.TRANSFORM_PYTHON)
            self.assertEqual(selected["python-api"].required, tables.TRANSFORM_PYTHON)
            self.assertIn(tables.INSTALLED_TRANSFORM, tables.TRANSFORM_PYTHON)
            self.assertIn("tests/test_taxi_projected_public.py", standard["python-workflows"].argv)
            with self.assertRaises(tables.Unreadable):
                tables.ctest_selection(selected["ctest-cugeo-geometry-cudf"], "merge", ".*")


class DeclaredSkipsTests(unittest.TestCase):
    def test_the_repositorys_declared_skips_are_readable_and_none_names_a_whole_device_suite(self) -> None:
        skips = tables.read_skips(ROOT)
        self.assertTrue(skips)
        registry = tables.suites()
        self.assertEqual([suite for suite, _ in skips if registry[suite].whole_device], [])


class CargoRecordTests(unittest.TestCase):
    """`records.cargo_record` on gate-format logs: a test ID, `<package dir>/<kind>/<target>::<test>`, has one
    result line; one test name in separate test binaries is not a duplicate."""

    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        self.package = self.root / "crates/fixture"

    def record(self, *binaries: tuple[str, tuple[str, ...]]) -> dict[str, tables.Observed]:
        """The record of a log of test binaries, each (target name, result lines of its `Running` section)."""
        text = ""
        for target, results in binaries:
            text += cargo_log([(self.package, "lib", target, {})]).removesuffix("\ntest result: ok.\n")
            text += "".join(f"test {line}\n" for line in results) + "\ntest result: ok.\n"
        path = self.root / "cargo-test.log"
        path.write_text(text)
        return records.cargo_record(self.root, path)

    def test_a_test_with_two_result_lines_in_one_log_is_refused_naming_the_log_and_the_test_id(self) -> None:
        for first, second in (("ignored", "ok"), ("FAILED", "ok"), ("ok", "ignored"), ("ok", "ok")):
            with self.subTest(f"{first}, then {second}"):
                with self.assertRaises(tables.Unreadable) as raised:
                    self.record(("fixture", (f"tests::runs ... {first}", f"tests::runs ... {second}")))
                self.assertIn(str(self.root / "cargo-test.log"), str(raised.exception))
                self.assertIn(f"{LIB}::tests::runs", str(raised.exception))

    def test_a_test_with_a_result_line_in_each_of_two_runs_of_one_binary_is_refused(self) -> None:
        with self.assertRaises(tables.Unreadable) as raised:
            self.record(("fixture", ("tests::runs ... ok",)), ("fixture", ("tests::runs ... ok",)))
        self.assertIn(f"{LIB}::tests::runs", str(raised.exception))

    def test_one_test_name_in_two_test_binaries_is_recorded_once_per_binary(self) -> None:
        observed = self.record(("fixture", ("tests::runs ... ok",)), ("other", ("tests::runs ... ignored",)))
        self.assertEqual(observed, {f"{LIB}::tests::runs": tables.Observed("merge", True, "ok", True),
                                    "crates/fixture/lib/other::tests::runs":
                                        tables.Observed("merge", False, "ignored", False)})


class UnittestRunnerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fixture = Fixture(self, gate=False)

    def run_suite(self) -> tuple[subprocess.CompletedProcess, list[list[str]]]:
        done = self.fixture.tool("unittest", "python-qualification", str(self.fixture.logs))
        rows = (self.fixture.logs / "python-qualification.tests.tsv").read_text().splitlines()
        return done, rows

    def test_transform_scope_runs_only_its_required_test_and_rejects_missing_or_skipped(self) -> None:
        selected = tables.INSTALLED_TRANSFORM
        source = "import unittest\nclass InstalledTransform(unittest.TestCase):\n    def test_wheel_uses_selected_native_transform_capability(self):\n        pass\nclass Unrelated(unittest.TestCase):\n    def test_reference(self):\n        import shapely\n"
        environment = dict(os.environ, CUGEO_CI_PROJ_PREFIX="/installed")
        for body, succeeds in ((source, True), (source.replace("        pass", "        self.skipTest('absent device')"), False),
                               (source.replace("test_wheel_uses_selected_native_transform_capability", "test_renamed"), False)):
            with self.subTest(succeeds=succeeds, body=body):
                self.fixture.write("tests/__init__.py", "")
                write_transform_workflow(self.fixture)
                self.fixture.write("tests/test_cugeo.py", body)
                done = subprocess.run([sys.executable, str(TOOL), "--root", str(self.fixture.root),
                                       "unittest", "python-api", str(self.fixture.logs)],
                                      env=environment, capture_output=True, text=True)
                self.assertEqual(done.returncode == 0, succeeds, done.stdout + done.stderr)
                if succeeds:
                    record = (self.fixture.logs / "python-api.tests.tsv").read_text()
                    self.assertIn(selected + "\tmerge\tpass", record)
                    self.assertNotIn("Unrelated", record)

    def test_selected_runner_refuses_reference_import_and_exec_before_they_run(self) -> None:
        detector = json.loads((ROOT / "tests/fixtures/qualification/refusal.json").read_text())
        tool = self.fixture.work / detector["executable"]
        marker = self.fixture.work / "reference-ran"
        tool.write_text(f"#!/bin/sh\ntouch {marker}\n")
        tool.chmod(0o755)
        self.fixture.write("reference.py", f"from pathlib import Path\nPath({str(marker)!r}).touch()\n")
        self.fixture.write("tests/__init__.py", "")
        write_transform_workflow(self.fixture)
        for statement in ("import reference", f"import subprocess; subprocess.run([{str(tool)!r}], check=True)"):
            with self.subTest(statement=statement):
                self.fixture.write("tests/test_cugeo.py", "import unittest\nclass InstalledTransform(unittest.TestCase):\n"
                                   "    def test_wheel_uses_selected_native_transform_capability(self):\n"
                                   f"        {statement}\n")
                done = subprocess.run([sys.executable, str(TOOL), "--root", str(self.fixture.root),
                                       "unittest", "python-api", str(self.fixture.logs)],
                                      env=dict(os.environ, CUGEO_CI_PROJ_PREFIX="/installed"), capture_output=True, text=True)
                self.assertFalse(marker.exists(), done.stdout + done.stderr)
                self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
                self.assertIn("Transform qualification", done.stdout + done.stderr)
                refused = "import reference" if statement == "import reference" else f"execution {tool.name}"
                self.assertIn(f"reference {refused}", done.stdout + done.stderr)

    def test_the_runner_exits_as_unittest_does_and_records_each_outcome(self) -> None:
        self.fixture.write("tests/qualification/test_a.py",
                           UNIT.replace("self.assertTrue(True)", "self.assertTrue(False)"))
        done, lines = self.run_suite()
        self.assertEqual(done.returncode, 1)
        self.assertEqual(lines[:2], [f"# root: {self.fixture.root.resolve()}", "test\ttier\toutcome\tdetail\tfile\tseconds\texempt"])
        self.assertEqual([row.split("\t")[:3] for row in lines[2:]],
                         [["test_a.Checks.test_bad_input_fails", "merge", "fail"],
                          ["test_a.Checks.test_may_skip", "merge", "skip"],
                          ["test_a.Checks.test_other", "merge", "pass"]])

    def assert_fails_to_load(self, expected: str) -> None:
        """The test module test_a fails to import under plain `python -m unittest`, with `expected` in its error,
        and under the tool's runner, which records it as an error."""
        plain = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests/qualification"],
                               cwd=self.fixture.root, capture_output=True, text=True, timeout=300)
        self.assertNotEqual(plain.returncode, 0, plain.stdout + plain.stderr)
        self.assertIn(expected, plain.stderr)
        done, lines = self.run_suite()
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertEqual([row.split("\t")[:3] for row in lines[2:]],
                         [["unittest.loader._FailedTest.test_a", "merge", "error"]])

    def tools_copy(self) -> Path:
        """A copy of tools/ in the fixture's work directory, which the fixture runs as its tool."""
        tools = self.fixture.work / "tools"
        shutil.copytree(ROOT / "tools", tools, ignore=shutil.ignore_patterns("__pycache__"))
        self.fixture.tool_path = tools / "test_membership.py"
        return tools

    def test_a_module_that_imports_a_tool_without_its_path_fails_to_load_as_under_python_m_unittest(self) -> None:
        self.fixture.write("tests/qualification/test_a.py", "import oracle_manifest\n" + UNIT)
        self.assert_fails_to_load("No module named 'oracle_manifest'")

    def test_a_module_that_imports_what_only_the_runner_imported_fails_to_load_as_under_python_m_unittest(self) -> None:
        """What the runner imported from tools/ (tiers, native, membership), also through `__main__`, is
        not visible to the tests: a test module that imports it without inserting tools/ fails to load."""
        for statement, expected in (("import tiers", "No module named 'tiers'"),
                                    ("import native", "No module named 'native'"),
                                    ("from native import native_suite", "No module named 'native'"),
                                    ("import membership", "No module named 'membership'"),
                                    ("from membership import tables", "No module named 'membership'"),
                                    ("from __main__ import tiers", "cannot import name 'tiers' from '__main__'"),
                                    ("import __main__\n__main__.tiers", "has no attribute 'tiers'")):
            with self.subTest(statement):
                self.fixture.write("tests/qualification/test_a.py", statement + "\n" + UNIT)
                self.assert_fails_to_load(expected)

    def test_a_tools_module_that_is_a_symlink_out_of_tools_fails_to_load_as_under_python_m_unittest(self) -> None:
        tools = self.tools_copy()
        shared = self.fixture.work / "shared"
        shared.mkdir()
        (tools / "tiers.py").replace(shared / "tiers.py")
        (tools / "tiers.py").symlink_to(shared / "tiers.py")
        self.fixture.write("tests/qualification/test_a.py", "import tiers\n" + UNIT)
        self.assert_fails_to_load("No module named 'tiers'")

    def test_a_tools_package_without_an_init_file_fails_to_load_as_under_python_m_unittest(self) -> None:
        tools = self.tools_copy()
        (tools / "membership/__init__.py").unlink()
        self.fixture.write("tests/qualification/test_a.py", "from membership import tables\n" + UNIT)
        self.assert_fails_to_load("No module named 'membership'")

    def test_from_tools_reads_the_file_the_path_entries_and_the_symlinks_of_a_module(self) -> None:
        work = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, work)
        tools, elsewhere = work / "tools", work / "elsewhere"
        tools.mkdir()
        elsewhere.mkdir()
        (tools / "inside.py").write_text("")
        (elsewhere / "outside.py").write_text("")
        (tools / "out.py").symlink_to(elsewhere / "outside.py")
        (elsewhere / "in.py").symlink_to(tools / "inside.py")

        def module(file: Path | None = None, path: tuple[Path, ...] | None = None) -> types.ModuleType:
            made = types.ModuleType("fixture")
            if file is not None:
                made.__file__ = str(file)
            if path is not None:
                made.__path__ = [str(entry) for entry in path]
            return made

        for label, made, expected in (
                ("a file in tools", module(tools / "inside.py"), True),
                ("a symlink in tools to a file elsewhere", module(tools / "out.py"), True),
                ("a symlink elsewhere to a file in tools", module(elsewhere / "in.py"), True),
                ("a file elsewhere", module(elsewhere / "outside.py"), False),
                ("a package with only a path entry in tools", module(path=(tools,)), True),
                ("a package with a path entry in tools after one elsewhere", module(path=(elsewhere, tools)), True),
                ("a package with path entries elsewhere", module(path=(elsewhere,)), False),
                ("a module with neither file nor path", module(), False)):
            with self.subTest(label):
                self.assertEqual(unittests.from_tools(made, {tools}), expected)

    def test_a_module_that_imports_from_main_what_python_m_unittest_gives_it_loads_as_under_it(self) -> None:
        """`__main__` holds unittest's entry point and metadata, as under `python -m unittest`, and none of the
        tools the runner imported."""
        head = ("import __main__\nfrom __main__ import main\n"
                "assert callable(main) and not hasattr(__main__, 'tiers')\n"
                "assert __main__.__package__ == 'unittest' and __main__.__spec__.name == 'unittest.__main__'\n"
                "assert __main__.sys is __import__('sys') and __main__.__unittest\n")
        self.fixture.write("tests/qualification/test_a.py", head + UNIT)
        plain = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests/qualification"],
                               cwd=self.fixture.root, capture_output=True, text=True, timeout=300)
        self.assertEqual(plain.returncode, 0, plain.stdout + plain.stderr)
        done, _ = self.run_suite()
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    def test_a_module_that_puts_tools_on_its_path_imports_what_the_runner_imported(self) -> None:
        """Isolating the runner's modules leaves a test able to import them the way a contributor's test does:
        from tools/ on its own path, and to import `__main__`, which holds none of them."""
        head = (f"import sys\nsys.path.insert(0, {str(ROOT / 'tools')!r})\n"
                "import __main__\nassert not hasattr(__main__, 'tiers')\n"
                "import tiers\nfrom membership import tables\nfrom native import native_suite\n")
        self.fixture.write("tests/qualification/test_a.py", head + UNIT)
        done, _ = self.run_suite()
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)


def doubled(registry: dict[str, tables.Suite], root: Path = ROOT) -> dict[str, list[str]]:
    """The tests that more than one unittest suite of `registry` lists, by test ID, with those suites."""
    listed: dict[str, list[str]] = {}
    for name, suite in registry.items():
        if suite.kind == "unittest":
            for test in sources.unittest_tests(root, suite):
                listed.setdefault(test, []).append(name)
    return {test: names for test, names in listed.items() if len(names) > 1}


class DocumentationSuiteTests(unittest.TestCase):
    """python-documentation holds the tests under tests/documentation, and python-qualification the rest of its
    directory: a gate that runs both runs each test once, and a test in neither fails membership."""

    def test_no_unittest_suite_of_this_checkout_lists_a_test_another_lists(self) -> None:
        self.assertEqual(doubled(tables.suites()), {})

    def test_a_suite_over_another_suites_directory_lists_its_tests_twice(self) -> None:
        own = sources.unittest_tests(ROOT, tables.suites()["python-documentation"])
        self.assertTrue(own)
        copy = tables.Suite("copy", "unittest", ("discover", "-s", "tests/documentation"))
        found = doubled({**tables.suites(), "copy": copy})
        self.assertEqual(set(found), set(own))
        self.assertEqual(set(map(tuple, found.values())), {("python-documentation", "copy")})

    def test_the_documentation_suite_runs_every_module_of_its_directory(self) -> None:
        modules, _ = sources.suite_modules(ROOT, tables.suites()["python-documentation"])
        held = sorted(path.relative_to(ROOT).as_posix() for _, path in modules)
        self.assertTrue(held)
        self.assertEqual(held, sorted(path.relative_to(ROOT).as_posix()
                                      for path in (ROOT / "tests/documentation").glob("test*.py")))

    def test_a_test_outside_both_directories_fails_membership_and_inside_one_passes(self) -> None:
        fixture = Fixture(self, gate=False)
        fixture.write("tests/elsewhere/test_orphan.py", UNIT)
        fixture.track()
        done = fixture.tool("list")
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertIn("tests/elsewhere/test_orphan.py: runs in no gate suite and is not in unrun.tsv", done.stdout)
        (fixture.root / "tests/elsewhere/test_orphan.py").rename(fixture.root / "tests/documentation/test_orphan.py")
        fixture.track()
        done = fixture.tool("list")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    def test_a_test_of_the_documentation_directory_runs_in_that_suite_alone(self) -> None:
        fixture = Fixture(self, gate=False)
        registry = tables.suites()
        listed = {name: set(sources.unittest_tests(fixture.root, registry[name]))
                  for name in ("python-qualification", "python-documentation")}
        self.assertIn("test_docs.Api.test_round_trip", listed["python-documentation"])
        self.assertEqual(listed["python-qualification"] & listed["python-documentation"], set())


if __name__ == "__main__":
    unittest.main()
