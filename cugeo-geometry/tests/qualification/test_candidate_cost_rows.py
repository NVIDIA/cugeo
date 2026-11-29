# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""tools/candidate_cost_rows.py: ingest's Parquet table of recorded logs
of cugeo_geometry_cuda_candidate_cost_rows (its smoke's stdout; the ctest JUnit
reports of a remote smoke, of the smoke beside a test that prints a FAIL
diagnostic and passes, and of a smoke retried by `ctest --repeat
until-pass:2`), and the logs it refuses; the package source hash ingest
compares each run's source_sha256 with (the commit's own
cmake/SourceIdentity.cmake run on its package extracted from git), against
a real configure of the same files; and the build rule check over rows
whose medians are set by hand, over the tracked rows at the declared alpha,
and at a sixteenth of it and sixteen times it, and each device's known-miss
bound against its tracked score."""

import contextlib
import io
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import candidate_cost_rows as model


RECORDED_SMOKE = Path(__file__).with_name("candidate_cost_rows_smoke.log")
# The recorded logs carry a draw run key, which ingest refuses as unknown, and
# neither the copy_bandwidth_bytes_per_second nor the allocators run key, which
# it requires of every run: carried() writes copies that replace each run's
# draw key with the bandwidth key, at a value no device measured, and
# allocators=none, the configuration they ran under, and the tests read those.
COPY_BANDWIDTH = 123456789012
_CARRIED = tempfile.TemporaryDirectory(prefix="cost-rows-logs-")


def carried(recorded: Path) -> Path:
    text = recorded.read_text()
    line = f"COST_RUN copy_bandwidth_bytes_per_second={COPY_BANDWIDTH}"
    out = re.sub(r"^COST_RUN draw=0$", f"{line}\nCOST_RUN allocators=none", text, flags=re.M)
    if line in text or out.count(line) != text.count("COST_RUN draw=") or line not in out:
        raise RuntimeError(f"{recorded.name}: not one draw key line per run")
    path = Path(_CARRIED.name) / recorded.name
    path.write_text(out)
    return path


SMOKE = carried(RECORDED_SMOKE)
BOUND_JUNIT = carried(Path(__file__).with_name("candidate_cost_rows_smoke_bound.junit.xml"))
REPEAT_JUNIT = carried(Path(__file__).with_name("candidate_cost_rows_smoke_repeat.junit.xml"))
BOUND_CASE = '<testcase name="index_candidate_cost_rows_bound"'
SMOKE_CASE = '<testcase name="index_candidate_cost_rows_smoke"'
BOUND_FAIL = "FAIL: F4/n512/q512/self holds"
JUNIT = carried(Path(__file__).with_name("candidate_cost_rows_smoke.junit.xml"))
COMMIT = "0123456789abcdef0123456789abcdef01234567"
JUNIT_COMMIT = "89abcdef0123456789abcdef0123456789abcdef"
IDENTITY_CMAKE = ROOT / "backends/cuda/cmake/Identity.cmake"
SOURCE_IDENTITY_CMAKE = ROOT / "backends/cuda/cmake/SourceIdentity.cmake"


def recorded_source(path: Path) -> str:
    return re.search(r"COST_RUN source_sha256=([0-9a-f]{64})", path.read_text()).group(1)


# The source hash of the package at each test commit: the recorded logs' own.
RUN_SOURCES = {COMMIT: recorded_source(SMOKE), JUNIT_COMMIT: recorded_source(JUNIT)}


GIT_ENV = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.invalid",
               GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@example.invalid")


def commit_all(root: Path, message: str, add: bool = True) -> str:
    """Commits the working tree, or with `add` false the index as staged."""
    for command in [["add", "-A"]] * add + [["commit", "-q", "--allow-empty", "-m", message]]:
        subprocess.run(["git", "-C", str(root), *command], check=True, env=GIT_ENV)
    return subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], check=True,
                          capture_output=True, text=True).stdout.strip()


CONFIGURE = """cmake_minimum_required(VERSION 3.28)
project(source_identity_fixture NONE)
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/SourceIdentity.cmake")
cugeo_geometry_cuda_source_identity("${CMAKE_CURRENT_SOURCE_DIR}" CUGEO_GEOMETRY_CUDA_SOURCE_SHA256 _sources
  _native_inputs)
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/kernel_source_sha256" "${CUGEO_GEOMETRY_CUDA_SOURCE_SHA256}")
"""


def configure_source_sha256(package: Path, build: Path) -> str:
    """kernel_source_sha256 of a real configure of `package`, whose
    CMakeLists.txt (CONFIGURE) calls cmake/SourceIdentity.cmake as
    Identity.cmake does."""
    cmake = shutil.which("cmake")
    assert cmake, "the gate host provides CMake"
    shutil.rmtree(build, ignore_errors=True)
    subprocess.run([cmake, "-S", str(package), "-B", str(build)], capture_output=True, check=True)
    return (build / "kernel_source_sha256").read_text()


class SourceHashTests(unittest.TestCase):
    """package_source_sha256 (the commit's own cmake/SourceIdentity.cmake
    run on its package extracted from git) against a real configure of the
    same files, over a package `pkg/` inside a temporary repository. The
    names with backslashes, `..` and balanced brackets are ones CMake hashes
    and configures, so ingest must not refuse them."""

    HASHED = ("src/index/a.cu", "src/.hidden.h", "src/with\\slash.cu", "src/p\\..\\q.cu",
              "src/a\\..\\..", "src/a[b].cu", "src/a\\z.cu", "src/a0.cu",
              "include/cugeo/geometry/cuda/api.h", "contracts/k.json", "cmake/c.cmake", "identity.cpp.in",
              "contract.json")

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name) / "repo"
        self.build = Path(self.directory.name) / "build"
        self.package = self.root / "pkg"
        for path in (*self.HASHED, "tests/t.cpp", "README.md", "../other/o.cu"):
            (self.package / path).parent.mkdir(parents=True, exist_ok=True)
            (self.package / path).write_bytes(f"// {path}\r\nno final newline".encode())
        os.chmod(self.package / "cmake/c.cmake", 0o755)
        (self.package / "CMakeLists.txt").write_text(CONFIGURE)
        shutil.copyfile(SOURCE_IDENTITY_CMAKE, self.package / "cmake/SourceIdentity.cmake")
        subprocess.run(["git", "-C", str(self.root), "init", "-q"], check=True)
        self.commit = commit_all(self.root, "package")
        self.out = Path(self.directory.name) / "rows.parquet"

    def tearDown(self):
        self.directory.cleanup()

    def hash(self, commit=None):
        return model.package_source_sha256(self.package, commit or self.commit)

    def configured(self):
        return configure_source_sha256(self.package, self.build)

    def test_the_hash_at_a_commit_is_a_configures_over_its_files(self):
        self.assertEqual(self.hash(), self.configured())

    def test_the_hash_of_the_real_package_at_head_is_its_source_identity(self):
        head = subprocess.run(["git", "-C", str(model.SDK), "rev-parse", "HEAD"], check=True,
                              capture_output=True, text=True).stdout.strip()
        tree = Path(self.directory.name) / "head"
        tree.mkdir()
        archive = subprocess.run(["git", "-C", str(model.SDK), "archive", head, "."],
                                 check=True, capture_output=True).stdout
        subprocess.run(["tar", "-x", "-C", str(tree)], input=archive, check=True)
        cmake = shutil.which("cmake")
        assert cmake, "the gate host provides CMake"
        shown = subprocess.run([cmake, f"-DSOURCE_ROOT={tree}", "-P",
                                str(tree / "cmake/SourceIdentity.cmake")],
                               capture_output=True, text=True, check=True)
        self.assertEqual(f"SOURCE={model.package_source_sha256(model.SDK, head)}\n", shown.stderr)

    def test_identity_cmake_writes_the_source_hash_only_through_source_identity(self):
        writes = [line for line in IDENTITY_CMAKE.read_text().splitlines()
                  if re.search(r"(?<!\$\{)\bCUGEO_GEOMETRY_CUDA_SOURCE_SHA256\b", line)]
        self.assertEqual(len(writes), 1, writes)
        self.assertTrue(writes[0].startswith("cugeo_geometry_cuda_source_identity("), writes)

    def test_a_dirty_tree_configures_a_hash_its_commit_does_not_give(self):
        (self.package / "src/index/a.cu").write_text("// uncommitted\n")
        self.assertNotEqual(self.configured(), self.hash())

    def test_a_change_in_the_hashed_set_changes_the_hash(self):
        for path in (*self.HASHED, "CMakeLists.txt", "cmake/SourceIdentity.cmake"):
            before = self.hash(commit_all(self.root, f"before {path}"))
            with (self.package / path).open("a") as file:
                file.write("\n")
            self.assertNotEqual(self.hash(commit_all(self.root, path)), before, path)
        before = self.hash(commit_all(self.root, "before adding"))
        (self.package / "src/new.cu").write_text("")
        self.assertNotEqual(self.hash(commit_all(self.root, "added")), before)

    def test_a_change_outside_the_hashed_set_keeps_the_hash(self):
        for path in ("tests/t.cpp", "README.md", "../other/o.cu"):
            with (self.package / path).open("a") as file:
                file.write(" ")
            self.assertEqual(self.hash(commit_all(self.root, path)), self.hash(), path)

    def refused(self, commit, code):
        with self.assertRaises(model.IngestError) as raised:
            self.hash(commit)
        self.assertEqual(raised.exception.code, code, commit)
        return str(raised.exception)

    def test_a_symlink_submodule_or_unknown_commit_is_unreadable(self):
        """A link outside the hashed set too: Python no longer knows the set."""
        linked = []
        for link in ("src/link.cu", "tests/link"):
            (self.package / link).symlink_to(Path("..") / "README.md")
            linked.append(commit_all(self.root, link))
            (self.package / link).unlink()
        commit_all(self.root, "unlinked")
        subprocess.run(["git", "-C", str(self.root), "update-index", "--add", "--cacheinfo",
                        f"160000,{self.commit},pkg/src/module"], check=True)
        submodule = commit_all(self.root, "submodule", add=False)
        self.assertIn("160000 commit", subprocess.run(
            ["git", "-C", str(self.root), "ls-tree", "-r", submodule, "pkg/src/module"], check=True,
            capture_output=True, text=True).stdout)
        for commit in (*linked, submodule, "f" * 40):
            self.refused(commit, "source-unreadable")

    def test_a_blob_git_lacks_or_a_path_that_is_not_utf8_is_unreadable(self):
        blob = subprocess.run(["git", "-C", str(self.root), "rev-parse", f"{self.commit}:pkg/cmake/c.cmake"],
                              check=True, capture_output=True, text=True).stdout.strip()
        (self.root / ".git/objects" / blob[:2] / blob[2:]).unlink()
        self.assertIn(f"{blob} missing", self.refused(self.commit, "source-unreadable"))
        (self.package / "cmake/c.cmake").write_text("// restored\n")
        (self.package / "src" / os.fsdecode(b"\xff.cu")).write_text("")
        self.refused(commit_all(self.root, "not utf-8"), "source-unreadable")

    def test_a_commit_without_source_identity_is_unreadable(self):
        (self.package / "cmake/SourceIdentity.cmake").unlink()
        commit = commit_all(self.root, "no source identity")
        self.assertIn(commit, self.refused(commit, "source-unreadable"))

    def test_without_cmake_the_hash_is_refused(self):
        with mock.patch.object(model.shutil, "which", return_value=None):
            self.refused(self.commit, "cmake-unavailable")

    def fake_cmake(self, text: bytes, mode: int = 0o755) -> str:
        path = Path(self.directory.name) / "fake-cmake"
        path.write_bytes(text)
        path.chmod(mode)
        return str(path)

    def test_a_cmake_that_cannot_launch_is_unavailable(self):
        for text, mode in ((b"#!/nonexistent/interpreter\n", 0o755), (b"#!/bin/sh\n", 0o644)):
            with mock.patch.object(model.shutil, "which", return_value=self.fake_cmake(text, mode)):
                self.refused(self.commit, "cmake-unavailable")

    def test_output_that_is_not_ascii_is_refused(self):
        for line in (b"SOURCE=\xff\\n", b"SOURCE=" + "\u0660".encode() * 64 + b"\\n",
                     b"SOURCE=" + b"g" * 64 + b"\\n"):
            fake = self.fake_cmake(b"#!/bin/sh\nprintf '" + line + b"' >&2\n")
            with mock.patch.object(model.shutil, "which", return_value=fake):
                self.assertIn("exited 0", self.refused(self.commit, "source-identity-failed"))

    def test_a_failing_or_unrecognized_source_identity_is_refused(self):
        script = self.package / "cmake/SourceIdentity.cmake"
        original = script.read_text()
        for name, text in (("error", 'message(FATAL_ERROR "no")\n'),
                           ("missing file", ""),
                           ("short hash", 'message(NOTICE "SOURCE=abc")\n'),
                           ("second line", original + 'message(NOTICE "more")\n'),
                           ("stdout", original + 'message(STATUS "more")\n')):
            script.write_text(text)
            if name == "missing file":
                script.write_text(original)
                (self.package / "identity.cpp.in").unlink()
            commit = commit_all(self.root, name)
            self.refused(commit, "source-identity-failed")
            (self.package / "identity.cpp.in").write_text("")

    def test_a_cmake_run_past_its_deadline_is_refused(self):
        real = subprocess.run

        def slow(command, **kwargs):
            if command[0] != shutil.which("cmake"):
                return real(command, **kwargs)
            self.assertEqual(kwargs.get("timeout"), model.SOURCE_IDENTITY_TIMEOUT)
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])

        with mock.patch.object(model.subprocess, "run", side_effect=slow):
            self.refused(self.commit, "source-identity-failed")

    def test_a_hash_from_a_failed_cmake_run_is_refused(self):
        real = subprocess.run

        def failed(command, **kwargs):
            if command[0] != shutil.which("cmake"):
                return real(command, **kwargs)
            return subprocess.CompletedProcess(command, 1, b"", f"SOURCE={'0' * 64}\n".encode())

        with mock.patch.object(model.subprocess, "run", side_effect=failed):
            self.refused(self.commit, "source-identity-failed")

    def test_a_name_cmake_cannot_list_fails_both_configure_and_ingest(self):
        (self.package / "src/a[b.cu").write_text("")
        commit = commit_all(self.root, "unbalanced")
        with self.assertRaises(subprocess.CalledProcessError):
            self.configured()
        self.refused(commit, "source-identity-failed")

    def smoke(self, source):
        path = Path(self.directory.name) / f"smoke-{source[:8]}.log"
        path.write_text(SMOKE.read_text().replace(RUN_SOURCES[COMMIT], source))
        return path

    def test_ingest_takes_a_run_under_its_commit_and_refuses_it_under_another(self):
        log = self.smoke(self.configured())
        (self.package / "src/index/a.cu").write_text("// changed\n")
        later = commit_all(self.root, "changed")
        with self.assertRaises(model.IngestError) as raised:
            model.ingest([log], later, "exclusive", self.out, self.package, log=list)
        error = raised.exception
        self.assertEqual((error.code, error.recorded, error.expected),
                         ("source-mismatch", self.hash(), self.hash(later)))
        self.assertNotEqual(error.recorded, error.expected)
        self.assertIn(error.recorded, str(error))
        self.assertIn(error.expected, str(error))
        self.assertFalse(self.out.exists())
        rows = sum(line.startswith("COST_ROW,") for line in SMOKE.read_text().splitlines())
        self.assertEqual(model.ingest([log], self.commit, "exclusive", self.out, self.package,
                                      log=list), rows)
        self.assertEqual(set(pq.read_table(self.out).column("commit").to_pylist()), {self.commit})

    def test_ingest_refuses_a_run_built_from_a_dirty_tree(self):
        (self.package / "src/index/a.cu").write_text("// uncommitted\n")
        with self.assertRaises(model.IngestError) as raised:
            model.ingest([self.smoke(self.configured())], self.commit, "exclusive", self.out,
                         self.package, log=list)
        self.assertEqual(raised.exception.code, "source-mismatch")
        self.assertFalse(self.out.exists())


class IngestTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.out = self.root / "rows.parquet"
        self.lines = SMOKE.read_text().splitlines()
        sources = mock.patch.object(model, "package_source_sha256",
                                    side_effect=lambda sdk, commit: RUN_SOURCES[commit])
        sources.start()
        self.addCleanup(sources.stop)

    def tearDown(self):
        self.directory.cleanup()

    def log(self, lines):
        path = self.root / f"log{len(list(self.root.glob('log*')))}.txt"
        path.write_text("\n".join(lines) + "\n")
        return path

    def refuse(self, lines, code="log"):
        with self.assertRaises(model.IngestError) as raised:
            model.ingest([self.log(lines)], COMMIT, "exclusive", self.out)
        self.assertEqual(raised.exception.code, code)
        self.assertFalse(self.out.exists())

    def test_a_run_logs_its_row_count(self):
        logged = []
        added = model.ingest([self.log(self.lines)], COMMIT, "exclusive", self.out,
                             log=logged.append)
        self.assertEqual(added, sum(line.startswith("COST_ROW,") for line in self.lines))
        self.assertEqual([line.split(": ", 1)[1] for line in logged], [f"run 1: {added} rows"])

    def test_a_line_the_instrument_does_not_print_is_ignored_or_refused(self):
        """A COST_SKIP line belongs to no run and is ignored like any other
        line; a COST_DONE before the rows ends the run early."""
        rows = sum(line.startswith("COST_ROW,") for line in self.lines)
        self.assertEqual(len(model.read_log(self.log(
            self.lines[:-1] + ["COST_SKIP F9/n1/q1/self k_hat=3.2e+07", self.lines[-1]]),
            log=list)), rows)
        at = next(i for i, line in enumerate(self.lines) if line.startswith("COST_ROW,"))
        self.refuse(self.lines[:at] + [self.lines[-1]] + self.lines[at:-1])

    def test_a_later_run_or_log_under_other_sources_is_refused(self):
        good = RUN_SOURCES[COMMIT]
        bad = good[:-1] + ("0" if good[-1] != "0" else "1")
        other = [line.replace(good, bad).replace("COST_RUN device_name=", "COST_RUN device_name=B ")
                 for line in self.lines]
        self.assertIn(f"COST_RUN source_sha256={bad}", other)
        for logs in ([self.log(self.lines + other)], [SMOKE, self.log(other)]):
            with self.assertRaises(model.IngestError) as raised:
                model.ingest(logs, COMMIT, "exclusive", self.out, log=list)
            error = raised.exception
            self.assertEqual((error.code, error.recorded, error.expected),
                             ("source-mismatch", bad, good))
            self.assertFalse(self.out.exists())

    def test_a_run_under_another_commits_sources_is_refused(self):
        with self.assertRaises(model.IngestError) as raised:
            model.ingest([SMOKE], JUNIT_COMMIT, "exclusive", self.out)
        error = raised.exception
        self.assertEqual((error.code, error.recorded, error.expected),
                         ("source-mismatch", RUN_SOURCES[COMMIT], RUN_SOURCES[JUNIT_COMMIT]))
        self.assertFalse(self.out.exists())

    def test_the_smoke_log_gives_one_row_per_cost_row_with_every_column(self):
        rows = [line for line in self.lines if line.startswith("COST_ROW,")]
        self.assertEqual(model.ingest([SMOKE], COMMIT, "shared", self.out), len(rows))
        table = pq.read_table(self.out)
        self.assertEqual(table.num_rows, len(rows))
        self.assertEqual(table.schema, model.SCHEMA)
        self.assertEqual(set(table.column("commit").to_pylist()), {COMMIT})
        forced = table.column("strategy_forced").to_pylist()
        self.assertEqual(forced, table.column("strategy_ran").to_pylist())
        self.assertEqual(set(forced), {"binary_bvh", "packed_str"})

    def refuse_text(self, text, name):
        path = self.root / name
        path.write_text(text)
        with self.assertRaises(model.IngestError) as raised:
            model.ingest([path], JUNIT_COMMIT, "exclusive", self.out)
        self.assertEqual(raised.exception.code, "log")
        self.assertFalse(self.out.exists())

    def test_a_junit_log_gives_the_smoke_rows_and_ignores_the_bound_test(self):
        self.assertIn(BOUND_FAIL, BOUND_JUNIT.read_text())
        self.assertEqual(model.ingest([BOUND_JUNIT], JUNIT_COMMIT, "exclusive",
                                      self.out), 60)

    def test_a_failed_testcase_holding_no_run_is_ignored(self):
        text = BOUND_JUNIT.read_text()
        at = text.index(BOUND_CASE)
        end = text.index(">", at)
        self.assertIn('status="run"', text[at:end])
        path = self.root / "bound_failed.junit.xml"
        path.write_text(text[:at] + text[at:end].replace('status="run"', 'status="fail"') + text[end:])
        self.assertEqual(len(model.read_log(path)), 60)

    def test_a_retried_smoke_gives_the_rows_of_its_passing_attempt(self):
        text = REPEAT_JUNIT.read_text()
        self.assertEqual(text.count("<testcase "), 1)
        self.assertEqual(model.ingest([REPEAT_JUNIT], COMMIT, "exclusive", self.out),
                         60)

    def test_a_numbered_diagnostic_in_plain_stdout_keeps_every_row(self):
        lines = self.lines[:1] + ["999: diagnostic"] + self.lines[1:]
        self.assertEqual(len(model.tests(self.log(lines))), 1)
        rows = sum(line.startswith("COST_ROW,") for line in self.lines)
        self.assertEqual(model.ingest([self.log(lines)], COMMIT, "exclusive", self.out),
                         rows)

    def test_a_junit_testcase_with_a_failure_element_is_refused(self):
        text = BOUND_JUNIT.read_text()
        at = text.index(">", text.index(SMOKE_CASE)) + 1
        self.assertIn('status="run"', text[:at])
        self.refuse_text(text[:at] + '<failure message="failed"/>' + text[at:], "failure.junit.xml")

    def test_a_junit_log_gives_the_rows_of_its_testcase(self):
        self.assertEqual(model.ingest([JUNIT], JUNIT_COMMIT, "exclusive", self.out), 60)
        self.assertEqual(pq.read_table(self.out).num_rows, 60)

    def test_a_failed_junit_testcase_is_refused(self):
        text = JUNIT.read_text()
        self.assertIn('status="run"', text)
        path = self.root / "failed.junit.xml"
        path.write_text(text.replace('status="run"', 'status="fail"'))
        with self.assertRaises(model.IngestError) as raised:
            model.ingest([path], JUNIT_COMMIT, "exclusive", self.out)
        self.assertEqual(raised.exception.code, "log")
        self.assertFalse(self.out.exists())

    def test_each_run_of_a_log_keeps_its_own_run_keys(self):
        other = [line.replace("COST_RUN device_name=", "COST_RUN device_name=Other ")
                 for line in self.lines]
        self.assertNotEqual(other, self.lines)
        model.ingest([self.log(self.lines + other)], COMMIT, "exclusive", self.out)
        rows = pq.read_table(self.out).to_pylist()
        self.assertEqual(len(rows), 2 * sum(line.startswith("COST_ROW,") for line in self.lines))
        name = next(line for line in self.lines if line.startswith("COST_RUN device_name="))
        name = name.partition("=")[2]
        half = len(rows) // 2
        self.assertEqual({row["device_name"] for row in rows[:half]}, {name})
        self.assertEqual({row["device_name"] for row in rows[half:]}, {"Other " + name})

    def test_a_run_without_cost_done_is_refused(self):
        self.refuse(self.lines[:-1])
        self.refuse(self.lines[:-1] + self.lines)

    def test_a_run_whose_cost_done_counts_differ_is_refused(self):
        rows = [i for i, line in enumerate(self.lines) if line.startswith("COST_ROW,")]
        self.refuse(self.lines[:rows[-1]] + self.lines[rows[-1] + 1:])
        self.refuse(self.lines[:-1] + ["COST_DONE shapes=2 rows=60"])

    def test_a_run_with_a_failure_line_is_refused(self):
        self.refuse(self.lines[:-1] + ["FAIL: F4/n512/q512/self: packed_str emits another pair bag",
                                       self.lines[-1]])

    def test_a_row_one_field_short_is_refused(self):
        at = next(i for i, line in enumerate(self.lines) if line.startswith("COST_ROW,"))
        lines = list(self.lines)
        lines[at] = lines[at].rsplit(",", 1)[0]
        self.refuse(lines)

    def test_a_row_one_field_long_is_refused(self):
        at = next(i for i, line in enumerate(self.lines) if line.startswith("COST_ROW,"))
        lines = list(self.lines)
        lines[at] += ",0"
        self.refuse(lines)

    def test_a_missing_column_is_refused(self):
        def drop_last(line):
            return line.rsplit(",", 1)[0] if line.startswith(("COST_COLUMNS,", "COST_ROW,")) else line
        self.refuse([drop_last(line) for line in self.lines])

    def test_a_missing_run_key_is_refused(self):
        for key in ("l2_bytes", "copy_bandwidth_bytes_per_second", "allocators"):
            with self.subTest(key=key):
                self.refuse([line for line in self.lines
                             if not line.startswith(f"COST_RUN {key}=")])
        self.refuse(RECORDED_SMOKE.read_text().splitlines())

    def test_each_allocator_configuration_is_a_run_key_and_part_of_a_rows_identity(self):
        """The same cursors under none and pooled-device are distinct rows,
        each carrying its run's configuration; any other value is refused."""
        self.assertIn("COST_RUN allocators=none", self.lines)
        pooled = [line.replace("COST_RUN allocators=none", "COST_RUN allocators=pooled-device")
                  for line in self.lines]
        rows = sum(line.startswith("COST_ROW,") for line in self.lines)
        self.assertEqual(model.ingest([SMOKE, self.log(pooled)], COMMIT, "exclusive", self.out,
                                      log=list), 2 * rows)
        table = pq.read_table(self.out).to_pylist()
        self.assertEqual([row["allocators"] for row in table],
                         ["none"] * rows + ["pooled-device"] * rows)
        self.out.unlink()
        for bad in ("", "pooled", "Pooled-Device", "pooled-device,none"):
            with self.subTest(value=bad):
                self.refuse([line.replace("COST_RUN allocators=none", f"COST_RUN allocators={bad}")
                             for line in self.lines])

    def test_runs_of_two_grids_that_share_a_shape_are_both_kept(self):
        """A shape name selects the same corpus in every grid, so another
        grid's run of it is another measurement of the cell; the same grid's
        run again is a repeat."""
        grid = next(line for line in self.lines if line.startswith("COST_RUN grid="))
        other = [line.replace(grid, "COST_RUN grid=deep") if line == grid else line
                 for line in self.lines]
        self.assertNotEqual(other, self.lines)
        rows = sum(line.startswith("COST_ROW,") for line in self.lines)
        self.assertEqual(model.ingest([SMOKE, self.log(other)], COMMIT, "exclusive", self.out,
                                      log=list), 2 * rows)
        with self.assertRaises(model.IngestError) as raised:
            model.ingest([self.log(other)], COMMIT, "exclusive", self.out, log=list)
        self.assertEqual(raised.exception.code, "log")
        self.assertEqual(pq.read_table(self.out).num_rows, 2 * rows)

    def test_the_tracked_rows_each_carry_a_configuration(self):
        values = pq.read_table(model.DEFAULT_OUT, columns=["allocators"]).column("allocators")
        self.assertEqual(values.null_count, 0)
        self.assertLessEqual(set(values.to_pylist()), set(model.ALLOCATORS))
        self.assertIn("none", values.to_pylist())

    def test_the_copy_bandwidth_is_a_column_of_every_row_of_its_run(self):
        for bad in ("", "fast", "1.5e11"):
            with self.subTest(value=bad):
                self.refuse([line.replace(f"copy_bandwidth_bytes_per_second={COPY_BANDWIDTH}",
                                          f"copy_bandwidth_bytes_per_second={bad}")
                             for line in self.lines])
        other = [line.replace("COST_RUN device_name=", "COST_RUN device_name=Other ")
                 .replace(f"copy_bandwidth_bytes_per_second={COPY_BANDWIDTH}",
                          "copy_bandwidth_bytes_per_second=7")
                 for line in self.lines]
        model.ingest([self.log(self.lines + other)], COMMIT, "exclusive", self.out)
        rows = pq.read_table(self.out).to_pylist()
        half = len(rows) // 2
        self.assertEqual({row["copy_bandwidth_bytes_per_second"] for row in rows[:half]},
                         {COPY_BANDWIDTH})
        self.assertEqual({row["copy_bandwidth_bytes_per_second"] for row in rows[half:]}, {7})

    def test_rows_recorded_before_the_copy_bandwidth_keep_it_null(self):
        model.ingest([SMOKE], COMMIT, "exclusive", self.out)
        before = pq.read_table(self.out).drop_columns(["copy_bandwidth_bytes_per_second"])
        pq.write_table(before, self.out)
        other = [line.replace("COST_RUN device_name=", "COST_RUN device_name=Other ")
                 for line in self.lines]
        added = model.ingest([self.log(other)], COMMIT, "exclusive", self.out)
        table = pq.read_table(self.out)
        self.assertEqual(table.schema, model.SCHEMA)
        rows = table.to_pylist()
        self.assertEqual(len(rows), before.num_rows + added)
        self.assertEqual({r["copy_bandwidth_bytes_per_second"] for r in rows[:before.num_rows]},
                         {None})
        self.assertEqual({r["copy_bandwidth_bytes_per_second"] for r in rows[before.num_rows:]},
                         {COPY_BANDWIDTH})

    def test_a_strategy_that_did_not_run_is_refused(self):
        lines = list(self.lines)
        at = next(i for i, line in enumerate(lines) if ",packed_str,packed_str," in line)
        lines[at] = lines[at].replace(",packed_str,packed_str,", ",packed_str,binary_bvh,")
        self.refuse(lines)

    def cost_rows(self, lines):
        """The (index, fields) of each COST_ROW line, and the seed and shape
        columns."""
        columns = next(line for line in lines if line.startswith("COST_COLUMNS,")).split(",")[1:]
        rows = [(i, line.split(",")[1:]) for i, line in enumerate(lines)
                if line.startswith("COST_ROW,")]
        return rows, columns.index("seed"), columns.index("shape")

    def test_seed_of_is_the_seed_the_corpus_gives_each_name(self):
        rows, seed, shape = self.cost_rows(self.lines)
        recorded = {fields[shape]: int(fields[seed]) for _, fields in rows}
        tracked = pq.read_table(model.DEFAULT_OUT, columns=["shape", "seed"]).to_pylist()
        recorded.update({r["shape"]: r["seed"] for r in tracked})
        self.assertEqual(recorded["F10/n2048/q512/matched"], 13618080572300581738)
        self.assertEqual({name: model.seed_of(name) for name in recorded}, recorded)

    def test_a_row_whose_name_and_seed_disagree_is_refused(self):
        self.assertTrue(model.read_log(self.log(self.lines), log=list))
        rows, seed, shape = self.cost_rows(self.lines)
        at, fields = rows[0]
        lines = list(self.lines)
        lines[at] = ",".join(["COST_ROW", *fields[:seed], str(int(fields[seed]) ^ 1),
                              *fields[seed + 1:]])
        with self.assertRaisesRegex(model.IngestError, "is not .*, the FNV-1a of"):
            model.read_log(self.log(lines), log=list)
        self.refuse(lines)

    def test_an_empty_log_is_refused(self):
        self.refuse([line for line in self.lines if not line.startswith("COST_ROW,")])

    def test_a_repeated_row_is_refused(self):
        model.ingest([SMOKE], COMMIT, "exclusive", self.out)
        with self.assertRaises(model.IngestError):
            model.ingest([SMOKE], COMMIT, "shared", self.out)
        self.assertEqual(pq.read_table(self.out).num_rows,
                         sum(line.startswith("COST_ROW,") for line in self.lines))

    def test_the_command_exits_1_on_a_refused_log(self):
        self.assertEqual(model.main(["ingest", "--commit", COMMIT, "--isolation", "isolated",
                                     "--out", str(self.out), str(SMOKE)]), 1)
        self.assertFalse(self.out.exists())


def rule_rows(device, cells, operation="dwithin", allocators=model.GRADED):
    """Rows of `device` under `allocators` for each (n, q, bvh, packed) of
    `cells`: three repetitions per strategy and regime around the given cold
    time, both strategies warm at a tenth of the faster cold time, and a
    quadtree row 100 times faster than either, which rule_cells must leave
    out of every cell."""
    out = []
    for n, q, bvh, packed in cells:
        shape = f"F1/n{n}/q{q}/matched"
        for strategy, t in (("binary_bvh", bvh), ("packed_str", packed),
                            ("quadtree", min(bvh, packed) / 100)):
            for regime, time in (("cold", t), ("warm", min(t, bvh, packed) / 10)):
                for rep, jitter in enumerate((0.9, 1.0, 1.3)):
                    out.append(dict(device_name=device, commit=COMMIT, build_sha256="b",
                                    isolation="exclusive", allocators=allocators,
                                    shape=shape, seed=model.seed_of(shape),
                                    n=n, q=q, operation=operation, strategy_forced=strategy,
                                    params="extent=1", radius=0.5, key_relation="none",
                                    grid="crossing",
                                    regime=regime, t_total_ns=round(time * jitter * 1e6)))
    return out


def arrow(rows):
    """`rows` as a table typed by the ingest schema (seeds are uint64)."""
    return pa.Table.from_pylist(rows, schema=pa.schema([f for f in model.SCHEMA if f.name in rows[0]]))


# At n = 4096, n/q is 256, 64 and 4; the BVH is faster at the first two.
CELLS = ((4096, 16, 10.0, 30.0), (4096, 64, 10.0, 12.0), (4096, 1024, 50.0, 10.0))


class RuleTests(unittest.TestCase):
    """The rule check's chosen/best and picks over 2x, computed by hand from
    the cells' medians: the inputs' median cold times are the cells' times."""

    def check(self, rows, alpha=32):
        logged = []
        return model.check(rows, alpha, log=logged.append), logged

    def line(self, logged, device, operation, regime, allocators=model.GRADED):
        """The score line of `device`, `operation` and `regime` under the
        `allocators` heading."""
        at = logged.index(f"allocators {allocators}:")
        return next(l for l in logged[at + 1:] if l.startswith(f"  {device} {operation} {regime}:"))

    def test_the_rule_picks_packed_str_from_q_alpha_equal_to_n(self):
        rows = rule_rows("A", CELLS)
        for alpha, chosen, over in ((32, 10 + 10 + 10, 0), (63, 10 + 10 + 10, 0),
                                    (64, 10 + 12 + 10, 0), (255, 10 + 12 + 10, 0),
                                    (256, 30 + 12 + 10, 1), (3.99, 10 + 10 + 50, 1),
                                    (4, 10 + 10 + 10, 0)):
            with self.subTest(alpha=alpha):
                passed, logged = self.check(rows, alpha)
                self.assertEqual(passed, chosen / 30 <= model.ACCEPT_RATIO)
                line = self.line(logged, "A", "dwithin", "cold")
                self.assertIn(f"chosen/best {chosen / 30:.4f}, worst ", line)
                self.assertTrue(line.endswith(f", {over} over 2x"), line)

    def test_the_worst_cell_is_reported_beside_the_sum(self):
        # Each cell's pick over the faster at alpha: of equal worst cells, the
        # first in shape order (q1024 before q16) is reported.
        rows = rule_rows("A", CELLS)
        for alpha, worst in ((32, "1.00x F1/n4096/q1024/matched"), (64, "1.20x F1/n4096/q64/matched"),
                             (256, "3.00x F1/n4096/q16/matched"),
                             (3.99, "5.00x F1/n4096/q1024/matched")):
            with self.subTest(alpha=alpha):
                passed, logged = self.check(rows, alpha)
                self.assertIn(f", worst {worst}, ", self.line(logged, "A", "dwithin", "cold"))

    def test_warm_cells_pick_packed_str_and_are_gated(self):
        rows = rule_rows("A", CELLS)
        passed, logged = self.check(rows)
        self.assertTrue(passed)
        self.assertIn("chosen/best 1.0000", self.line(logged, "A", "dwithin", "warm"))
        for row in rows:
            if row["regime"] == "warm" and row["strategy_forced"] == "binary_bvh" and row["q"] == 16:
                row["t_total_ns"] = 1
        passed, logged = self.check(rows)
        self.assertFalse(passed)
        self.assertTrue(any(l.startswith("FAIL: A: dwithin warm") for l in logged), logged)

    def test_cold_overlap_cells_run_the_bvh_and_are_reported_not_gated(self):
        rows = rule_rows("A", CELLS[:1]) + rule_rows("A", CELLS[2:], operation="intersects")
        passed, logged = self.check(rows)
        self.assertTrue(passed)
        self.assertEqual(self.line(logged, "A", "intersects", "cold"),
                         "  A intersects cold: 1 cells, chosen/best 5.0000, "
                         "worst 5.00x F1/n4096/q1024/matched, 1 over 2x, not gated")
        self.assertIn("chosen/best 1.0000", self.line(logged, "A", "intersects", "warm"))

    def test_the_bound_is_inclusive_and_a_known_miss_has_its_own(self):
        # (11 + 10) / (10 + 10) = 1.05 passes; (11.02 + 10) / 20 = 1.051 fails,
        # unless the device's known miss bound covers it.
        for packed, passes in ((11.0, True), (11.02, False)):
            with self.subTest(packed=packed):
                rows = rule_rows("A", [(4096, 1024, 10.0, packed), (4096, 4096, 10.0, 10.0)])
                passed, logged = self.check(rows, 4)
                self.assertEqual(passed, passes)
                self.assertIn(f"chosen/best {(packed + 10) / 20:.4f}, "
                              f"worst {packed / 10:.2f}x F1/n4096/q1024/matched, 0 over 2x",
                              self.line(logged, "A", "dwithin", "cold"))
        bound = 1.07
        above = (bound - 1) * 20 + 10.02
        with mock.patch.dict(model.KNOWN_MISSES, {"B": bound}):
            rows = rule_rows("B", [(4096, 1024, 10.0, above - 0.04), (4096, 4096, 10.0, 10.0)])
            self.assertTrue(self.check(rows, 4)[0])
            rows = rule_rows("B", [(4096, 1024, 10.0, above), (4096, 4096, 10.0, 10.0)])
            self.assertFalse(self.check(rows, 4)[0])

    def test_rows_of_one_gated_kind_alone_are_scored(self):
        # Cold ST_DWithin cells alone, and warm overlap cells alone, are each
        # enough to gate: the check scores them, passes within the bound and
        # fails past it.
        cold = [r for r in rule_rows("A", CELLS) if r["regime"] == "cold"]
        passed, logged = self.check(cold)
        self.assertTrue(passed)
        self.assertEqual([l for l in logged if l.startswith("  ")],
                         ["  A dwithin cold: 3 cells, chosen/best 1.0000, "
                          "worst 1.00x F1/n4096/q1024/matched, 0 over 2x"])
        passed, logged = self.check(cold, 256)
        self.assertFalse(passed)
        self.assertIn(f"FAIL: A: dwithin cold {(30 + 12 + 10) / 30:.4f} (at most 1.05)", logged)

        warm = [r for r in rule_rows("A", CELLS, operation="intersects") if r["regime"] == "warm"]
        passed, logged = self.check(warm)
        self.assertTrue(passed)
        self.assertEqual([l for l in logged if l.startswith("  ")],
                         ["  A intersects warm: 3 cells, chosen/best 1.0000, "
                          "worst 1.00x F1/n4096/q1024/matched, 0 over 2x"])
        for row in warm:
            if row["strategy_forced"] == "binary_bvh" and row["q"] == 16:
                row["t_total_ns"] = 1
        passed, logged = self.check(warm)
        self.assertFalse(passed)
        self.assertTrue(any(l.startswith("FAIL: A: intersects warm") for l in logged), logged)

    def test_rows_without_a_gated_cell_are_refused(self):
        # Cold overlap cells alone are scored and reported but gate nothing,
        # so the check would pass having evaluated no bound.
        rows = [r for r in rule_rows("A", CELLS, operation="intersects") if r["regime"] == "cold"]
        with self.assertRaisesRegex(model.CheckError, "no gated cell"):
            self.check(rows)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.parquet"
            pq.write_table(arrow(rows), path)
            with contextlib.redirect_stderr(io.StringIO()) as err, \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(model.main(["check", "--rows", str(path)]), 1)
            self.assertIn("no gated cell", err.getvalue())

    def test_each_configuration_is_scored_and_only_pooled_device_is_gated(self):
        # At alpha 32 the rule picks packed STR at q1024, 5x the BVH in BAD.
        bad = ((4096, 1024, 10.0, 50.0),)
        for graded, reported, passes in ((CELLS, bad, True), (bad, CELLS, False)):
            with self.subTest(passes=passes):
                rows = rule_rows("A", graded) + rule_rows("A", reported, allocators="none")
                passed, logged = self.check(rows)
                self.assertEqual(passed, passes, logged)
                self.assertEqual([l for l in logged if l.startswith("allocators ")],
                                 ["allocators pooled-device:", "allocators none:"])
                for allocators, cells in ((model.GRADED, graded), ("none", reported)):
                    ratio = 5.0 if cells is bad else 1.0
                    line = self.line(logged, "A", "dwithin", "cold", allocators)
                    self.assertIn(f"chosen/best {ratio:.4f}, worst {ratio:.2f}x", line)
                    self.assertEqual(line.endswith(", not gated"), allocators != model.GRADED, line)
                self.assertEqual([l for l in logged if l.startswith("FAIL: ")],
                                 [] if passes else ["FAIL: A: dwithin cold 5.0000 (at most 1.05)"])

    def test_rows_without_a_pooled_device_cell_are_refused(self):
        rows = rule_rows("A", CELLS, allocators="none")
        with self.assertRaisesRegex(model.CheckError, "no pooled-device .*no gated cell"):
            self.check(rows)
        for row in rows[:1]:
            row["allocators"] = "pooled"
        with self.assertRaisesRegex(model.CheckError, "allocators .*'pooled'"):
            self.check(rows + rule_rows("A", CELLS))
        rows[0]["allocators"] = None
        with self.assertRaisesRegex(model.CheckError, "allocators .*None"):
            self.check(rows + rule_rows("A", CELLS))

    def test_rows_it_cannot_score_are_refused(self):
        rows = [r for r in rule_rows("A", CELLS)
                if not (r["q"] == 64 and r["strategy_forced"] == "packed_str")]
        with self.assertRaisesRegex(model.CheckError, "q64/matched cold has no packed_str"):
            model.rule_cells(rows)
        with self.assertRaisesRegex(model.CheckError, "no row of the BVH or packed STR"):
            model.rule_cells([r for r in rule_rows("A", CELLS) if r["strategy_forced"] == "quadtree"])
        other = rule_rows("A", [(8192, 16, 10.0, 30.0)])
        for row in other:
            row["shape"] = "F1/n4096/q16/matched"
        with self.assertRaisesRegex(model.CheckError, "record more than one n and q"):
            model.rule_cells(rule_rows("A", CELLS[:1]) + other)
        for alpha in (0, -1, float("nan"), float("inf")):
            with self.subTest(alpha=alpha), self.assertRaises(model.CheckError):
                self.check(rule_rows("A", CELLS), alpha)

    def test_two_grids_sharing_a_shape_name_over_different_corpora_are_refused(self):
        """A shape name whose rows record two corpora would pool two cells'
        times into one median, so the check refuses it, naming the shape."""
        for field, value in (("params", "extent=2"), ("radius", 0.25),
                             ("key_relation", "strict_ascending")):
            with self.subTest(field=field):
                other = rule_rows("A", CELLS[:1])
                for row in other:
                    row["grid"] = "deep"
                    row[field] = value
                with self.assertRaisesRegex(
                        model.CheckError,
                        f"^A: F1/n4096/q16/matched rows record more than one {field}$"):
                    model.rule_cells(rule_rows("A", CELLS[:1]) + other)
        other = rule_rows("A", CELLS[:1])
        for row in other:
            row["grid"] = "deep"
        self.assertEqual(len(model.rule_cells(rule_rows("A", CELLS[:1]) + other)), 2)

    def test_alpha_is_read_from_the_entry_points_one_declaration(self):
        self.assertEqual(model.declared_alpha(), 4)
        with tempfile.TemporaryDirectory() as directory:
            header = Path(directory) / "selection.h"
            text = model.SELECTION.read_text()
            for written in ("", text + text, text.replace("= 4;", "= 4u;")):
                header.write_text(written)
                with self.subTest(written=written[:40]), self.assertRaises(model.CheckError):
                    model.declared_alpha(header)

    def test_the_tracked_rows_pass_at_the_declared_alpha_and_fail_at_a_sixteenth_and_sixteen_times_it(self):
        rows = model.load_rows(model.DEFAULT_OUT)
        alpha = model.declared_alpha()
        passed, logged = self.check(rows, alpha)
        self.assertTrue(passed, [l for l in logged if l.startswith("FAIL")])
        devices = {}
        for l in logged:
            if l.startswith("allocators "):
                allocators = l[len("allocators "):-1]
            elif " dwithin cold:" in l:
                devices.setdefault(allocators, set()).add(l.split(" dwithin cold:")[0].strip())
        self.assertIn("NVIDIA RTX 6000 Ada Generation", devices.get(model.GRADED, ()), logged)
        self.assertGreaterEqual(len(devices.get("none", ())), 7, logged)
        for off in (alpha / 16, alpha * 16):
            with self.subTest(alpha=off):
                passed, logged = self.check(rows, off)
                self.assertFalse(passed)

    def test_each_known_miss_is_a_devices_tracked_score_and_one_below_it_fails(self):
        """Each device's gated cold ST_DWithin score over the tracked rows at
        the declared alpha: a KNOWN_MISSES entry just below it fails the
        check on that device alone, and an entry the tool holds is needed
        (the score exceeds ACCEPT_RATIO) and is the score rounded up at the
        fourth decimal, so it hides no regression past it."""
        rows = model.load_rows(model.DEFAULT_OUT)
        alpha = model.declared_alpha()
        cold = [c for c in model.rule_cells(rows)
                if c.gated and c.regime == "cold" and c.operation == "dwithin"]
        scores = {device: model.rule_score(alpha, part)[0]
                  for device, part in model.groups(cold, lambda c: c.device).items()}
        self.assertIn("NVIDIA A30", scores)
        self.assertLessEqual(set(model.KNOWN_MISSES), set(scores))
        for device, score in scores.items():
            with self.subTest(device=device):
                if device in model.KNOWN_MISSES:
                    self.assertGreater(score, model.ACCEPT_RATIO)
                    self.assertTrue(score <= model.KNOWN_MISSES[device] < score + 1e-4,
                                    (model.KNOWN_MISSES[device], score))
                with mock.patch.dict(model.KNOWN_MISSES, {device: score - 1e-6}):
                    passed, logged = self.check(rows, alpha)
                self.assertFalse(passed)
                self.assertEqual([l.split(" (at most")[0] for l in logged if l.startswith("FAIL")],
                                 [f"FAIL: {device}: dwithin cold {score:.4f}"])

    def test_the_command_reads_the_rows_and_exits_1_on_a_failed_check(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.parquet"
            pq.write_table(arrow(rule_rows("A", CELLS)), path)
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(model.main(["check", "--rows", str(path)]), 0)
                self.assertEqual(model.main(["check", "--rows", str(path), "--alpha", "256"]), 1)
            self.assertIn(f"rule q*{model.declared_alpha()} >= n", out.getvalue())
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(model.main(["check", "--rows", str(Path(directory) / "none")]), 1)
                self.assertEqual(model.main(["check", "--rows", str(path), "--alpha", "0"]), 1)


if __name__ == "__main__":
    unittest.main()
