# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rule tests for tools/mutate_diff.py, driven through its command line on planted repositories.

Owns: the native mutator's outcomes (killed, survived, timeout, unviable,
not-run) and exit contract on g++ programs; the budget; restoring and
rebuilding targets after SIGTERM, SIGHUP and a doubled SIGINT; stopping every
process a run started; logs and report errors; which code the native mutator
leaves alone; the Python path on a planted module, through cosmic-ray's
operators, and each Python command importing its target's current source
despite cached bytecode; the Rust path's command line and outcome mapping,
against a stand-in for cargo-mutants 26.0.0 that replays its `outcomes.json`
schema.
Does not own: cargo-mutants itself, which tools/AGENTS.md "Mutation runs"
covers by recorded runs. Tier: every merge; needs git, g++ and the `mutation`
dependency group.
"""
import contextlib
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools" / "mutate_diff.py"
sys.path.insert(0, str(ROOT / "tools"))
import mutate_diff  # noqa: E402

BASE = """\
#include <cstdio>
static bool in_range(int i, int n);
int main() {
  if (!in_range(2, 3)) return 1;
  if (in_range(3, 3)) return 2;
  return 0;
}
static bool in_range(int i, int n) { return i != n + n; }
"""
BOUNDARY = "static bool in_range(int i, int n) { return i < n; }\n"
UNREACHED = "static int unused_scale(int x) { return x * 2; }\n"
UNBUILDABLE = "static_assert(sizeof(char) == 1);\n"
GUARDED = "static bool in_range(int i, int n) { return i < n && true; }\n"
LOOPING = "static bool in_range(int i, int n) { static volatile int s; while (i > n) s = i; return i < n; }\n"
BUILD = "g++ -std=c++17 -o prog prog.cpp"
MUTANT_TEST = "if [ -e baseline.done ]; then {mutant}; else touch baseline.done; fi"


def git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def commit_change(repo, base_files, changed_files):
    """Commits `base_files`, then `changed_files` on top; returns the first commit."""
    git(repo, "init", "-q")
    git(repo, "config", "user.email", "test@example.com")
    git(repo, "config", "user.name", "test")
    for name, text in base_files.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text)
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "base")
    base = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True,
                          capture_output=True, text=True).stdout.strip()
    for name, text in changed_files.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text)
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "change")
    return base


def planted(directory, changed_tail, extra=None):
    """A repository whose HEAD replaces BASE's last line with `changed_tail`; returns (repo, base)."""
    repo = Path(directory)
    changed = {"prog.cpp": BASE.rsplit("static bool", 1)[0] + changed_tail, **(extra or {})}
    return repo, commit_change(repo, {"prog.cpp": BASE}, changed)


def scratch_env(repo, **extra):
    """The environment for a tool run whose temporary log directories live inside `repo`."""
    tmp = Path(repo) / ".tmp"
    tmp.mkdir(exist_ok=True)
    return {**os.environ, "TMPDIR": str(tmp), **extra}


def tool(repo, base, *extra, test=None, build=BUILD, timeout=300):
    command = [sys.executable, str(TOOL), "--base", base, "--root", str(repo), *extra]
    if build:
        command += ["--build", build]
    command += ["--", "sh", "-c", test or "./prog"]
    return subprocess.run(command, cwd=repo, env=scratch_env(repo), capture_output=True, text=True,
                          timeout=timeout)


def rows(stdout):
    """Maps (path, line, mutation) to outcome from the report table."""
    table = {}
    for row in stdout.splitlines():
        cells = [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", row.strip())[1:-1]]
        if len(cells) == 4 and re.fullmatch(r"\S+:\d+", cells[0]):
            path, line = cells[0].rsplit(":", 1)
            table[(path, int(line), cells[1].strip("`").split(" @")[0])] = cells[2]
    return table


def native_rows(stdout):
    return {(line, mutation): outcome for (_, line, mutation), outcome in rows(stdout).items()}


def alive(pid):
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except OSError:
        return False
    return state != "Z"


def wait_for(path, proc=None, seconds=120):
    deadline = time.monotonic() + seconds
    while not path.exists():
        if proc is not None and proc.poll() is not None:
            raise AssertionError(f"tool exited before {path.name} appeared: {proc.communicate()}")
        if time.monotonic() > deadline:
            raise AssertionError(f"{path.name} did not appear")
        time.sleep(0.05)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Planted(unittest.TestCase):
    def repo(self, changed_tail, extra=None):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        return planted(directory.name, changed_tail, extra)

    def assert_original_program(self, repo):
        """The build tree holds the restored source: ./prog passes again."""
        self.assertEqual(subprocess.run(["./prog"], cwd=repo).returncode, 0)


class NativeOutcomeTests(Planted):
    def test_planted_boundary_mutant_is_killed(self):
        repo, base = self.repo(BOUNDARY)
        original = digest(repo / "prog.cpp")
        result = tool(repo, base)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(native_rows(result.stdout), {(8, "< -> <="): "killed"})
        self.assertEqual(digest(repo / "prog.cpp"), original)
        self.assert_original_program(repo)

    def test_unreached_mutant_survives_and_unbuildable_is_unviable(self):
        repo, base = self.repo(BOUNDARY + UNREACHED + UNBUILDABLE)
        original = digest(repo / "prog.cpp")
        result = tool(repo, base)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertEqual(native_rows(result.stdout), {
            (8, "< -> <="): "killed",
            (9, "2 -> 3"): "survived",
            (10, "== -> !="): "unviable",
            (10, "1 -> 0"): "unviable",
        })
        self.assertEqual(digest(repo / "prog.cpp"), original)
        self.assert_original_program(repo)

    def test_max_mutants_leaves_the_rest_not_run(self):
        repo, base = self.repo(BOUNDARY + UNREACHED + UNBUILDABLE)
        result = tool(repo, base, "--max-mutants", "2")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertEqual(native_rows(result.stdout), {
            (8, "< -> <="): "killed",
            (9, "2 -> 3"): "survived",
            (10, "== -> !="): "not-run",
            (10, "1 -> 0"): "not-run",
        })

    def test_max_mutants_takes_each_line_first_and_exits_3_without_survivor(self):
        repo, base = self.repo(GUARDED + UNBUILDABLE)
        result = tool(repo, base, "--max-mutants", "2")
        self.assertEqual(result.returncode, 3, result.stdout + result.stderr)
        self.assertEqual(native_rows(result.stdout), {
            (8, "< -> <="): "killed",
            (8, "&& -> ||"): "not-run",
            (8, "true -> false"): "not-run",
            (9, "== -> !="): "unviable",
            (9, "1 -> 0"): "not-run",
        })

    def test_looping_mutant_times_out_and_counts_as_detected(self):
        repo, base = self.repo(LOOPING)
        result = tool(repo, base, "--min-timeout", "3", timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(native_rows(result.stdout), {(8, "> -> >="): "timeout", (8, "< -> <="): "killed"})
        self.assert_original_program(repo)

    def test_mutant_cut_by_the_budget_is_not_run(self):
        slow = "if grep -q 'x \\* 3' prog.cpp; then sleep 300; fi"
        for name, build, test in (("build", f"{slow}; {BUILD}", "./prog"),
                                  ("test", BUILD, f"{slow}; ./prog")):
            with self.subTest(name):
                repo, base = self.repo(BOUNDARY + UNREACHED)
                result = tool(repo, base, "--budget-seconds", "10", "--min-timeout", "200",
                              build=build, test=test)
                self.assertEqual(result.returncode, 3, result.stdout + result.stderr)
                self.assertEqual(native_rows(result.stdout),
                                 {(8, "< -> <="): "killed", (9, "2 -> 3"): "not-run"})
                self.assert_original_program(repo)

    def test_exhausted_budget_runs_no_mutant(self):
        repo, base = self.repo(BOUNDARY)
        result = tool(repo, base, "--budget-seconds", "0")
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertEqual(native_rows(result.stdout), {(8, "< -> <="): "not-run"})

    def test_nothing_to_check_exits_2(self):
        comment_only = "// i < n == 1\n" + BASE.splitlines()[-1] + "\n"
        for name, tail, extra in (("glob matches no file", BOUNDARY, ["--paths", "src/*"]),
                                  ("no mutant on the added lines", comment_only, [])):
            with self.subTest(name):
                repo, base = self.repo(tail)
                result = tool(repo, base, *extra)
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertEqual(native_rows(result.stdout), {})

    def test_test_files_are_mutated_only_when_paths_selects_them(self):
        extra = {"tests/range_test.cpp": "int probe(int a) { return a < 2; }\n"}
        repo, base = self.repo(BOUNDARY, extra)
        default = tool(repo, base, "--max-mutants", "0")
        self.assertEqual({path for path, _, _ in rows(default.stdout)}, {"prog.cpp"},
                         default.stdout + default.stderr)
        selected = tool(repo, base, "--max-mutants", "0", "--paths", "tests/*")
        self.assertEqual({path for path, _, _ in rows(selected.stdout)}, {"tests/range_test.cpp"},
                         selected.stdout + selected.stderr)

    def test_dirty_target_is_refused_before_any_command(self):
        repo, base = self.repo(BOUNDARY)
        (repo / "prog.cpp").write_text(BASE.rsplit("static bool", 1)[0] + BOUNDARY + "// edit\n")
        edited = (repo / "prog.cpp").read_bytes()
        result = tool(repo, base, test="touch ran")
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("prog.cpp", result.stderr)
        self.assertFalse((repo / "ran").exists())
        self.assertFalse((repo / "prog").exists())
        self.assertEqual((repo / "prog.cpp").read_bytes(), edited)

    def test_mutant_test_that_cannot_launch_is_a_tool_error(self):
        repo, base = self.repo(BOUNDARY)
        result = tool(repo, base, test=MUTANT_TEST.format(mutant="./no-such-test"))
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertEqual(native_rows(result.stdout), {})
        self.assert_original_program(repo)


class LogAndReportTests(Planted):
    def test_failed_baseline_keeps_the_log_it_names(self):
        repo, base = self.repo(BOUNDARY)
        result = tool(repo, base, test="echo baseline-output; exit 1")
        self.assertEqual(result.returncode, 2, result.stderr)
        named = re.search(r"see (\S+baseline-test\.log)", result.stderr)
        self.assertIsNotNone(named, result.stderr)
        self.assertIn("baseline-output", Path(named.group(1)).read_text())

    def test_unwritable_report_exits_2(self):
        repo, base = self.repo(BOUNDARY)
        result = tool(repo, base, "--report", str(repo / "missing" / "report.md"))
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)

    def test_report_file_holds_the_printed_report(self):
        repo, base = self.repo(BOUNDARY)
        result = tool(repo, base, "--report", str(repo / "report.md"))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((repo / "report.md").read_text(), result.stdout)


class SignalTests(Planted):
    def start(self, repo, base, mutant, *extra, build=True):
        build_args = ["--build", BUILD] if build else []
        return subprocess.Popen([sys.executable, str(TOOL), "--base", base, "--root", str(repo), *build_args, *extra,
                                 "--", "sh", "-c", MUTANT_TEST.format(mutant=mutant)],
                                cwd=repo, env=scratch_env(repo), stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True)

    def finish(self, proc, *signals, gap=0.5):
        try:
            for index, sig in enumerate(signals):
                if index:
                    time.sleep(gap)
                proc.send_signal(sig)
            _, stderr = proc.communicate(timeout=120)
            return stderr
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()

    def test_stop_signal_restores_rebuilds_and_ends_every_test_process(self):
        mutant = ("setsid sh -c 'echo $$ > escaped.pid; exec sleep 300' & "
                  "echo $$ > test.pid; touch mutant.running; sleep 300")
        for sig in (signal.SIGTERM, signal.SIGHUP):
            with self.subTest(sig.name):
                repo, base = self.repo(BOUNDARY)
                original = digest(repo / "prog.cpp")
                proc = self.start(repo, base, mutant)
                try:
                    wait_for(repo / "mutant.running", proc)
                    wait_for(repo / "escaped.pid", proc)
                    self.assertNotEqual(digest(repo / "prog.cpp"), original)
                finally:
                    stderr = self.finish(proc, sig)
                self.assertEqual(proc.returncode, 2, stderr)
                self.assertEqual(digest(repo / "prog.cpp"), original)
                self.assert_original_program(repo)
                for name in ("test.pid", "escaped.pid"):
                    self.assertFalse(alive(int((repo / name).read_text())), name)

    def test_second_sigint_does_not_cancel_the_escalation(self):
        repo, base = self.repo(BOUNDARY)
        original = digest(repo / "prog.cpp")
        subprocess.run(BUILD.split(), cwd=repo, check=True)
        mutant = "trap '' INT TERM; echo $$ > test.pid; touch mutant.running; sleep 300"
        proc = self.start(repo, base, mutant, "--stop-grace", "5", build=False)
        try:
            wait_for(repo / "mutant.running", proc)
        finally:
            stderr = self.finish(proc, signal.SIGINT, signal.SIGINT)
        self.assertEqual(proc.returncode, 2, stderr)
        self.assertEqual(digest(repo / "prog.cpp"), original)
        self.assertFalse(alive(int((repo / "test.pid").read_text())))
        self.assert_original_program(repo)


class LauncherTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.cwd = Path(directory.name)

    def test_timeout_sends_sigint_before_harder_signals(self):
        script = ("trap 'test -e ready && touch interrupted; exit 0' INT; "
                  "trap 'touch terminated; exit 0' TERM; "
                  "echo $$ > child.pid; touch ready; while :; do sleep 0.1; done")
        previous = signal.getsignal(signal.SIGINT)
        try:
            for disposition in (signal.SIG_DFL, signal.SIG_IGN):
                signal.signal(signal.SIGINT, disposition)
                for form in ("argv", "shell"):
                    with self.subTest(disposition=disposition, form=form):
                        cwd = self.cwd / f"{disposition}-{form}"
                        cwd.mkdir()
                        command = (mutate_diff.Command(["sh", "-c", script], None) if form == "argv"
                                   else mutate_diff.Command(None, script))
                        launcher = mutate_diff.Launcher(grace=1)
                        status, _ = launcher.run(command, cwd, 0.5)
                        self.assertIsNone(status)
                        self.assertTrue((cwd / "ready").exists(), "child did not become ready")
                        self.assertTrue((cwd / "interrupted").exists(), "ready child did not handle SIGINT")
                        self.assertFalse((cwd / "terminated").exists(), "child required SIGTERM")
                        self.assertFalse(alive(int((cwd / "child.pid").read_text())))
                        self.assertEqual(signal.getsignal(signal.SIGINT), disposition)
        finally:
            signal.signal(signal.SIGINT, previous)

    def test_command_that_cannot_launch_raises(self):
        launcher = mutate_diff.Launcher(grace=1)
        for command in (mutate_diff.Command([str(self.cwd / "missing")], None),
                        mutate_diff.Command(None, "./missing")):
            with self.subTest(command.text()), self.assertRaises(mutate_diff.ToolError):
                launcher.run(command, self.cwd, 10)

    def test_log_that_cannot_open_leaves_no_cache_prefix(self):
        launcher = mutate_diff.Launcher(grace=1)
        launcher.fresh_pycache = True
        scratch, log = self.cwd / "tmp", self.cwd / "mutant-0000.log"
        scratch.mkdir()
        log.mkdir()
        with mock.patch.object(tempfile, "tempdir", str(scratch)), self.assertRaises(IsADirectoryError):
            launcher.run(mutate_diff.Command(["touch", "ran"], None), self.cwd, 10, log=log)
        self.assertEqual(list(scratch.iterdir()), [])
        self.assertFalse((self.cwd / "ran").exists())

    def test_signal_during_restore_does_not_interrupt_it(self):
        target = self.cwd / "target.cpp"
        target.write_bytes(b"original\n")
        originals = mutate_diff.Originals(self.cwd, ["target.cpp"])
        target.write_bytes(b"mutant\n")
        launcher = mutate_diff.Launcher(grace=1)
        previous = signal.signal(signal.SIGTERM, launcher.on_signal)
        real_write = Path.write_bytes

        def write_after_signal(path, data):
            os.kill(os.getpid(), signal.SIGTERM)
            return real_write(path, data)

        try:
            with mock.patch.object(Path, "write_bytes", write_after_signal):
                self.assertEqual(originals.restore(), [])
        finally:
            signal.signal(signal.SIGTERM, previous)
        self.assertEqual(target.read_bytes(), b"original\n")
        self.assertEqual(launcher.signals, 1)
        with self.assertRaises(mutate_diff.Interrupted):
            launcher.checkpoint()


class NativeMutatorScopeTests(unittest.TestCase):
    """Expected mutants follow the mutation set in the tool's docstring."""

    def mutants(self, text):
        found = mutate_diff.native_mutants("x.cpp", text, set(range(1, text.count("\n") + 2)))
        return [(m.line, m.old, m.new) for m in found]

    def test_comments_literals_and_directives_are_not_mutated(self):
        text = ("#include <vector> // a < b\n"
                "#define LIMIT(a) (a < 1)\n"
                "  auto s = \"a < b == 3\"; char q = '<'; /* x == 1 */\n"
                "  auto r = R\"(a && b)\";\n")
        self.assertEqual(self.mutants(text), [])

    def test_continued_literals_and_comments_keep_their_lines(self):
        text = ("  auto s = \"a < b \\\n"
                "c == 3\";\n"
                "  // note \\\n"
                "  a < b;\n"
                "  ok = x < y;\n")
        self.assertEqual(len(mutate_diff.code_lines(text)), text.count("\n") + 1)
        found = mutate_diff.native_mutants("x.cpp", text, set(range(1, 6)))
        self.assertEqual([(m.line, m.column, m.old, m.new) for m in found], [(5, 9, "<", "<=")])
        mutated = mutate_diff.apply_mutant(text, found[0])
        self.assertEqual(mutated, text.replace("x < y", "x <= y"))

    def test_templates_references_and_non_decimal_literals_are_left_alone(self):
        text = ("template <typename T> void f(std::vector<T>&& v);\n"
                "  auto n = 1'000'000 + 0x10 + 2.5;\n"
                "  std::array < int, 3 > a;\n"
                "  std::map < int, std::vector<int>> m;\n")
        self.assertEqual(self.mutants(text), [(3, "3", "4")])

    def test_comparisons_beside_brackets_are_mutated(self):
        text = ("  if (a < b && c > d) {}\n"
                "  for (int i = 0; i < n; ++i) {}\n"
                "  if (x < y) return p > q;\n")
        self.assertEqual(self.mutants(text), [
            (1, "<", "<="), (1, "&&", "||"), (1, ">", ">="),
            (2, "0", "1"), (2, "<", "<="),
            (3, "<", "<="), (3, ">", ">=")])

    def test_operator_boolean_and_literal_mutations(self):
        text = "  if (a < 10 && b >= c || d == true) { return n != 1; }\n"
        self.assertEqual(self.mutants(text), [
            (1, "<", "<="), (1, "10", "11"), (1, "&&", "||"), (1, ">=", ">"), (1, "||", "&&"),
            (1, "==", "!="), (1, "true", "false"), (1, "!=", "=="), (1, "1", "0")])

    def test_only_call_statements_are_deleted(self):
        text = ("  log_event(n, \"x\");\n"
                "  kernel<<<grid, block>>>(n);\n"
                "  std::vector<int> w(n);\n"
                "  x = compute(n);\n"
                "  return finish(n);\n"
                "  if (n) run(n);\n")
        deleted = [(m.line, m.old) for m in mutate_diff.native_mutants("x.cpp", text, set(range(1, 7)))
                   if m.new == ";"]
        self.assertEqual(deleted, [(1, "log_event(n, \"x\");"), (2, "kernel<<<grid, block>>>(n);")])

    def test_spread_runs_each_line_before_any_second_mutant(self):
        found = mutate_diff.spread(mutate_diff.native_mutants(
            "x.cpp", "  a = b < 1;\n  c = d > 2;\n", {1, 2}))
        self.assertEqual([(m.line, m.old) for m in found], [(1, "<"), (2, ">"), (1, "1"), (2, "2")])


CALC_BASE = "def in_range(i, n):\n    return i != n + n\n"
CALC_CHANGED = ("def in_range(i, n):\n    return i < n\n\n\n"
                "def scale(x):\n    return x * 2\n\n\n"
                "def unused(x):\n    return x - 1\n")
CHECK = ("import os, sys, calc\n"
         "ok = (os.environ.get('PROBE') == '1' and calc.in_range(2, 3) and not calc.in_range(3, 3)\n"
         "      and calc.scale(2) == 4)\n"
         "sys.exit(0 if ok else 1)\n")
BINARY = {"Add": "+", "Sub": "-", "Mul": "*", "Div": "/", "FloorDiv": "//", "Mod": "%", "Pow": "**",
          "LShift": "<<", "RShift": ">>", "BitAnd": "&", "BitOr": "|", "BitXor": "^"}


def scale_outcome(operator):
    """What CHECK observes for a mutant of `x * 2` on line 6, computed by evaluating it."""
    replaced = re.fullmatch(r"core/ReplaceBinaryOperator_Mul_(\w+)", operator)
    if replaced is None:
        return "killed" if operator == "core/NumberReplacer" else None
    return "survived" if eval(f"2 {BINARY[replaced.group(1)]} 2") == 4 else "killed"


class PythonRunTests(unittest.TestCase):
    def repo(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        repo = Path(directory.name)
        return repo, commit_change(repo, {"calc.py": CALC_BASE, "check.py": CHECK},
                                   {"calc.py": CALC_CHANGED})

    def test_shell_and_argv_tests_run_alike_for_baseline_and_mutants(self):
        python = sys.executable
        forms = {"shell": ["--test", f"PROBE=1 {python} check.py 2>/dev/null"],
                 "argv": ["--", "env", "PROBE=1", python, "check.py"]}
        tables = {}
        for name, command in forms.items():
            with self.subTest(name):
                repo, base = self.repo()
                original = digest(repo / "calc.py")
                result = subprocess.run([python, str(TOOL), "--base", base, "--root", str(repo), *command], cwd=repo,
                                        env=scratch_env(repo), capture_output=True, text=True,
                                        timeout=600)
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                tables[name] = rows(result.stdout)
                self.assertEqual(digest(repo / "calc.py"), original)
                outcomes = {(line, mutation): outcome
                            for (_, line, mutation), outcome in tables[name].items()}
                self.assertEqual(outcomes[(2, "core/ReplaceComparisonOperator_Lt_LtE#0")], "killed")
                scaled = {mutation: outcome for (line, mutation), outcome in outcomes.items() if line == 6}
                self.assertIn("core/ReplaceBinaryOperator_Mul_Add#0", scaled)
                self.assertEqual(scaled, {m: scale_outcome(m.split("#")[0]) for m in scaled})
                self.assertEqual({o for (line, _), o in outcomes.items() if line == 10}, {"survived"})
        self.assertEqual(tables["shell"], tables["argv"])


PINNED_MTIME = 1_700_000_000
TARGET_BASE, TARGET = "VALUE = 9\n", "VALUE = 12 - 3\n"
IMPORT_CHECK = f"""\
import json, os, signal, sys
sys.dont_write_bytecode = False
os.utime('target.py', ({PINNED_MTIME}, {PINNED_MTIME}))
import target
with open(os.environ['RECORD'], 'a') as record:
    record.write(json.dumps([open('target.py').read(), repr(target.VALUE)]) + '\\n')
if target.VALUE != 9 and os.environ.get('ON_KILL') == 'sigterm':
    os.kill(os.getppid(), signal.SIGTERM)
sys.exit(0 if target.VALUE == 9 else int(os.environ.get('ON_KILL', 1)))
"""


def fresh_value(source):
    """VALUE as a fresh compilation of `source` evaluates it."""
    namespace = {}
    exec(compile(source, "target.py", "exec"), namespace)
    return namespace["VALUE"]


class PythonBytecodeTests(unittest.TestCase):
    """Same-size variants of a target, all given one mtime, each execute their own source.

    The caller's cache prefix holds the original's bytecode for that mtime and
    size, and the test command writes bytecode, so an import that consults a
    cache it did not write in that command loads a previous variant.
    """

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        work = Path(directory.name)
        self.repo, self.record, self.prefix = work / "repo", work / "record.jsonl", work / "prefix"
        self.repo.mkdir()
        self.base = commit_change(self.repo, {"target.py": TARGET_BASE, "check.py": IMPORT_CHECK},
                                  {"target.py": TARGET})
        self.original = digest(self.repo / "target.py")
        self.env = scratch_env(work, PYTHONPYCACHEPREFIX=str(self.prefix))
        self.env.pop("PYTHONDONTWRITEBYTECODE", None)
        self.import_value()
        (self.prefix / "unrelated.pyc").write_bytes(b"not ours")
        self.cache = {p: p.read_bytes() for p in self.prefix.rglob("*") if p.is_file()}
        self.assertTrue(any(p.name.startswith("target.") for p in self.cache), "no seeded target bytecode")

    def import_value(self):
        """VALUE as a fresh interpreter imports it through the caller's cache prefix."""
        code = (f"import os; os.utime('target.py', ({PINNED_MTIME}, {PINNED_MTIME})); "
                "import target; print(repr(target.VALUE))")
        return subprocess.run([sys.executable, "-c", code], cwd=self.repo, env=self.env, check=True,
                              capture_output=True, text=True).stdout.strip()

    def run_tool(self, **extra):
        env = {**self.env, "RECORD": str(self.record), **extra}
        return subprocess.run([sys.executable, str(TOOL), "--base", self.base, "--root", str(self.repo),
                               "--lang", "python", "--", sys.executable, "check.py"],
                              cwd=self.repo, env=env, capture_output=True, text=True, timeout=600)

    def executed(self):
        """(source, imported VALUE, freshly compiled VALUE) for each command that imported the target."""
        return [(source, value, repr(fresh_value(source)))
                for source, value in map(json.loads, self.record.read_text().splitlines())]

    def assert_restored(self):
        self.assertEqual(digest(self.repo / "target.py"), self.original)
        self.assertEqual({p: p.read_bytes() for p in self.cache}, self.cache)
        self.assertEqual(set(self.prefix.rglob("target.*")), {p for p in self.cache if p.name.startswith("target.")})
        self.assertEqual(list(self.repo.rglob("__pycache__")), [])
        self.assertEqual(list((self.repo.parent / ".tmp").glob("mutate-diff-pycache-*")), [])
        self.assertEqual(self.import_value(), "9")

    def test_seeded_cache_serves_a_same_size_variant_stale_bytecode(self):
        (self.repo / "target.py").write_text(TARGET.replace("-", "+"))
        self.assertEqual(self.import_value(), "9")
        self.assertEqual(fresh_value(TARGET.replace("-", "+")), 15)

    def test_baseline_mutants_and_restored_source_execute_their_own_source(self):
        result = self.run_tool()
        executed = self.executed()
        self.assertEqual(executed[0], (TARGET, "9", "9"))
        self.assertGreater(sum(len(s) == len(TARGET) and s != TARGET for s, _, _ in executed), 1)
        self.assertEqual([(s, v) for s, v, _ in executed], [(s, f) for s, _, f in executed])
        outcomes = ["killed" if fresh != "9" else "survived" for _, _, fresh in executed[1:]]
        self.assertEqual(list(rows(result.stdout).values()), outcomes, result.stdout + result.stderr)
        self.assertEqual(result.returncode, 1 if "survived" in outcomes else 0, result.stderr)
        self.assert_restored()

    def test_interrupted_and_failed_runs_restore_the_source_and_its_import(self):
        for name, on_kill in (("tool error", "127"), ("interrupted", "sigterm")):
            with self.subTest(name):
                self.record.unlink(missing_ok=True)
                result = self.run_tool(ON_KILL=on_kill)
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                executed = self.executed()
                self.assertNotEqual(executed[-1][2], "9")
                self.assertEqual([(s, v) for s, v, _ in executed], [(s, f) for s, _, f in executed])
                self.assert_restored()


FAKE_CARGO_MUTANTS = r'''
import json, os, sys, time
scenario = json.load(open(os.environ["FAKE_SCENARIO"]))
args = sys.argv[1:]
with open(os.environ["FAKE_CALLS"], "a") as calls:
    calls.write(json.dumps(args) + "\n")
if "--in-diff" in args and os.environ.get("FAKE_DIFF"):
    with open(os.environ["FAKE_DIFF"], "a") as seen:
        diff = open(args[args.index("--in-diff") + 1]).read()
        seen.write(json.dumps({"cwd": os.getcwd(), "diff": diff}) + "\n")
if args == ["mutants", "--version"]:
    print(scenario.get("version", "cargo-mutants 26.0.0"))
elif "--list" in args and "--json" in args:
    print(json.dumps([m["record"] for m in scenario["mutants"]]))
elif "--list" in args:
    print("\n".join(m["name"] for m in scenario["mutants"]))
else:
    json.dump(args, open(os.environ["FAKE_ARGV"], "w"))
    out = args[args.index("--output") + 1]
    if scenario.get("write", True):
        os.makedirs(os.path.join(out, "mutants.out"))
        records = [{"scenario": "Baseline", "summary": "Success", "phase_results": []}]
        totals = {"caught": 0, "missed": 0, "timeout": 0, "unviable": 0, "success": 0}
        names = {"CaughtMutant": "caught", "MissedMutant": "missed", "Timeout": "timeout",
                 "Unviable": "unviable"}
        for m in scenario["mutants"]:
            if m.get("summary"):
                records.append({"scenario": {"Mutant": m["record"]}, "summary": m["summary"],
                                "phase_results": [{"phase": "Test", "duration": 0.25}]})
                if m["summary"] in names:
                    totals[names[m["summary"]]] += 1
        totals["total_mutants"] = sum(1 for m in scenario["mutants"] if m.get("summary"))
        totals.update(scenario.get("totals", {}))
        with open(os.path.join(out, "mutants.out", "outcomes.json"), "w") as handle:
            json.dump({"outcomes": records, **totals, "cargo_mutants_version": "26.0.0"}, handle)
    if scenario.get("hang"):
        time.sleep(300)
    sys.exit(scenario["exit"])
'''


def rust_mutant(line, column, replacement, summary):
    """One mutant in cargo-mutants 26.0.0's `--list --json` record form."""
    record = {"package": "probe", "file": "src/lib.rs", "genre": "BinaryOperator",
              "replacement": replacement,
              "function": {"function_name": "f", "return_type": "-> bool",
                           "span": {"start": {"line": line, "column": 1}, "end": {"line": line, "column": 40}}},
              "span": {"start": {"line": line, "column": column}, "end": {"line": line, "column": column + 1}}}
    return {"name": f"src/lib.rs:{line}:{column}: replace < with {replacement} in f",
            "record": record, "summary": summary}


FOUR = [rust_mutant(1, 30, "==", "CaughtMutant"), rust_mutant(2, 30, "<=", "MissedMutant"),
        rust_mutant(3, 30, ">", "Timeout"), rust_mutant(4, 30, "Default::default()", "Unviable")]


class RustRunTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.repo = Path(directory.name) / "repo"
        self.repo.mkdir()
        lib = "".join(f"pub fn f{i}(x: u32) -> bool {{ x < {i} }}\n" for i in range(1, 5))
        self.base = commit_change(self.repo, {"src/lib.rs": "\n"}, {"src/lib.rs": lib})
        self.fake = Path(directory.name) / "cargo-mutants"
        self.fake.write_text(f"#!{sys.executable}\n{FAKE_CARGO_MUTANTS}")
        self.fake.chmod(0o755)
        self.argv = Path(directory.name) / "argv.json"
        self.scenario = Path(directory.name) / "scenario.json"
        self.calls = Path(directory.name) / "calls.jsonl"

    def run_tool(self, scenario, *extra, test=("cargo", "test", "-p", "probe", "--", "--include-ignored")):
        self.scenario.write_text(json.dumps(scenario))
        env = scratch_env(self.repo.parent, FAKE_SCENARIO=str(self.scenario), FAKE_ARGV=str(self.argv),
                          FAKE_CALLS=str(self.calls))
        return subprocess.run([sys.executable, str(TOOL), "--base", self.base, "--root", str(self.repo), "--lang",
                               "rust", "--cargo-mutants", str(self.fake), *extra, "--", *test],
                              cwd=self.repo, env=env, capture_output=True, text=True, timeout=120)

    def test_outcomes_map_exactly_and_binary_arguments_follow_the_separator(self):
        result = self.run_tool({"mutants": FOUR, "exit": 3})
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertEqual({line: outcome for (_, line, _), outcome in rows(result.stdout).items()},
                         {1: "killed", 2: "survived", 3: "timeout", 4: "unviable"})
        argv = json.loads(self.argv.read_text())
        self.assertEqual(argv[-3:], ["--", "--", "--include-ignored"])
        self.assertEqual(argv[argv.index("--test-package") + 1], "probe")
        self.assertNotIn("--minimum-test-timeout", argv)

    def test_outcomes_that_do_not_add_up_are_tool_errors(self):
        cases = {
            "unknown summary": {"mutants": [rust_mutant(1, 30, "==", "Failure")], "exit": 0,
                                "totals": {"unviable": 1}},
            "exit status hides a missed mutant": {"mutants": FOUR[1:2], "exit": 0},
            "totals disagree": {"mutants": FOUR[1:2], "exit": 2, "totals": {"missed": 0}},
            "finished without a listed mutant": {
                "mutants": [FOUR[0], {**FOUR[1], "summary": None}], "exit": 0},
            "baseline failed": {"mutants": FOUR, "exit": 4},
            "no outcomes written": {"mutants": FOUR[:1], "exit": 0, "write": False},
            "other version": {"mutants": FOUR, "exit": 3, "version": "cargo-mutants 25.3.1"},
        }
        for name, scenario in cases.items():
            with self.subTest(name):
                result = self.run_tool(scenario)
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)

    def test_reused_log_dir_never_supplies_outcomes(self):
        logs = self.repo.parent / "logs"
        first = self.run_tool({"mutants": FOUR[:1], "exit": 0}, "--log-dir", str(logs))
        self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
        second = self.run_tool({"mutants": FOUR[:1], "exit": 0, "write": False}, "--log-dir", str(logs))
        self.assertEqual(second.returncode, 2, second.stdout + second.stderr)

    def test_budget_stop_leaves_unfinished_mutants_not_run(self):
        scenario = {"mutants": [FOUR[0], {**FOUR[2], "summary": None}], "exit": 0, "hang": True}
        result = self.run_tool(scenario, "--budget-seconds", "3", "--stop-grace", "5")
        self.assertEqual(result.returncode, 3, result.stdout + result.stderr)
        self.assertEqual({line: outcome for (_, line, _), outcome in rows(result.stdout).items()},
                         {1: "killed", 3: "not-run"})

    def test_only_test_files_changed_runs_nothing(self):
        (self.repo / "tests").mkdir()
        (self.repo / "tests" / "probe.rs").write_text("fn t() { assert!(1 < 2); }\n")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-qm", "test only")
        head = subprocess.run(["git", "rev-parse", "HEAD~1"], cwd=self.repo, check=True,
                              capture_output=True, text=True).stdout.strip()
        self.base = head
        result = self.run_tool({"mutants": FOUR, "exit": 3})
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertFalse(self.calls.exists())

    def test_shell_test_command_is_refused(self):
        self.scenario.write_text(json.dumps({"mutants": FOUR, "exit": 3}))
        env = scratch_env(self.repo.parent, FAKE_SCENARIO=str(self.scenario), FAKE_ARGV=str(self.argv),
                          FAKE_CALLS=str(self.calls))
        result = subprocess.run([sys.executable, str(TOOL), "--base", self.base, "--root", str(self.repo), "--lang",
                                 "rust", "--cargo-mutants", str(self.fake), "--test", "cargo test -p probe"],
                                cwd=self.repo, env=env, capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertFalse(self.argv.exists())


class ProjectScopeTests(unittest.TestCase):
    """A run from a project directory below the repository root sees only that project's changes, by
    paths relative to it."""

    def test_paths_and_added_lines_are_relative_to_the_project_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            base = commit_change(repo, {"project/prog.cpp": BASE, "sibling/other.cpp": BASE},
                                 {"project/prog.cpp": BASE + BOUNDARY, "sibling/other.cpp": BASE + BOUNDARY})
            project = repo / "project"
            self.assertEqual(mutate_diff.select_files(project, base, "native", []), ("native", ["prog.cpp"]))
            added = mutate_diff.added_lines(project, base, ["prog.cpp"])
            self.assertEqual(sorted(added), ["prog.cpp"])
            self.assertEqual(added["prog.cpp"], {BASE.count("\n") + 1})

    def test_the_default_root_is_the_project_the_tool_belongs_to(self):
        for directory in (ROOT.parent, Path(tempfile.gettempdir())):
            with self.subTest(cwd=directory), contextlib.chdir(directory):
                args, _ = mutate_diff.parse(["--base", "HEAD", "--", "true"])
                self.assertEqual(args.root, ROOT)

    def test_a_rust_run_from_the_repository_root_diffs_only_the_project_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            repo = work / "repo"
            repo.mkdir()
            lib = "".join(f"pub fn f{i}(x: u32) -> bool {{ x < {i} }}\n" for i in range(1, 5))
            base = commit_change(repo, {"project/src/lib.rs": "\n", "sibling/src/lib.rs": "\n"},
                                 {"project/src/lib.rs": lib, "sibling/src/lib.rs": lib})
            fake = work / "cargo-mutants"
            fake.write_text(f"#!{sys.executable}\n{FAKE_CARGO_MUTANTS}")
            fake.chmod(0o755)
            scenario, seen = work / "scenario.json", work / "diffs.jsonl"
            scenario.write_text(json.dumps({"mutants": FOUR[:1], "exit": 0}))
            env = scratch_env(work, FAKE_SCENARIO=str(scenario), FAKE_ARGV=str(work / "argv.json"),
                              FAKE_CALLS=str(work / "calls.jsonl"), FAKE_DIFF=str(seen))
            result = subprocess.run([sys.executable, str(TOOL), "--base", base, "--root", str(repo / "project"),
                                     "--lang", "rust", "--cargo-mutants", str(fake), "--", "cargo", "test", "-p",
                                     "probe"], cwd=repo, env=env, capture_output=True, text=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            records = [json.loads(line) for line in seen.read_text().splitlines()]
            self.assertTrue(records, "cargo-mutants never received a diff")
            for record in records:
                self.assertEqual(Path(record["cwd"]).resolve(), (repo / "project").resolve())
                self.assertIn("+++ b/src/lib.rs\n", record["diff"])
                self.assertNotIn("project/", record["diff"])
                self.assertNotIn("sibling", record["diff"])


if __name__ == "__main__":
    unittest.main()
