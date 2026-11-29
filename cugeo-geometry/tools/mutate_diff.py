#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run mutation checks on the lines a change adds, and report each mutant.

Kind: an opt-in check an author or reviewer runs on demand; no gate runs it.
It owns the native text mutator below, the driver that runs native and Python
mutants, and the dispatch to cargo-mutants; not the tests it runs. Linux only:
it finds the processes it owns through /proc.

    uv run --group mutation python tools/mutate_diff.py --base REV [--root DIR] \
        [--lang auto|rust|python|native] [--paths GLOB ...] [--build CMD] \
        [--budget-seconds N] [--max-mutants N] [--timeout-factor F] \
        [--min-timeout S] [--stop-grace S] [--report FILE] [--log-dir DIR] \
        (--test CMD | -- TEST ARGV ...)

It reads the project directory it belongs to, wherever it runs from, or the
directory `--root` names, which a git checkout must hold: paths are relative
to that root, only files under it are mutated, and commands run there. Mutated
lines are the lines `git diff -U0 REV` adds to the working tree, in the files
of one language. Test files (a `tests` path component, `test_*.py`,
`*_test.*`) are mutated only when `--paths` selects them. `--test CMD` and
`--build CMD` run through `sh -c`; a test given after `--` runs as that argv,
without a shell. The baseline and every mutant run the same command,
environment and working directory.

- **Native** (`.c .cc .cpp .cxx .cu .cuh .h .hpp .inc`): this file's mutator.
  On code outside comments, string and character literals and preprocessor
  lines (backslash-newline continuations included) it applies one mutation at
  a time: `<`/`<=`, `>`/`>=`, `==`/`!=` and `&&`/`||` with whitespace on both
  sides, except a `<` and the `>` that closes it on the same line with no `;`,
  `{`, `}`, `?`, `&&` or `||` between them outside parentheses (template
  brackets, so `f(a < b, c > d)` is left alone too); `true`/`false`; integer
  literal 0 to 1, 1 to 0, n to n + 1; and deletion of a one-line expression
  statement that is a call (`f(x);`, `a.b->c(x);`, `k<<<g, b>>>(x);`), never a
  declaration, assignment or `return`. `--build` runs after each mutation.
- **Python** (`.py`): cosmic-ray 8.7.0's operators (the `mutation` dependency
  group) enumerate the mutants, `cr-filter-git` keeps those on added lines, and
  this file's driver applies and tests each one, as for native. `--build` is
  refused. Python has no `unviable` outcome: a mutant that does not import
  fails its test. Every command runs with `PYTHONDONTWRITEBYTECODE=1` and
  `PYTHONPYCACHEPREFIX` set to a new empty directory, removed when the command
  ends, in place of any prefix the caller's environment sets. An interpreter
  that takes its cache prefix from that environment therefore compiles each
  target from the source on disk for the baseline and every mutant, and
  writes no bytecode beside a target or into the caller's prefix that a later
  import of the restored source could load. A command that sets its own cache
  prefix (`-X pycache_prefix`) is outside this.
- **Rust** (`.rs`): cargo-mutants 26.0.0 `--in-diff`, in its own copy of the
  tree; another version is refused. The test command is argv after `--`, of
  the form `cargo test [-p PKG] [ARGS] [-- BIN ARGS]`: `-p` becomes
  `--test-package`, ARGS become `--cargo-test-arg`, BIN ARGS reach the test
  binaries. A test marked `#[ignore]` runs only with `-- --include-ignored`.
  `--test` and `--build` are refused. cargo-mutants runs its baseline and
  mutants itself, in random order (`--shuffle`). It comes from
  `--cargo-mutants`, else `build/tools/cargo-mutants/bin/cargo-mutants`, else
  PATH.

Order: native and Python mutants are ordered by position on a line, and every
line's k-th mutant runs before any line's (k+1)-th, so `--max-mutants` and the
budget spread over the change. For Rust, `--max-mutants` takes the first N in
that order.

Execution: each target file must be clean in git. The baseline build and test
must pass. Each mutant's test runs with a limit of `--timeout-factor` (3) times
the baseline test time, at least `--min-timeout` seconds (20, the floor
cargo-mutants also uses; for Rust the option is passed on only when given).
Native and Python mutants are written in place, one at a time. After each one
every process the run started is stopped, then each target is rewritten and
checked against its original SHA-256. A native run that built a mutant
rebuilds the restored sources on every exit, interrupted or not, within
`--timeout-factor` times its longest build and at least `--min-timeout`; that
rebuild is outside the budget.

Signals: SIGINT, SIGTERM, SIGHUP and SIGQUIT only record that one arrived; the
run then stops what it is running, restores the targets, rebuilds a native
build tree that built a mutant, and exits 2.
SIGKILL leaves the mutant in place: the refusal of dirty targets makes it
visible to `git status`, and `git checkout -- FILE` recovers it.

Processes: every command runs in its own session with a per-run marker in its
environment. A command that times out or is interrupted gets SIGINT, then
SIGTERM, then SIGKILL on its process group, each after `--stop-grace` (30)
seconds; cargo-mutants removes its scratch copies only on SIGINT. A further
signal skips the rest of the current grace and never cancels the escalation.
After every command, however it ended, each live process that carries the
marker, in any session, gets SIGKILL, before any target is restored.

Budget: when `--budget-seconds` (1800) runs out no further mutant starts. A
mutant whose build or test the budget cut is `not-run`; cargo-mutants is
stopped and the mutants it did not finish are `not-run`. The baseline is
outside the budget.

Outcomes: `killed` (the test failed), `survived` (it passed), `timeout` (it
exceeded its limit), `unviable` (the mutant did not build), `not-run`. A
timeout counts as detected, as in cargo-mutants and cosmic-ray: with a limit
of three times the baseline and a 20 s floor, a mutant that times out almost
always loops or deadlocks, which the test observed; the report lists it apart
from `killed` so a reader can rerun one that only ran slowly. A build or test
that cannot be launched (an OS error, or exit status 126 or 127, the shell's
"cannot execute" and "not found") is a tool error, never an outcome. For Rust, cargo-mutants' `CaughtMutant`,
`MissedMutant`, `Timeout` and `Unviable` map to `killed`, `survived`,
`timeout` and `unviable`; any other summary, a mutant it did not list, totals
in `outcomes.json` that differ from its outcomes, or, for a finished run, an
exit status other than 3 with timeouts, else 2 with missed mutants, else 0, or
a selected mutant without an outcome, is a tool error. A run that wrote no
`outcomes.json` leaves every mutant `not-run`.

Report: one row per mutant: file:line, mutation, outcome, seconds; printed,
and written as Markdown with `--report`. Logs go to a new directory for each
run, under `--log-dir` when given and kept; otherwise a temporary directory
that is removed unless the run exits 2, when stderr names it.

Exit status:
- 0: at least one mutant was generated, every one ran to `killed`, `timeout`
  or `unviable`, and none survived.
- 1: a mutant survived.
- 2: a tool error, a failed baseline, a refused or missing target, no mutant
  on the changed lines, no mutant run, an unwritable report, or an
  interruption.
- 3: no mutant survived, but some are `not-run` (budget or `--max-mutants`).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import tokenize
from typing import Any, Callable, Sequence

from project_root import ROOT, checkout_prefix

NATIVE_SUFFIXES = {".c", ".cc", ".cpp", ".cxx", ".cu", ".cuh", ".h", ".hpp", ".inc"}
LANGUAGES = {"rust": {".rs"}, "python": {".py"}, "native": NATIVE_SUFFIXES}
OUTCOMES = ("killed", "survived", "timeout", "unviable", "not-run")
DEFAULT_CARGO_MUTANTS = Path("build/tools/cargo-mutants/bin/cargo-mutants")
CARGO_MUTANTS_VERSION = "26.0.0"
DEFAULT_MIN_TIMEOUT = 20.0
STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT)
LAUNCH_FAILURES = (126, 127)
RUST_OUTCOMES = {"CaughtMutant": "killed", "MissedMutant": "survived", "Timeout": "timeout",
                 "Unviable": "unviable"}
RUST_TOTALS = {"CaughtMutant": "caught", "MissedMutant": "missed", "Timeout": "timeout",
               "Unviable": "unviable"}


class ToolError(Exception):
    """A condition that ends the run with exit status 2."""


class Interrupted(BaseException):
    """A stop signal arrived; unwinds through the restoring `finally` blocks."""


@dataclass
class Mutant:
    path: str
    line: int
    description: str
    outcome: str = "not-run"
    seconds: float | None = None
    column: int = 0
    old: str = ""
    new: str = ""
    spec: Any = None


@dataclass
class Run:
    language: str
    mutants: list[Mutant] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass
class Command:
    argv: list[str] | None
    shell: str | None

    def text(self) -> str:
        return self.shell if self.shell is not None else shlex.join(self.argv or [])


# ---------------------------------------------------------------- processes

class Launcher:
    """Runs commands as processes this run owns, and stops every one of them.

    `on_signal` is the handler for STOP_SIGNALS: it only counts the signal, so
    no exception can land between writing a mutant and restoring its file.
    Waits poll the count, stop what they started and raise Interrupted.
    With `fresh_pycache`, each command's `PYTHONPYCACHEPREFIX` is a new empty
    directory, removed after its processes are stopped.
    """

    def __init__(self, grace: float):
        self.grace = grace
        self.env: dict[str, str] = {}
        self.marker = f"CUGEO_MUTATE_DIFF_{os.getpid()}_{secrets.token_hex(6)}"
        self.signals = 0
        self.signal_name = ""
        self.fresh_pycache = False

    def on_signal(self, signum, _frame) -> None:
        self.signals += 1
        self.signal_name = signal.Signals(signum).name

    def checkpoint(self) -> None:
        """Raises Interrupted once a stop signal has arrived."""
        if self.signals:
            raise Interrupted(self.signal_name)

    def run(self, command: Command, cwd: Path, timeout: float | None,
            log: Path | None = None, cleanup: bool = False) -> tuple[int | None, float]:
        """Runs `command` in its own session; returns (status, seconds).

        Status is None when `timeout` expired. Every process the command left
        is stopped before this returns or raises. Raises Interrupted on a stop
        signal (for `cleanup`, only on one that arrives after the start),
        ToolError when the command cannot be launched or `timeout` is not
        positive.
        """
        if timeout is not None and timeout <= 0:
            raise ToolError(f"no time left to run {command.text()}")
        if not cleanup:
            self.checkpoint()
        allowed = self.signals if cleanup else 0
        env = {**os.environ, **self.env, self.marker: "1"}
        pycache = None
        sink = subprocess.DEVNULL
        try:
            if self.fresh_pycache:
                pycache = Path(tempfile.mkdtemp(prefix="mutate-diff-pycache-"))
                env["PYTHONPYCACHEPREFIX"] = str(pycache)
            start = time.monotonic()
            if log:
                sink = open(log, "ab")
            # A shell cannot install an INT trap when exec inherits SIG_IGN.
            reset_sigint = None
            if signal.getsignal(signal.SIGINT) == signal.SIG_IGN:
                reset_sigint = lambda: signal.signal(signal.SIGINT, signal.SIG_DFL)
            try:
                proc = subprocess.Popen(
                    command.argv if command.argv is not None else ["sh", "-c", command.shell],
                    cwd=cwd, env=env, stdout=sink, stderr=subprocess.STDOUT,
                    start_new_session=True, preexec_fn=reset_sigint)
            except (OSError, subprocess.SubprocessError) as error:
                raise ToolError(f"cannot launch {command.text()}: {error}") from error
            interrupted = False
            try:
                while proc.poll() is None:
                    if self.signals > allowed:
                        interrupted = True
                        break
                    if timeout is not None and time.monotonic() - start >= timeout:
                        break
                    time.sleep(0.02)
            except BaseException:
                self.stop(proc)
                raise
            if proc.returncode is None:
                self.stop(proc)
                if interrupted:
                    raise Interrupted(self.signal_name)
                return None, time.monotonic() - start
            self.sweep()
        finally:
            if sink is not subprocess.DEVNULL:
                sink.close()
            if pycache:
                shutil.rmtree(pycache)
        if proc.returncode in LAUNCH_FAILURES:
            raise ToolError(f"cannot launch {command.text()}: exit status {proc.returncode}"
                            + (f"; see {log}" if log else ""))
        return proc.returncode, time.monotonic() - start

    def stop(self, proc: subprocess.Popen) -> None:
        """Escalates SIGINT, SIGTERM, SIGKILL on `proc`'s group, then sweeps."""
        for sig in (signal.SIGINT, signal.SIGTERM):
            _kill_group(proc.pid, sig)
            if self._exited(proc):
                break
        _kill_group(proc.pid, signal.SIGKILL)
        proc.wait()
        self.sweep()

    def _exited(self, proc: subprocess.Popen) -> bool:
        """Waits up to the grace for `proc`; a further stop signal ends the wait early."""
        end = time.monotonic() + self.grace
        seen = self.signals
        while proc.poll() is None:
            if time.monotonic() >= end or self.signals > seen:
                return False
            time.sleep(0.02)
        return True

    def owned(self) -> list[int]:
        """Lists the live processes whose environment carries this run's marker."""
        token = (self.marker + "=").encode()
        found = []
        for entry in os.scandir("/proc"):
            if not entry.name.isdigit() or int(entry.name) == os.getpid():
                continue
            try:
                with open(f"/proc/{entry.name}/environ", "rb") as handle:
                    environ = handle.read()
            except OSError:  # fail-open-ok: a process that exited during the /proc scan owns nothing
                continue
            if any(item.startswith(token) for item in environ.split(b"\0")):
                found.append(int(entry.name))
        return found

    def sweep(self, patience: float = 10.0) -> None:
        """Sends SIGKILL to every owned process until none is left."""
        end = time.monotonic() + patience
        while pids := self.owned():
            if time.monotonic() >= end:
                raise ToolError(f"processes {pids} outlived SIGKILL")
            for pid in pids:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:  # fail-open-ok: exited before the signal; the next scan rechecks
                    pass
            time.sleep(0.02)


def _kill_group(pgid: int, sig: int) -> None:
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError):  # fail-open-ok: sweep() kills and raises on any survivor
        pass


def git(root: Path, *args: str) -> str:
    result = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)
    if result.returncode != 0:
        raise ToolError(f"git {' '.join(args)}: {result.stderr.strip()}")
    return result.stdout


# --------------------------------------------------------------- diff scope

def added_lines(root: Path, base: str, paths: Sequence[str]) -> dict[str, set[int]]:
    """Maps each path to the 1-based working-tree lines `git diff -U0 base` adds."""
    if not paths:
        return {}
    text = git(root, "diff", "--relative", "-U0", "--no-renames", "--no-color", base, "--", *paths)
    hunk = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
    lines: dict[str, set[int]] = {}
    current = None
    for row in text.splitlines():
        if row.startswith("+++ "):
            current = row[6:] if row.startswith("+++ b/") else None
        elif row.startswith("@@") and current is not None:
            match = hunk.match(row)
            if match:
                start, count = int(match.group(1)), int(match.group(2) or "1")
                lines.setdefault(current, set()).update(range(start, start + count))
    return {path: rows for path, rows in lines.items() if rows}


def is_test_path(path: str) -> bool:
    parts = Path(path).parts
    name = parts[-1]
    stem = Path(name).stem
    return "tests" in parts[:-1] or name.startswith("test_") or stem.endswith("_test")


def select_files(root: Path, base: str, language: str | None,
                 globs: Sequence[str]) -> tuple[str, list[str]]:
    changed = [p for p in git(root, "diff", "--relative", "--name-only", "--no-renames", "--diff-filter=AM",
                              base, "--").splitlines() if p]
    if globs:
        changed = [p for p in changed if any(fnmatch.fnmatch(p, g) for g in globs)]
    else:
        changed = [p for p in changed if not is_test_path(p)]
    by_language = {lang: [p for p in changed if Path(p).suffix in suffixes]
                   for lang, suffixes in LANGUAGES.items()}
    if language is None:
        present = [lang for lang, files in by_language.items() if files]
        if len(present) > 1:
            raise ToolError(f"the diff changes {', '.join(present)} files; pass --lang or --paths")
        language = present[0] if present else "native"
    return language, by_language[language]


def require_clean(root: Path, files: Sequence[str]) -> None:
    dirty = git(root, "status", "--porcelain", "--", *files).splitlines()
    if dirty:
        raise ToolError("target files must be clean in git; commit or stash: "
                        + ", ".join(row[3:] for row in dirty))


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Originals:
    """Holds each target's bytes; `restore` rewrites and verifies them."""

    def __init__(self, root: Path, files: Sequence[str]):
        self.root = root
        self.data = {f: (root / f).read_bytes() for f in files}
        self.digest = {f: sha256(b) for f, b in self.data.items()}

    def restore(self) -> list[str]:
        """Rewrites changed targets; returns those still differing from their SHA-256."""
        failed = []
        for name, data in self.data.items():
            path = self.root / name
            if not path.exists() or sha256(path.read_bytes()) != self.digest[name]:
                path.write_bytes(data)
            if sha256(path.read_bytes()) != self.digest[name]:
                failed.append(name)
        return failed


# ------------------------------------------------------------ native mutator

def code_lines(text: str) -> list[str]:
    """Returns the lines of C/C++/CUDA `text` with everything but code blanked.

    Comments, string, character and raw string literals, and preprocessor lines
    with their continuations become spaces. Every character keeps its line and
    column: newlines inside a literal or a continued comment stay.
    """
    out = list(text)
    n = len(text)

    def blank(begin: int, end: int) -> None:
        for k in range(begin, end):
            if text[k] != "\n":
                out[k] = " "

    def spliced(k: int) -> bool:
        return k > 0 and text[k - 1] == "\\"

    i = 0
    line_start = True
    in_directive = False
    while i < n:
        c = text[i]
        if c == "\n":
            if not (in_directive and spliced(i)):
                in_directive = False
            line_start = True
            i += 1
            continue
        if in_directive:
            out[i] = " "
            i += 1
            continue
        if line_start and not c.isspace():
            line_start = False
            if c == "#":
                in_directive = True
                continue
        if text.startswith("//", i):
            j = i
            while j < n and not (text[j] == "\n" and not spliced(j)):
                j += 1
            blank(i, j)
            i = j
            continue
        if text.startswith("/*", i):
            j = text.find("*/", i + 2)
            j = n if j < 0 else j + 2
            blank(i, j)
            i = j
            continue
        raw = re.match(r'(?:u8|[uUL])?R"([^()\\\s]{0,16})\(', text[i:i + 24])
        if raw and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")):
            end = text.find(")" + raw.group(1) + '"', i + raw.end())
            j = n if end < 0 else end + len(raw.group(1)) + 2
            blank(i, j)
            i = j
            continue
        if c == "'" and i > 0 and text[i - 1].isalnum() and i + 1 < n and text[i + 1].isalnum():
            prev = re.search(r"[\w']+$", text[max(0, i - 32):i])
            if prev and prev.group(0)[0].isdigit():
                i += 1
                continue
        if c in "\"'":
            j = i + 1
            while j < n and text[j] != c and text[j] != "\n":
                j += 2 if text[j] == "\\" else 1
            j = min(j + 1, n)
            blank(i, j)
            i = j
            continue
        i += 1
    return "".join(out).split("\n")


_SWAPS = {"<": "<=", "<=": "<", ">": ">=", ">=": ">", "==": "!=", "!=": "==",
          "&&": "||", "||": "&&"}
_OPERATOR = re.compile(r"(?<![<>=!&|+\-*/%^~])(<=|>=|==|!=|&&|\|\||<|>)(?![<>=&|])")
_BRACKET_TOKEN = re.compile(r"<=>|<<=|>>=|->|<<|>>|<=|>=|&&|\|\||[<>()\[\]{};?]")
_BOOLEAN = re.compile(r"\b(true|false)\b")
_INTEGER = re.compile(r"(?<![\w.'])(\d+)([uUlLzZ]*)(?![\w.'])")
_CALLEE = re.compile(
    r"^(?:::)?[A-Za-z_]\w*(?:\s*(?:::|\.|->)\s*~?[A-Za-z_]\w*|<[^;(){}]*>)*\s*(?:<<<[^;]*>>>)?\s*\(")
_NOT_CALLS = {"if", "while", "for", "switch", "return", "sizeof", "static_assert", "decltype",
              "alignof", "alignas", "catch", "do", "else", "case", "throw", "co_return",
              "co_yield", "new", "delete", "using", "typedef", "template", "noexcept"}


def template_brackets(code: str) -> set[int]:
    """Columns of each `<` in `code` and the `>` that closes it as a template bracket.

    A `<` is closed by the first `>` at its nesting depth, outside parentheses,
    with no `;`, `{`, `}` between them and no `?`, `&&` or `||` outside
    parentheses; `>>` closes two levels. Otherwise the `<` is a comparison.
    """
    tokens = [(m.start(), m.group(0)) for m in _BRACKET_TOKEN.finditer(code)]
    marked: set[int] = set()
    for index, (start, token) in enumerate(tokens):
        if token != "<":
            continue
        depth, parens = 1, 0
        for position, other in tokens[index + 1:]:
            if other in (";", "{", "}") or (parens == 0 and other in ("?", "&&", "||")):
                break
            if other in ("(", "["):
                parens += 1
            elif other in (")", "]"):
                parens -= 1
                if parens < 0:
                    break
            elif parens == 0 and other == "<":
                depth += 1
            elif parens == 0 and other == ">":
                depth -= 1
                if depth == 0:
                    marked.update((start, position))
                    break
            elif parens == 0 and other == ">>":
                if depth < 2:
                    break
                depth -= 2
                if depth == 0:
                    marked.update((start, position + 1))
                    break
    return marked


def _closing_paren(code: str, open_at: int) -> int:
    depth = 0
    for k in range(open_at, len(code)):
        if code[k] == "(":
            depth += 1
        elif code[k] == ")":
            depth -= 1
            if depth == 0:
                return k
    return -1


def native_mutants(path: str, text: str, lines: set[int]) -> list[Mutant]:
    """Lists the native mutants of `text` on the 1-based `lines`, by line and column."""
    code = code_lines(text)
    source = text.split("\n")
    found: list[Mutant] = []
    for number in sorted(lines):
        if number > len(code):
            continue
        c = code[number - 1]
        brackets = template_brackets(c)
        here: list[tuple[int, str, str, str]] = []
        for m in _OPERATOR.finditer(c):
            start, end = m.span(1)
            if (start > 0 and end < len(c) and c[start - 1].isspace() and c[end].isspace()
                    and start not in brackets):
                here.append((start, m.group(1), _SWAPS[m.group(1)], "operator"))
        for m in _BOOLEAN.finditer(c):
            here.append((m.start(1), m.group(1), "false" if m.group(1) == "true" else "true", "boolean"))
        for m in _INTEGER.finditer(c):
            value = int(m.group(1))
            new = {0: "1", 1: "0"}.get(value, str(value + 1))
            here.append((m.start(1), m.group(1), new, "literal"))
        stripped = c.strip()
        callee = _CALLEE.match(stripped)
        if (callee and stripped.endswith(";")
                and re.match(r"[A-Za-z_]\w*", stripped.lstrip(":")).group(0) not in _NOT_CALLS
                and _closing_paren(stripped, callee.end() - 1) == len(stripped.rstrip(";").rstrip()) - 1):
            start = len(c) - len(c.lstrip())
            here.append((start, source[number - 1][start:start + len(stripped)], ";", "delete"))
        for column, old, new, kind in sorted(here, key=lambda t: t[0]):
            shown = "delete statement" if kind == "delete" else f"{old} -> {new}"
            found.append(Mutant(path, number, f"{shown} @{column + 1}", column=column, old=old, new=new))
    return found


def spread(mutants: list[Mutant]) -> list[Mutant]:
    """Orders mutants so every line's k-th mutant precedes any line's (k+1)-th."""
    rank: dict[tuple[str, int], int] = {}
    keyed = []
    for index, m in enumerate(mutants):
        r = rank.get((m.path, m.line), 0)
        rank[(m.path, m.line)] = r + 1
        keyed.append((r, index, m))
    return [m for _, _, m in sorted(keyed, key=lambda t: (t[0], t[1]))]


def apply_mutant(original: str, m: Mutant) -> str:
    rows = original.split("\n")
    row = rows[m.line - 1]
    if row[m.column:m.column + len(m.old)] != m.old:
        raise ToolError(f"{m.path}:{m.line}: mutant {m.description} does not match the source")
    rows[m.line - 1] = row[:m.column] + m.new + row[m.column + len(m.old):]
    return "\n".join(rows)


# ------------------------------------------------------------------- driver

def drive(args, root: Path, launcher: Launcher, result: Run, render: Callable[[Mutant], bytes],
          build: Command | None, test: Command, deadline: float, logs: Path) -> None:
    """Runs the baseline, then each mutant of `result` in order; sets each outcome."""
    min_timeout = DEFAULT_MIN_TIMEOUT if args.min_timeout is None else args.min_timeout
    originals = Originals(root, sorted({m.path for m in result.mutants}))
    build_seconds: list[float] = []
    built_mutant = False
    unwinding: BaseException | None = None
    try:
        if build:
            status, seconds = launcher.run(build, root, None, logs / "baseline-build.log")
            if status != 0:
                raise ToolError(f"baseline build failed with {status}; see {logs / 'baseline-build.log'}")
            build_seconds.append(seconds)
        status, baseline = launcher.run(test, root, None, logs / "baseline-test.log")
        if status != 0:
            raise ToolError(f"baseline test failed with {status}; see {logs / 'baseline-test.log'}")
        limit = max(args.timeout_factor * baseline, min_timeout)
        result.notes.append(f"baseline test {baseline:.1f}s; test timeout {limit:.1f}s")
        for index, m in enumerate(result.mutants):
            if args.max_mutants is not None and index >= args.max_mutants:
                break
            if deadline - time.monotonic() <= 0:
                result.notes.append("budget ran out; later mutants did not start")
                break
            log = logs / f"mutant-{index:04d}.log"
            start = time.monotonic()
            try:
                (root / m.path).write_bytes(render(m))
                if build:
                    built_mutant = True
                    status, seconds = launcher.run(build, root, deadline - time.monotonic(), log)
                    if status is None:
                        result.notes.append("budget ran out during a mutant build")
                        break
                    if status != 0:
                        m.outcome = "unviable"
                        continue
                    build_seconds.append(seconds)
                    if deadline - time.monotonic() <= 0:
                        result.notes.append("budget ran out after a mutant build")
                        break
                bound = min(limit, deadline - time.monotonic())
                status, _ = launcher.run(test, root, bound, log)
                if status is None and bound < limit:
                    result.notes.append("budget ran out during a mutant test")
                    break
                m.outcome = "timeout" if status is None else "survived" if status == 0 else "killed"
            finally:
                if m.outcome != "not-run":
                    m.seconds = time.monotonic() - start
                failed = originals.restore()
                if failed:
                    raise ToolError(f"restore failed for {', '.join(failed)}")
    except BaseException as error:
        unwinding = error
        raise
    finally:
        if built_mutant:
            try:
                rebuild(launcher, root, build, args.timeout_factor * max(build_seconds), min_timeout,
                        logs)
            except (ToolError, Interrupted) as error:
                if unwinding is None:
                    raise
                print(f"error: {error}", file=sys.stderr)


def rebuild(launcher: Launcher, root: Path, build: Command, limit: float, min_timeout: float,
            logs: Path) -> None:
    """Builds the restored sources within max(`limit`, `min_timeout`) seconds."""
    limit = max(limit, min_timeout)
    log = logs / "restore-build.log"
    status, _ = launcher.run(build, root, limit, log, cleanup=True)
    if status != 0:
        why = f"exceeded {limit:.0f}s" if status is None else f"failed with {status}"
        raise ToolError(f"the build of the restored sources {why}, so the build tree may hold a "
                        f"mutant; rerun `{build.text()}` (log: {log})")


# ------------------------------------------------------------------- native

def run_native(args, root: Path, files: list[str], test: Command, deadline: float,
               logs: Path, launcher: Launcher) -> Run:
    result = Run("native")
    scope = added_lines(root, args.base, files)
    texts = {f: (root / f).read_bytes().decode("utf-8") for f in scope}
    result.mutants = spread([m for f in sorted(scope) for m in native_mutants(f, texts[f], scope[f])])
    if result.mutants:
        drive(args, root, launcher, result,
              lambda m: apply_mutant(texts[m.path], m).encode("utf-8"),
              Command(None, args.build) if args.build else None, test, deadline, logs)
    return result


# ------------------------------------------------------------------- python

def run_python(args, root: Path, files: list[str], test: Command, deadline: float,
               logs: Path, launcher: Launcher) -> Run:
    if args.build:
        raise ToolError("--build is not used for Python")
    try:
        from cosmic_ray.mutating import mutate_code
        from cosmic_ray.plugins import get_operator
        from cosmic_ray.work_db import WorkDB, use_db
    except ImportError as error:
        raise ToolError(f"cosmic-ray is missing ({error}); run under `uv run --group mutation`")
    bindir = Path(sys.executable).parent
    tools = {name: shutil.which(name, path=str(bindir)) or shutil.which(name)
             for name in ("cosmic-ray", "cr-filter-git")}
    if not all(tools.values()):
        raise ToolError("cosmic-ray executables are missing; run under `uv run --group mutation`")
    result = Run("python")
    config, session = logs / "cosmic-ray.toml", logs / "cosmic-ray.sqlite"
    config.write_text(
        "[cosmic-ray]\n"
        f"module-path = {json.dumps(files)}\n"
        "timeout = 1.0\n"
        "excluded-modules = []\n"
        "test-command = \"false\"\n"
        "[cosmic-ray.distributor]\nname = \"local\"\n"
        f"[cosmic-ray.filters.git-filter]\nbranch = {json.dumps(args.base)}\n",
        encoding="utf-8")
    for step in ([tools["cosmic-ray"], "init", str(config), str(session), "--force"],
                 [tools["cr-filter-git"], "--config", str(config), str(session)]):
        status, _ = launcher.run(Command(step, None), root, None, logs / "cosmic-ray.log")
        if status != 0:
            raise ToolError(f"{Path(step[0]).name} failed; see {logs / 'cosmic-ray.log'}")
    with use_db(str(session), WorkDB.Mode.open) as db:
        pending = db.pending_work_items
    mutants = []
    for item in pending:
        if len(item.mutations) != 1:
            raise ToolError(f"cosmic-ray work item {item.job_id} holds {len(item.mutations)} mutations")
        spec = item.mutations[0]
        mutants.append(Mutant(str(spec.module_path), spec.start_pos[0],
                              f"{spec.operator_name}#{spec.occurrence} @{spec.start_pos[1] + 1}",
                              column=spec.start_pos[1], spec=spec))
    mutants.sort(key=lambda m: (m.path, m.line, m.column, m.spec.operator_name, m.spec.occurrence))
    result.mutants = spread(mutants)
    sources = {}
    for path in {m.path for m in mutants}:
        with tokenize.open(root / path) as handle:
            sources[path] = (handle.read(), handle.encoding)

    def render(m: Mutant) -> bytes:
        text, encoding = sources[m.path]
        operator = get_operator(m.spec.operator_name)(**m.spec.operator_args)
        mutated = mutate_code(text, operator, m.spec.occurrence)
        if mutated is None:
            raise ToolError(f"cosmic-ray cannot apply {m.description} to {m.path}")
        return mutated.encode(encoding)

    if result.mutants:
        drive(args, root, launcher, result, render, None, test, deadline, logs)
    return result


# --------------------------------------------------------------------- rust

def cargo_test_arguments(test: Command) -> tuple[list[str], list[str], list[str]]:
    """Splits `cargo test` argv into (packages, cargo test args, test binary args)."""
    if test.argv is None:
        raise ToolError("for Rust give the test command as argv after --; "
                        "cargo-mutants runs it without a shell")
    argv = test.argv
    if argv[:2] != ["cargo", "test"]:
        raise ToolError("for Rust the test command is `cargo test [-p PKG] [ARGS] [-- BIN ARGS]`")
    rest = argv[2:]
    binary: list[str] = []
    if "--" in rest:
        at = rest.index("--")
        rest, binary = rest[:at], rest[at + 1:]
    packages, cargo = [], []
    i = 0
    while i < len(rest):
        arg = rest[i]
        if arg in ("-p", "--package") and i + 1 < len(rest):
            packages.append(rest[i + 1])
            i += 2
            continue
        if arg.startswith("--package="):
            packages.append(arg.split("=", 1)[1])
        else:
            cargo.append(arg)
        i += 1
    return packages, cargo, binary


def _rust_key(record: dict) -> str:
    return json.dumps([record.get(k) for k in ("file", "span", "replacement", "genre")], sort_keys=True)


def _seconds(phases: list[dict]) -> float:
    total = 0.0
    for phase in phases:
        duration = phase.get("duration", 0)
        total += (duration.get("secs", 0) + duration.get("nanos", 0) / 1e9
                  if isinstance(duration, dict) else float(duration))
    return total


def rust_outcomes(listed: dict[str, Mutant], data: dict, status: int | None,
                  selected: Sequence[Mutant]) -> None:
    """Sets each listed mutant's outcome from cargo-mutants' `outcomes.json`.

    `status` is cargo-mutants' exit status, or None when the budget stopped it.
    Raises ToolError on any record, total or status that the outcomes do not
    explain, and, for a finished run, on a selected mutant without an outcome.
    """
    seen = {summary: 0 for summary in RUST_OUTCOMES}
    try:
        for record in data["outcomes"]:
            scenario, summary = record["scenario"], record["summary"]
            if scenario == "Baseline":
                if summary != "Success":
                    raise ToolError(f"cargo-mutants baseline ended {summary}")
                continue
            if not isinstance(scenario, dict) or list(scenario) != ["Mutant"]:
                raise ToolError(f"cargo-mutants reported an unknown scenario {scenario!r}")
            m = listed.get(_rust_key(scenario["Mutant"]))
            if m is None:
                raise ToolError("cargo-mutants reported a mutant it did not list")
            if m.outcome != "not-run":
                raise ToolError(f"cargo-mutants reported {m.path}:{m.line} twice")
            if summary not in RUST_OUTCOMES:
                raise ToolError(f"cargo-mutants reported the unknown summary {summary!r}")
            m.outcome = RUST_OUTCOMES[summary]
            m.seconds = _seconds(record.get("phase_results", []))
            seen[summary] += 1
        totals = {name: data[name] for name in (*RUST_TOTALS.values(), "success", "total_mutants")}
    except (KeyError, TypeError) as error:
        raise ToolError(f"outcomes.json does not follow cargo-mutants {CARGO_MUTANTS_VERSION}: {error!r}")
    expected = {RUST_TOTALS[s]: count for s, count in seen.items()}
    expected.update(success=0, total_mutants=sum(seen.values()))
    if totals != expected:
        raise ToolError(f"outcomes.json totals {totals} differ from its outcomes {expected}")
    if status is None:
        return
    exit_expected = 3 if seen["Timeout"] else 2 if seen["MissedMutant"] else 0
    if status != exit_expected:
        raise ToolError(f"cargo-mutants exited {status}, but its outcomes imply {exit_expected}")
    missing = [m for m in selected if m.outcome == "not-run"]
    if missing:
        raise ToolError(f"cargo-mutants finished without testing {len(missing)} selected mutants")


def run_rust(args, root: Path, files: list[str], test: Command, deadline: float,
             logs: Path, launcher: Launcher) -> Run:
    result = Run("rust")
    if args.build:
        raise ToolError("--build is not used for Rust; cargo-mutants builds each mutant")
    packages, cargo_args, binary_args = cargo_test_arguments(test)
    tool = args.cargo_mutants or (root / DEFAULT_CARGO_MUTANTS)
    if not Path(tool).exists():
        tool = shutil.which("cargo-mutants")
    if not tool:
        raise ToolError("cargo-mutants is missing; see tools/AGENTS.md \"Mutation runs\" for the install")
    version = subprocess.run([str(tool), "mutants", "--version"], cwd=root, capture_output=True,
                             text=True).stdout.strip()
    if version != f"cargo-mutants {CARGO_MUTANTS_VERSION}":
        raise ToolError(f"{tool} is {version!r}; cargo-mutants {CARGO_MUTANTS_VERSION} is required")
    diff = logs / "in.diff"
    diff.write_text(git(root, "diff", "--relative", "--no-renames", "--no-color", args.base, "--", *files),
                    encoding="utf-8")
    common = [str(tool), "mutants", "--in-diff", str(diff), "--colors", "never"]
    for package in packages:
        common += ["--test-package", package]
    for arg in cargo_args:
        common.append(f"--cargo-test-arg={arg}")
    common += list(args.tool_arg)
    listings = []
    for extra in (["--list"], ["--list", "--json"]):
        listing = subprocess.run(common + extra, cwd=root, capture_output=True, text=True)
        if listing.returncode != 0:
            raise ToolError(f"cargo-mutants --list failed: {listing.stderr.strip()[-2000:]}")
        listings.append(listing.stdout)
    names = [row for row in listings[0].splitlines() if row.strip()]
    records = json.loads(listings[1] or "[]")
    if len(names) != len(records):
        raise ToolError(f"cargo-mutants listed {len(names)} names but {len(records)} records")
    listed: dict[str, Mutant] = {}
    named: dict[int, str] = {}
    for name, record in zip(names, records):
        start = record["span"]["start"]
        location = f"{record['file']}:{start['line']}:{start['column']}: "
        m = Mutant(record["file"], int(start["line"]), name.removeprefix(location),
                   column=int(start["column"]) - 1)
        listed[_rust_key(record)] = m
        named[id(m)] = name
    result.mutants = spread(sorted(listed.values(), key=lambda m: (m.path, m.line, m.column)))
    if not result.mutants:
        return result
    selected = result.mutants
    command = common + ["--shuffle"]
    if args.max_mutants is not None and len(selected) > args.max_mutants:
        selected = selected[:args.max_mutants]
        command += ["--re", "^(?:" + "|".join(re.escape(named[id(m)]) for m in selected) + ")$"]
    out = logs / "cargo-mutants"
    command += ["--output", str(out), "--timeout-multiplier", str(args.timeout_factor)]
    if args.min_timeout is not None:
        command += ["--minimum-test-timeout", str(args.min_timeout)]
    if binary_args:
        command += ["--", "--", *binary_args]
    if deadline - time.monotonic() <= 0:
        result.notes.append("budget ran out before cargo-mutants started")
        return result
    log = logs / "cargo-mutants.log"
    status, _ = launcher.run(Command(command, None), root, deadline - time.monotonic(), log)
    if status is None:
        result.notes.append("budget ran out; cargo-mutants was stopped")
    elif status not in (0, 2, 3):
        raise ToolError(f"cargo-mutants exited {status}; see {log}")
    outcomes_file = out / "mutants.out" / "outcomes.json"
    if not outcomes_file.exists():
        return result
    rust_outcomes(listed, json.loads(outcomes_file.read_text(encoding="utf-8")), status, selected)
    return result


# ------------------------------------------------------------------- report

def report(run_result: Run, wall: float) -> tuple[str, dict[str, int]]:
    counts = {o: 0 for o in OUTCOMES}
    rows = ["| file:line | mutation | outcome | seconds |", "| --- | --- | --- | --- |"]
    for m in run_result.mutants:
        counts[m.outcome] += 1
        seconds = "-" if m.seconds is None else f"{m.seconds:.1f}"
        mutation = m.description.replace("|", "\\|")
        rows.append(f"| {m.path}:{m.line} | `{mutation}` | {m.outcome} | {seconds} |")
    tested = counts["killed"] + counts["survived"]
    rate = f"{100.0 * counts['killed'] / tested:.0f}%" if tested else "n/a"
    summary = (f"{run_result.language}: {len(run_result.mutants)} mutants, "
               + ", ".join(f"{counts[o]} {o}" for o in OUTCOMES)
               + f"; kill rate {rate} of killed+survived; wall {wall:.0f}s")
    notes = list(run_result.notes)
    if counts["not-run"]:
        notes.append(f"incomplete: {counts['not-run']} mutants did not run")
    if counts["survived"]:
        notes.append("list each survivor in the merge request with its reason: untested line, "
                     "test not named, or equivalent mutant (tools/AGENTS.md \"Mutation runs\")")
    lines = [summary, *notes, "", *rows] if run_result.mutants else [summary, *notes]
    return "\n".join(lines) + "\n", counts


def exit_status(counts: dict[str, int]) -> int:
    """Applies the module docstring's exit contract to the outcome counts."""
    total = sum(counts.values())
    if total == 0:
        print("error: no mutant on the changed lines; nothing was checked", file=sys.stderr)
        return 2
    if counts["survived"]:
        return 1
    if counts["not-run"] == total:
        print("error: no mutant ran; nothing was checked", file=sys.stderr)
        return 2
    return 3 if counts["not-run"] else 0


def parse(argv: Sequence[str]) -> tuple[argparse.Namespace, Command]:
    argv = list(argv)
    trailing: list[str] = []
    if "--" in argv:
        at = argv.index("--")
        argv, trailing = argv[:at], argv[at + 1:]
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--base", required=True, help="git revision the diff is taken against")
    parser.add_argument("--root", type=Path, default=ROOT,
                        help="project directory to mutate (default: the project this tool belongs to)")
    parser.add_argument("--lang", choices=["auto", *LANGUAGES], default="auto")
    parser.add_argument("--paths", nargs="+", default=[], metavar="GLOB",
                        help="restrict to changed files matching these globs (test files included)")
    parser.add_argument("--build", help="native build command, run through sh after each mutation")
    parser.add_argument("--test", help="test command run through sh; or give it as argv after --")
    parser.add_argument("--budget-seconds", type=float, default=1800.0)
    parser.add_argument("--max-mutants", type=int)
    parser.add_argument("--timeout-factor", type=float, default=3.0)
    parser.add_argument("--min-timeout", type=float,
                        help=f"test timeout floor in seconds (native and Python: {DEFAULT_MIN_TIMEOUT:.0f})")
    parser.add_argument("--stop-grace", type=float, default=30.0,
                        help="seconds between SIGINT, SIGTERM and SIGKILL when stopping a command")
    parser.add_argument("--report", type=Path, help="also write the report here, as Markdown")
    parser.add_argument("--log-dir", type=Path, help="keep each run's logs in a new directory here")
    parser.add_argument("--cargo-mutants", type=Path, help="cargo-mutants executable")
    parser.add_argument("--tool-arg", action="append", default=[],
                        help="extra argument passed to cargo-mutants (repeatable)")
    args = parser.parse_args(argv)
    if (args.test is None) == (not trailing):
        parser.error("give the test command as --test CMD or after --, exactly once")
    return args, Command(trailing or None, args.test)


def main(argv: Sequence[str] | None = None) -> int:
    args, test = parse(sys.argv[1:] if argv is None else argv)
    launcher = Launcher(args.stop_grace)
    previous = {s: signal.signal(s, launcher.on_signal) for s in STOP_SIGNALS}
    start = time.monotonic()
    deadline = start + args.budget_seconds
    logs: Path | None = None
    status = 2
    try:
        root = args.root.resolve()
        if checkout_prefix(root) is None:
            raise ToolError(f"{root} is not in a git checkout")
        git(root, "rev-parse", "--verify", f"{args.base}^{{commit}}")
        language, files = select_files(root, args.base, None if args.lang == "auto" else args.lang,
                                       args.paths)
        if not files:
            raise ToolError(f"no changed {language} file"
                            + (" matches --paths" if args.paths else "") + "; nothing was checked")
        require_clean(root, files)
        if args.log_dir:
            args.log_dir.mkdir(parents=True, exist_ok=True)
            logs = Path(tempfile.mkdtemp(prefix="run-", dir=args.log_dir.resolve()))
        else:
            logs = Path(tempfile.mkdtemp(prefix="mutate-diff-"))
        if language == "python":
            launcher.env["PYTHONDONTWRITEBYTECODE"] = "1"
            launcher.fresh_pycache = True
        runner: dict[str, Callable[..., Run]] = {"native": run_native, "python": run_python,
                                                 "rust": run_rust}
        result = runner[language](args, root, files, test, deadline, logs, launcher)
        launcher.checkpoint()
        text, counts = report(result, time.monotonic() - start)
        sys.stdout.write(text)
        if args.report:
            args.report.write_text(text, encoding="utf-8")
        status = exit_status(counts)
    except (ToolError, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
    except Interrupted as name:
        print(f"error: interrupted by {name}; targets restored", file=sys.stderr)
    finally:
        for s, handler in previous.items():
            signal.signal(s, handler)
    if logs is not None:
        if status == 2 or args.log_dir:
            print(f"logs: {logs}", file=sys.stderr)
        else:
            shutil.rmtree(logs, ignore_errors=True)
    return status


if __name__ == "__main__":
    sys.exit(main())
