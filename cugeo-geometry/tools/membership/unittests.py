# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native unittest discovery, execution and authoritative sorted TSV records.

``run_unittest`` invalidates ``<log-dir>/<suite>.tests.tsv`` before budget validation or discovery.
CUGEO_RUNNER_JOB_CPUS is absent for serial execution or supplied as a positive ``[1-9][0-9]*`` budget.
An eligible multi-module python-qualification suite at budget >= 3 runs whole modules in bounded fresh-exec
workers; budgets 1/2, other suites, custom loading/suites and repeated module/class structures run unsplit
serially. A supplied budget caps known Cargo/CMake/native thread/build environment settings at one, including
serial paths; it does not isolate arbitrary descendants. Each execution uses native unittest fixtures and
callbacks. Native results retain exits 0/1/5; invalid budgets, transport or completion evidence produce CLI exit 2.

After execution, fixture cleanup and applicable completion/worker validation, the runner atomically publishes a
root header and sorted RECORD_COLUMNS rows, retaining private worker requests/responses/diagnostics under log-dir.
A test's tier is its method's tiers.ATTRIBUTE, else its class's, else merge. A row's ``seconds`` is the test's
startTest-to-stopTest time, and ``-`` only for an errored or skipped row that has no source file (``-`` in ``file``)
and so no test of its own: a fixture row (``setUpModule (m)``, ``setUpClass (m.C)``, ``tearDownClass (m.C)``,
``tearDownModule (m)``), a skipped subtest row (``m.C.test (row=1)``) or a custom suite's holder; ``exempt`` is
``exempt`` for a test that declares ``budget_exempt`` (tiers.EXEMPT_ATTRIBUTE). unittest_record rejects foreign
roots, unknown outcomes and any other row without a duration. Tests run from the checkout with python -m unittest's
sys.path and __main__, without the runner's tools imports.
"""

from __future__ import annotations

import builtins
import importlib.util
import math
import os
import sys
import tempfile
import types
import unittest
from collections.abc import Iterable
from functools import partial
from pathlib import Path

from membership.tables import NONE, Observed, Suite, Unreadable, read_table
from membership.unittest_parallel import budget, execute, NATIVE_LIMITS
from membership.unittest_results import RecordingResult, empty_module_lines, module_file
from membership.unittest_execution import ExecutionResult, InventoryLoader, NativeSummary, inventory

RECORD_COLUMNS = ("test", "tier", "outcome", "detail", "file", "seconds", "exempt")
RECORD_ROOT = "# root: "
UNITTEST_OUTCOMES = {"pass": True, "fail": True, "error": True, "skip": False}


class _Program(unittest.TestProgram):
    def runTests(self) -> None:
        pass


def under(path: str, directories: Iterable[Path]) -> bool:
    """Whether `path`, as written or with symlinks resolved, lies under one of `directories`."""
    return any(candidate.is_relative_to(directory)
               for candidate in (Path(os.path.abspath(path)), Path(path).resolve()) for directory in directories)


def from_tools(module: object, tools: Iterable[Path]) -> bool:
    """Whether the file of `module`, or any search location of its package, is under a directory of `tools`."""
    origins = [getattr(module, "__file__", None), *getattr(module, "__path__", ())]
    return any(under(origin, tools) for origin in origins if origin)


def unittest_main_module() -> types.ModuleType:
    """A `__main__` with the names `python -m unittest` gives its own: the spec, loader, file and package of
    unittest's `__main__.py` (which is found, not imported, since importing it runs tests), `sys`, `main`
    and the `__unittest` marker. It holds nothing of this process."""
    spec = importlib.util.find_spec("unittest.__main__")
    namespace = types.ModuleType("__main__")
    namespace.__dict__.update({"__spec__": spec, "__loader__": spec.loader, "__package__": spec.parent,
                               "__file__": spec.origin, "__cached__": spec.cached, "__builtins__": builtins,
                               "__unittest": True, "sys": sys, "main": unittest.TestProgram})
    return namespace


def as_python_m_unittest(root: Path) -> None:
    """Make sys.path and sys.modules what `python -m unittest` from `root` has: the root first and not tools/,
    none of the modules this process imported from tools/ (as written or through a symlink), and the `__main__`
    of `python -m unittest`, so a test cannot reach them through `__main__` either. The runner keeps its own references; a
    test module that imports one must put tools/ on its path, as it must under `python -m unittest`."""
    here = Path(__file__).resolve().parents[1]
    tools = {here} | {Path(os.path.abspath(entry)) for entry in sys.path if entry and Path(entry).resolve() == here}
    sys.path[:] = [str(root)] + [entry for entry in sys.path if entry and Path(entry).resolve() != here]
    for name, module in list(sys.modules.items()):
        if from_tools(module, tools):
            del sys.modules[name]
    sys.modules["__main__"] = unittest_main_module()


def run_unittest(root: Path, suite: Suite, log_dir: Path) -> int:
    log_dir.mkdir(parents=True, exist_ok=True)
    target = log_dir / f"{suite.name}.tests.tsv"
    target.unlink(missing_ok=True)
    cpus = budget()
    if cpus is not None:
        os.environ.update({name: "1" for name in NATIVE_LIMITS})
    if suite.required:
        from membership.sources import unittest_tests
        unittest_tests(root, suite)
        from membership.qualification import guard
        guard()
    os.chdir(root)
    as_python_m_unittest(root)
    loader = InventoryLoader()
    program = _Program(module=None, argv=["python -m unittest", *suite.argv], exit=False, testLoader=loader)
    plan = inventory(program.test, loader)
    if suite.name == "python-qualification" and cpus is not None and cpus >= 3 and plan and len(plan.modules) > 1:
        outcomes, final, timing = execute(root, suite, plan, log_dir, cpus)
        ran = {module_file(root, sys.modules[name]) for name in plan.modules}
        for line in empty_module_lines(root, loader.modules, ran):
            print("\n" + line, file=sys.stderr, flush=True)
    else:
        resultclass = (partial(RecordingResult, root=root, modules=loader.modules) if plan is None
                       else partial(ExecutionResult, root=root, plan=plan, modules=loader.modules))
        result = unittest.TextTestRunner(resultclass=resultclass).run(program.test)
        if plan is not None:
            result.finish()
        outcomes, timing = result.outcomes, result.timing
        final = result.final if plan is not None else NativeSummary.capture(result)
    lines = [f"{RECORD_ROOT}{root}\n", "\t".join(RECORD_COLUMNS) + "\n"]
    lines += [f"{test}\t{tier}\t{outcome}\t{detail or NONE}\t{file or NONE}\t"
              f"{f'{timing[test][0]:.3f}' if test in timing else NONE}\t{'exempt' if timing.get(test, (0, False))[1] else NONE}\n"
              for test, (tier, outcome, detail, file) in sorted(outcomes.items())]
    handle, temporary = tempfile.mkstemp(dir=log_dir, prefix=f".{target.name}.")
    try:
        with os.fdopen(handle, "w") as output:
            output.write("".join(lines))
        Path(temporary).replace(target)
    finally:
        Path(temporary).unlink(missing_ok=True)
    if any(test not in outcomes or outcomes[test][1] != "pass" for test in suite.required):
        return 1
    return final.exit_code()


def unittest_record(root: Path, path: Path) -> tuple[dict[str, Observed], set[str]]:
    """Observed tests and their files from a record that `run_unittest` wrote in the checkout `root`."""
    rows = read_table(path, RECORD_COLUMNS)
    first = path.read_text().splitlines()[0]
    if not first.startswith(RECORD_ROOT):
        raise Unreadable(f"{path}: the first line names no checkout ({RECORD_ROOT!r})")
    produced = first.removeprefix(RECORD_ROOT)
    if Path(produced) != root:
        raise Unreadable(f"{path} was recorded in the checkout {produced}, not in {root}")
    observed, files = {}, set()
    for test, tier, outcome, detail, file, seconds, exempt in rows:
        if outcome not in UNITTEST_OUTCOMES:
            raise Unreadable(f"{path}: {test}: unknown outcome {outcome!r}")
        if exempt not in (NONE, "exempt"):
            raise Unreadable(f"{path}: {test}: unknown exempt field {exempt!r}")
        try:
            duration = 0.0 if seconds == NONE and file == NONE and outcome in ("error", "skip") else float(seconds)
        except ValueError:
            duration = math.nan
        if not 0 <= duration < math.inf:
            raise Unreadable(f"{path}: {test}: seconds {seconds!r} is no duration")
        if test in observed:
            raise Unreadable(f"{path}: {test} has two rows")
        observed[test] = Observed(tier, UNITTEST_OUTCOMES[outcome], "" if detail == NONE else detail,
                                  outcome == "pass", seconds=duration, exempt=exempt != NONE)
        if file != NONE:
            files.add(file)
    return observed, files
