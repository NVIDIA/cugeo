# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private fresh-exec qualification transport; native evidence and membership outcomes retain their owners."""

from __future__ import annotations

import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from dataclasses import astuple
from functools import partial
from pathlib import Path

if __name__ == "__main__":
    sys.path[:1] = [str(Path(__file__).resolve().parents[1])]

from tiers import TIERS
from membership.tables import Unreadable
from membership.unittest_execution import Event, ExecutionResult, InventoryLoader, NativeSummary, inventory, validate_facts

TIMEOUT = 3600
NATIVE_LIMITS = ("CARGO_BUILD_JOBS", "CMAKE_BUILD_PARALLEL_LEVEL", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS",
                 "RAYON_NUM_THREADS", "UV_CONCURRENT_BUILDS")
WORKER = Path(__file__).resolve()


def budget() -> int | None:
    value = os.environ.get("CUGEO_RUNNER_JOB_CPUS")
    if value is None:
        return None
    if re.fullmatch(r"[1-9][0-9]*", value) is None:
        raise Unreadable("CUGEO_RUNNER_JOB_CPUS must be a positive integer")
    try:
        return int(value)
    except ValueError as error:
        raise Unreadable("CUGEO_RUNNER_JOB_CPUS is too large") from error


def module_plan(plan, module):
    selected = inventory(unittest.TestSuite(plan.modules[module]), InventoryLoader())
    if selected is None:
        raise Unreadable("worker assignment is not an ordinary native module")
    return selected


def response(path, request, plan):
    try:
        data = json.loads(path.read_text())
        if not isinstance(data, list) or len(data) != 6 or data[0] != request or data[5] != "complete":
            raise ValueError("wrong assignment or missing completion")
        raw_events, raw_rows, raw_final, raw_timing = data[1:5]
        if (not all(isinstance(value, list) for value in (raw_events, raw_rows, raw_final, raw_timing))
                or len(raw_final) != 4):
            raise ValueError("invalid response lists")
        events, rows = [], {}
        metadata = {entry[0]: entry[3:] for entry in request[2]}
        for row in raw_rows:
            if not isinstance(row, list) or len(row) != 5 or not all(isinstance(v, str) for v in row[:4]):
                raise ValueError("invalid result row")
            name, tier, outcome, detail, source = row
            if name in rows or tier not in TIERS or outcome not in ("pass", "fail", "error", "skip"):
                raise ValueError("duplicate result or unknown tier/outcome")
            expected = metadata.get(name, ["merge", None])
            if [tier, source] != expected or (source is not None and not isinstance(source, str)):
                raise ValueError("wrong row source or tier")
            rows[name] = tuple(row[1:])
        for entry in raw_events:
            if (not isinstance(entry, list) or len(entry) != 5 or not all(isinstance(v, str) for v in entry[:4])
                    or (entry[4] is not None and (not isinstance(entry[4], list) or len(entry[4]) != 4))):
                raise ValueError("invalid callback event")
            kind, test, owner, outcome, row = entry
            if kind == "row" and test != owner and (outcome != "skip" or not test.startswith(owner + " (")):
                raise ValueError("unknown subtest result")
            events.append(Event(kind, test, owner, outcome, None if row is None else tuple(row)))
        timing = {}
        for entry in raw_timing:
            if (not isinstance(entry, list) or len(entry) != 3 or entry[0] not in plan.leaves or entry[0] in timing
                    or not isinstance(entry[1], float) or not 0 <= entry[1] < math.inf or not isinstance(entry[2], bool)):
                raise ValueError("invalid timing entry")
            timing[entry[0]] = (entry[1], entry[2])
        if timing.keys() != {event.test for event in events if event.kind == "start"}:
            raise ValueError("timing differs from the tests that started")
        final = NativeSummary(*raw_final)
        validate_facts(plan, events, rows, final)
        return rows, final, timing
    except (OSError, ValueError, TypeError) as error:
        raise Unreadable(f"unreadable worker response {path}: {error}") from error


def signal_group(process, sig):
    try:
        os.killpg(process.pid, sig)
    except ProcessLookupError:  # fail-open-ok: the executor's own process group has already exited
        pass


def execute(root, suite, plan, logs, cpus):
    # One coordinator plus one Python and one nested native slot per worker.
    width = min(len(plan.modules), (cpus - 1) // 2)
    environment = os.environ | {name: "1" for name in NATIVE_LIMITS} | {"CUGEO_RUNNER_JOB_CPUS": "1"}
    directory = Path(tempfile.mkdtemp(prefix=f".{suite.name}-workers-", dir=logs))
    deadline, children, pending = time.monotonic() + TIMEOUT, [], list(enumerate(plan.modules))
    running, outcomes, finals, timing = [], {}, [], {}
    cancelled = False

    def cancel(signum, frame):
        nonlocal cancelled
        cancelled = True

    def check_deadline():
        if cancelled or time.monotonic() >= deadline:
            raise Unreadable("qualification cancelled or worker deadline exceeded")

    handlers = {sig: signal.signal(sig, cancel) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        while pending or running:
            check_deadline()
            while pending and len(running) < width:
                index, module = pending.pop(0)
                request = [str(root), list(suite.argv), plan.identity(root), module, index]
                path = directory / str(index)
                path.with_suffix(".request").write_text(json.dumps(request))
                with path.with_suffix(".log").open("w") as output:
                    process = subprocess.Popen([sys.executable, str(WORKER), str(path)], cwd=root, env=environment,
                                               stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
                children.append((process, path))
                running.append((process, path, request, module))
                check_deadline()
            for entry in running[:]:
                process, path, request, module = entry
                # Retain leader PIDs until group cleanup so their process group IDs cannot be reused.
                status = os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
                if status is None:
                    continue
                if status.si_code != os.CLD_EXITED or status.si_status != 0:
                    raise Unreadable(f"qualification worker {module} exited abnormally: {status.si_status}")
                rows, final, seconds = response(path.with_suffix(".response"), request, module_plan(plan, module))
                if outcomes.keys() & rows.keys():
                    raise Unreadable("duplicate results across workers")
                outcomes.update(rows)
                timing.update(seconds)
                finals.append(final)
                running.remove(entry)
            if running:
                time.sleep(0.01)
        check_deadline()
        return outcomes, NativeSummary(sum(f.tests_run for f in finals), sum(f.skipped for f in finals),
                                       sum(f.unsuccessful for f in finals), all(f.successful for f in finals)), timing
    except OSError as error:
        raise Unreadable(f"qualification worker launch failed: {error}") from error
    finally:
        for process, _ in children:
            signal_group(process, signal.SIGTERM)
        if children:
            time.sleep(0.2)
        cleanup_error = None
        try:
            for process, _ in children:
                signal_group(process, signal.SIGKILL)
            for process, _ in children:
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired as error:  # fail-open-ok: report after attempting every owned child
                    cleanup_error = error
            for _, path in children:
                print(path.with_suffix(".log").read_text(errors="replace"), end="", file=sys.stderr)
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)
        if cleanup_error is not None:
            raise Unreadable("could not reap owned qualification worker") from cleanup_error
        check_deadline()


def worker(path):
    from membership.unittests import _Program, as_python_m_unittest
    request = json.loads(path.with_suffix(".request").read_text())
    root, argv, expected, module, index = request
    root = Path(root)
    os.chdir(root)
    as_python_m_unittest(root)
    loader = InventoryLoader()
    program = _Program(module=None, argv=["python -m unittest", *argv], exit=False, testLoader=loader)
    plan = inventory(program.test, loader)
    if (plan is None or plan.identity(root) != expected or module not in plan.modules
            or type(index) is not int or list(plan.modules).index(module) != index):
        raise Unreadable("worker discovery differs from coordinator")
    selected = module_plan(plan, module)
    result = unittest.TextTestRunner(resultclass=partial(ExecutionResult, root=root, plan=selected)).run(
        unittest.TestSuite(plan.modules[module]))
    result.finish()
    events = [[e.kind, e.test, e.owner, e.outcome, e.row] for e in result.events]
    data = [request, events, [[name, *row] for name, row in sorted(result.outcomes.items())], astuple(result.final),
            [[name, seconds, exempt] for name, (seconds, exempt) in sorted(result.timing.items())], "complete"]
    target = path.with_suffix(".response")
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(json.dumps(data))
    os.replace(temporary, target)


if __name__ == "__main__":
    worker(Path(sys.argv[1]))
