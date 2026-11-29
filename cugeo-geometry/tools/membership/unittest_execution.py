# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native suite eligibility and in-memory execution evidence; outcomes belong to RecordingResult."""

from __future__ import annotations

import sys
import unittest
from dataclasses import dataclass
from pathlib import Path

from membership.tables import Unreadable
from membership.unittest_results import RecordingResult, test_file, test_tier


class InventoryLoader(unittest.TestLoader):
    def __init__(self):
        super().__init__()
        self.custom_loading = False
        self.modules = []

    def loadTestsFromModule(self, module, *args, **kwargs):
        self.modules.append(module)
        self.custom_loading |= callable(getattr(module, "load_tests", None))
        return super().loadTestsFromModule(module, *args, **kwargs)


@dataclass
class Inventory:
    leaves: dict[str, unittest.TestCase]
    modules: dict[str, list[unittest.TestCase]]
    fixtures: dict[str, tuple[bool, set[str]]]

    def identity(self, root: Path) -> list:
        return [[name, type(test).__module__, type(test).__qualname__, test_tier(test), test_file(root, test)]
                for name, test in self.leaves.items()]


def inventory(suite, loader: InventoryLoader) -> Inventory | None:
    """Return whole-module assignments for ordinary native suites, else require unsplit serial execution."""
    leaves, modules, fixtures = {}, {}, {}
    previous = None
    classes = set()
    previous_class = None

    def visit(node):
        nonlocal previous, previous_class
        if type(node) is unittest.TestSuite:
            return (getattr(node.run, "__func__", None) is unittest.TestSuite.run
                    and all(visit(child) for child in node))
        if (not isinstance(node, unittest.TestCase) or isinstance(node, unittest.loader._FailedTest)
                or getattr(node.run, "__func__", None) is not unittest.TestCase.run
                or type(node).__call__ is not unittest.TestCase.__call__):
            return False
        name, cls = node.id(), type(node)
        module = cls.__module__
        if (name in leaves or (module != previous and module in modules) or module not in sys.modules
                or (cls != previous_class and cls in classes)):
            return False
        if callable(getattr(sys.modules[module], "load_tests", None)):
            return False
        leaves[name] = node
        modules.setdefault(module, []).append(node)
        previous = module
        previous_class = cls
        classes.add(cls)
        for scope, setup, teardown in ((module, "setUpModule", "tearDownModule"),
                                       (f"{module}.{cls.__qualname__}", "setUpClass", "tearDownClass")):
            for method, blocks in ((setup, True), (teardown, False)):
                fixtures.setdefault(f"{method} ({scope})", (blocks, set()))[1].add(name)
        return True

    if loader.custom_loading or unittest.case._module_cleanups or not visit(suite):
        return None
    return Inventory(leaves, modules, fixtures)


@dataclass(frozen=True)
class Event:
    kind: str
    test: str
    owner: str
    outcome: str = ""
    row: tuple | None = None
    subject: object = None


@dataclass(frozen=True)
class NativeSummary:
    tests_run: int
    skipped: int
    unsuccessful: int
    successful: bool

    @classmethod
    def capture(cls, result):
        return cls(result.testsRun, len(result.skipped),
                   len(result.errors) + len(result.failures) + len(result.unexpectedSuccesses),
                   result.wasSuccessful())

    def exit_code(self) -> int:
        if self.tests_run == 0 and self.skipped == 0:
            return 5
        return 0 if self.successful else 1


class ExecutionResult(RecordingResult):
    def __init__(self, *args, root: Path, plan: Inventory, **kwargs):
        super().__init__(*args, root=root, **kwargs)
        self.plan = plan
        self.events: list[Event] = []
        self.final: NativeSummary | None = None

    def leaf(self, test):
        name = test.id()
        if self.plan.leaves.get(name) is not test:
            raise Unreadable(f"unknown unittest leaf object: {name}")
        return name

    def startTest(self, test):
        self.events.append(Event("start", self.leaf(test), test.id()))
        super().startTest(test)

    def stopTest(self, test):
        self.events.append(Event("stop", self.leaf(test), test.id()))
        super().stopTest(test)

    def note(self, test, outcome, detail=""):
        if type(test) is unittest.suite._ErrorHolder:
            if test.id() not in self.plan.fixtures:
                raise Unreadable(f"unknown unittest fixture: {test.id()}")
            owner, kind = test.id(), "fixture"
        else:
            owner = self.leaf(test.test_case if type(test) is unittest.case._SubTest else test)
            kind = "row"
        super().note(test, outcome, detail)
        self.events.append(Event(kind, test.id(), owner, outcome, self.outcomes[test.id()], test))

    def finish(self):
        """Capture completion only after the runner returns, including native fixture cleanup."""
        self.final = NativeSummary.capture(self)
        validate(self.plan, self.events, self.outcomes, self.final)


def validate(plan: Inventory, events: list[Event], outcomes: dict, final: NativeSummary | None) -> None:
    """Reject missing/duplicate execution, foreign ownership and inconsistent native completion."""
    for event in events:
        if event.kind in ("row", "fixture"):
            if event.subject is None or event.test != event.subject.id():
                raise Unreadable("unknown unittest row object")
            if event.kind == "fixture":
                if type(event.subject) is not unittest.suite._ErrorHolder:
                    raise Unreadable("unknown fixture object")
            else:
                owner = event.subject.test_case if type(event.subject) is unittest.case._SubTest else event.subject
                if plan.leaves.get(event.owner) is not owner:
                    raise Unreadable("unknown row object owner")
    validate_facts(plan, events, outcomes, final)


def validate_facts(plan: Inventory, events: list[Event], outcomes: dict, final: NativeSummary | None) -> None:
    """Check stable completion facts; native object ownership is checked by the producer's validate."""
    started, stopped, blocked, emitted, owners = set(), set(), set(), {}, set()
    active = None
    setup_events = set()
    skipped = unsuccessful = 0
    for event in events:
        if event.kind in ("start", "stop"):
            if event.test != event.owner or event.test not in plan.leaves or event.row is not None or event.outcome:
                raise Unreadable("invalid leaf event")
            if event.kind == "start":
                if active is not None or event.test in started or event.test in blocked:
                    raise Unreadable("duplicate or blocked unittest execution")
                started.add(event.test)
                active = event.test
            else:
                if active != event.test or event.test in stopped:
                    raise Unreadable("unmatched unittest stop")
                stopped.add(event.test)
                active = None
            continue
        if event.kind == "fixture":
            if event.test != event.owner or event.test not in plan.fixtures or active is not None:
                raise Unreadable("unknown fixture event")
            setup, scope = plan.fixtures[event.test]
            if event.outcome not in ("error", "skip") or (setup and scope & started):
                raise Unreadable("invalid fixture completion")
            if setup:
                if any(other != event.test and scope & plan.fixtures[other][1] for other in setup_events):
                    raise Unreadable("overlapping failed fixture scopes")
                setup_events.add(event.test)
                blocked.update(scope)
            elif (not scope <= started | blocked or event.test.replace("tearDown", "setUp", 1) in setup_events
                  or (event.test.startswith("tearDownClass (") and scope & blocked)):
                raise Unreadable("invalid fixture teardown")
        elif event.kind == "row":
            if event.owner != active or event.owner not in plan.leaves:
                raise Unreadable("unknown row owner")
            owners.add(event.owner)
        else:
            raise Unreadable("unknown unittest event")
        if event.outcome not in ("pass", "fail", "error", "skip") or event.row is None:
            raise Unreadable("invalid unittest row event")
        emitted[event.test] = event.row
        skipped += event.outcome == "skip"
        unsuccessful += event.outcome in ("fail", "error")
    if active is not None or started != stopped or started != set(plan.leaves) - blocked or owners != started:
        raise Unreadable("incomplete unittest execution")
    if emitted != outcomes:
        raise Unreadable("unittest rows differ from callback evidence")
    if (final is None or type(final.tests_run) is not int or type(final.skipped) is not int
            or type(final.unsuccessful) is not int or type(final.successful) is not bool
            or final.tests_run != len(started) or final.skipped != skipped
            or final.unsuccessful != unsuccessful or final.successful != (unsuccessful == 0)):
        raise Unreadable("invalid final native unittest result")
