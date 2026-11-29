#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Runs a ctest command and retries its timed-out tests once, serially, after its parallel phase.

    ctest_timeout_retry.py <junit> -- ctest [ctest options]...

The command must not carry --output-junit; this tool adds it, and `<junit>` is the report of the whole run. Every
verdict comes from that JUnit report, never from ctest's console output, which a test's own output can imitate.

When the run fails and the report names tests whose failure message is `Timeout`, those tests run again once,
`-j 1`, after the first run has ended, without the setup and cleanup tests of their fixtures (`-FA .`): the retry
runs only the tests that timed out. Their results replace the first run's in `<junit>`, and their LastTest.log
follows the first run's in the tree's LastTest.log.

A missing, unreadable or empty report leaves the run's status. Exit status: 0 when the first run passes, or when every
test of the first run passed, skipped by its own declaration (`SKIP_*`) or timed out, and each retried test then
ran and passed (a retry that skips or does not run a test is no pass); otherwise the retry's status when it is
nonzero, else the first run's.
"""

import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree

REGEX_SPECIAL = "\\.^$*+?()[]|"


def verdicts(junit: Path, executed: bool = False) -> dict[str, str] | None:
    """`name -> "pass" | "timeout" | "other"` of each testcase of the report; None when it is missing, unreadable,
    has no testcase or names a test twice. A skip declared by the test (`SKIP_*`) is a pass, or with `executed` is
    not: only an executed pass is."""
    if not junit.is_file():
        return None
    try:
        cases = list(ElementTree.parse(junit).getroot().iter("testcase"))
    except (OSError, ElementTree.ParseError):  # fail-open-ok: None keeps the failing run status, which fails the suite
        return None
    result = {}
    for case in cases:
        name = case.get("name")
        failure, skipped = case.find("failure"), case.find("skipped")
        if not name or name in result:
            return None
        if failure is not None:
            result[name] = "timeout" if failure.get("message") == "Timeout" else "other"
        elif skipped is not None:
            declared = (skipped.get("message") or "").startswith("SKIP_")
            result[name] = "pass" if declared and not executed else "other"
        else:
            result[name] = "pass" if case.get("status") == "run" else "other"
    return result or None


def merge_junit(junit: Path, retried: Path, names: set[str]) -> None:
    """Replaces in `junit` each testcase named in `names` by its testcase of `retried`; failures and skipped are
    recounted."""
    tree = ElementTree.parse(junit)
    suite = tree.getroot()
    replacement = {case.get("name"): case for case in ElementTree.parse(retried).getroot().iter("testcase")
                   if case.get("name") in names}
    for index, case in enumerate(list(suite)):
        if case.tag == "testcase" and case.get("name") in replacement:
            suite[index] = replacement[case.get("name")]
    cases = list(suite.iter("testcase"))
    suite.set("failures", str(sum(case.find("failure") is not None for case in cases)))
    suite.set("skipped", str(sum(case.find("skipped") is not None for case in cases)))
    tree.write(junit, encoding="UTF-8", xml_declaration=True)


def main(argv: list[str]) -> int:
    if len(argv) < 3 or argv[1] != "--":
        print(__doc__, file=sys.stderr)
        return 2
    junit, command = Path(argv[0]), argv[2:]
    status = subprocess.run([*command, "--output-junit", str(junit)]).returncode
    if status == 0:
        return 0
    first = verdicts(junit)
    if first is None:
        return status
    timed_out = sorted(name for name, verdict in first.items() if verdict == "timeout")
    if not timed_out:
        return status
    tree = Path(command[command.index("--test-dir") + 1]) if "--test-dir" in command else None
    log = tree / "Testing/Temporary/LastTest.log" if tree else None
    first_log = log.read_bytes() if log and log.is_file() else None
    print(f"RETRY after the parallel phase, serially, once: {' '.join(timed_out)}", flush=True)
    retried = junit.with_name(junit.name + ".retry")
    expression = "^(" + "|".join("".join("\\" + c if c in REGEX_SPECIAL else c for c in name)
                                 for name in timed_out) + ")$"
    retry_status = subprocess.run([*command, "-R", expression, "-FA", ".", "-j", "1",
                                   "--output-junit", str(retried)]).returncode
    second = verdicts(retried, executed=True)
    passed = second is not None and all(second.get(name) == "pass" for name in timed_out)
    if second is not None:
        merge_junit(junit, retried, set(timed_out))
    retried.unlink(missing_ok=True)
    if first_log is not None and log.is_file():
        log.write_bytes(first_log + log.read_bytes())
    return 0 if passed and retry_status == 0 and "other" not in first.values() else retry_status or status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
