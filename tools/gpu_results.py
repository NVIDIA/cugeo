# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict GPU pytest completion, JUnit grading and retained command reports.

Callers hold GPU admission and own test selections and build prerequisites.
Load as a pytest plugin with CUGEO_GPU_PYTEST_RECORD naming a fresh result.
"""
from __future__ import annotations

import json
import hashlib
import shutil
import os
from pathlib import Path
import subprocess
import time
import xml.etree.ElementTree as ET

_pytest_outcomes: dict[str, str] = {}


def pytest_runtest_logreport(report) -> None:
    if report.when == "call" or (report.when == "setup" and report.outcome != "passed"):
        previous = _pytest_outcomes.get(report.nodeid)
        if previous not in ("failed", "skipped"):
            _pytest_outcomes[report.nodeid] = report.outcome


def pytest_sessionfinish(session, exitstatus) -> None:
    Path(os.environ["CUGEO_GPU_PYTEST_RECORD"]).write_text(json.dumps({
        "selected": [item.nodeid for item in session.items],
        "outcomes": _pytest_outcomes, "exit": int(exitstatus),
    }) + "\n")


def require_completion(path: Path) -> None:
    """Require every collected test's terminal outcome, independently of JUnit's aggregate counts."""
    record = json.loads(path.read_text())
    if (not isinstance(record, dict) or set(record) != {"selected", "outcomes", "exit"}
            or not isinstance(record["selected"], list) or not isinstance(record["outcomes"], dict)
            or not all(isinstance(name, str) and name for name in record["selected"])
            or type(record["exit"]) is not int):
        raise ValueError("unknown pytest completion record")
    selected, outcomes = record["selected"], record["outcomes"]
    if (record["exit"] != 0 or not selected or len(selected) != len(set(selected))
            or set(selected) != set(outcomes) or any(value != "passed" for value in outcomes.values())):
        raise ValueError("pytest selection is empty, partial, skipped or failing; see completion record")


def python_results(path: Path) -> dict[str, int]:
    """Require a complete nonempty JUnit result, with every selected test executed and passed."""
    root = ET.parse(path).getroot()
    suites = list(root.iter("testsuite"))
    cases = list(root.iter("testcase"))
    counts = {key: sum(int(suite.attrib[key]) for suite in suites)
              for key in ("tests", "failures", "errors", "skipped")}
    observed = {tag: sum(case.find(tag) is not None for case in cases)
                for tag in ("failure", "error", "skipped")}
    # Pytest counts successful unittest subtests without emitting a testcase for each one.
    if (not cases or counts["tests"] < len(cases)
            or counts["failures"] != observed["failure"] or counts["errors"] != observed["error"]
            or counts["skipped"] != observed["skipped"]
            or any(child.tag not in {"failure", "error", "skipped", "system-out", "system-err", "properties"}
                   for case in cases for child in case)
            or any(counts[key] for key in ("failures", "errors", "skipped"))):
        raise ValueError(f"empty, partial or failing pytest report: {counts}")
    return counts


def completion_counts(path: Path) -> dict:
    record = json.loads(path.read_text())
    selected, outcomes = record["selected"], record["outcomes"]
    if (not isinstance(selected, list) or not isinstance(outcomes, dict)
            or len(set(selected)) != len(selected) or set(outcomes) - set(selected)
            or any(value not in ("passed", "failed", "skipped") for value in outcomes.values())):
        raise ValueError("invalid completion counts")
    return {"selected": len(selected), "executed": sum(value != "skipped" for value in outcomes.values()),
        "skipped": sum(value == "skipped" for value in outcomes.values()),
        "missing": len(set(selected) - set(outcomes)), "failed": sum(value == "failed" for value in outcomes.values()),
        "exit": record["exit"]}


def file_identity(path: Path) -> dict:
    path = path.resolve(strict=True)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": str(path), "sha256": digest}


def record_sources(logs: Path, root: Path, paths: list[str]) -> str:
    names = subprocess.check_output(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", *paths], cwd=root).decode().split("\0")
    manifest = {name: file_identity(root / name)["sha256"] for name in sorted(set(names) - {""})}
    if not manifest:
        raise ValueError("empty source identity")
    record = logs / "source-inputs.json"
    record.write_text(json.dumps(manifest, indent=2) + "\n")
    return file_identity(record)["sha256"]


def native_identities(paths: list[Path], env: dict[str, str], logs: Path) -> dict:
    identities, dependencies = {}, {}
    for index, path in enumerate(paths):
        identities[str(path)] = file_identity(path)
        linked = subprocess.run(["ldd", str(path)],
                                env={key: value for key, value in env.items() if key != "SHELLOPTS"},
                                text=True, capture_output=True)
        (logs / f"native-{index}.ldd.log").write_text(linked.stdout + linked.stderr)
        if linked.returncode or "not found" in linked.stdout:
            raise ValueError(f"native dependency identity unavailable: {path}")
        import re
        for name in re.findall(r"=> (/\S+) \(", linked.stdout):
            dependencies[name] = file_identity(Path(name))["sha256"]
    return {"binaries": identities, "dependencies": dependencies}


class Run:
    def __init__(self, logs: Path, env: dict[str, str], *, root: Path, suite: str):
        self.logs, self.env, self.root, self.suite = logs, env, root, suite
        self.report = ET.Element("testsuite", name=suite)

    def outcome(self, name: str, reason: str = "", *, pending: bool = False) -> None:
        case = next((case for case in self.report if case.get("name") == name), None)
        if case is None:
            case = ET.SubElement(self.report, "testcase", classname=self.suite, name=name)
        else:
            for child in list(case):
                case.remove(child)
        if reason:
            ET.SubElement(case, "failure", message=reason).text = reason
            if not pending:
                print(f"FAIL {name}: {reason}", flush=True)
        else:
            print(f"PASS {name}", flush=True)
        self.report.set("tests", str(len(self.report)))
        self.report.set("failures", str(len(self.report.findall("./testcase/failure"))))
        self.report.set("errors", "0")
        self.report.set("skipped", "0")
        ET.ElementTree(self.report).write(self.logs / "merge.junit.xml", encoding="utf-8", xml_declaration=True)

    def command(self, name: str, argv: list[str], *, env: dict[str, str] | None = None,
                timeout: int | None = None) -> int:
        print(f"[{name}] {' '.join(argv)}", flush=True)
        started = time.monotonic()
        with (self.logs / f"{name}.log").open("w") as log:
            self.outcome(name, f"step has not completed; see {name}.log", pending=True)
            try:
                status = subprocess.run(argv, cwd=self.root, env=self.env if env is None else env, stdout=log,
                                        stderr=subprocess.STDOUT, check=False, timeout=timeout).returncode
            except (OSError, subprocess.TimeoutExpired) as error:
                log.write(str(error) + "\n")
                status = 1
        record = {"argv": argv, "exit": status, "cwd": str(self.root), "duration_seconds": time.monotonic() - started}
        selected_env = self.env if env is None else env
        if selected_env.get("CUGEO_GPU_RECORD_IDENTITIES") == "1":
            record["row"] = selected_env.get("CUGEO_RASTER_GPU_ROW", "")
            tool = shutil.which(argv[0], path=selected_env.get("PATH"))
            if tool:
                record["executable"] = file_identity(Path(tool))
            record["libraries"] = {key: file_identity(Path(selected_env[key])) for key in
                ("CUGEO_PROJ_LIBRARY", "CUGEO_RASTER_LIBRARY") if selected_env.get(key) and Path(selected_env[key]).is_file()}
        (self.logs / f"{name}.command.json").write_text(json.dumps(record) + "\n")
        return status
