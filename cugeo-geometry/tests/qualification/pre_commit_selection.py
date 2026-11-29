# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Selection assertions for the pre-commit checks of `tools/pre_commit_checks/`, shared by the test of each
check's tool: what a check must select is derived from the tracked tree and the script's imports, not from the
check's own globs."""

from __future__ import annotations

import ast
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import pre_commit  # noqa: E402

UNRELATED = "README.md"


def tracked_paths() -> list[str]:
    listed = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout
    return sorted(path for path in listed.decode().split("\0") if path)


def tracked(*prefixes: str) -> list[str]:
    return [path for path in tracked_paths() if path.startswith(prefixes)]


def stage_oracle_scripts() -> list[str]:
    return [path for path in tracked("backends/cudf/tests/fixtures/stage_oracle/") if path.endswith(".py")]


def local_closure(script: str) -> list[str]:
    """`tools/*.py` modules `script` imports, transitively, with `script`."""
    seen, pending = set(), [script]
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        for node in ast.walk(ast.parse((ROOT / current).read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name.split(".")[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                names = [node.module.split(".")[0]]
            pending += [f"tools/{n}.py" for n in names if (ROOT / f"tools/{n}.py").is_file()]
    return sorted(seen)


def check(name: str) -> pre_commit.Check:
    """The discovered check `name`; a KeyError when no check module declares it."""
    return {found.name: found for found in pre_commit.discover()}[name]


def assert_selects(case: unittest.TestCase, name: str, paths: list[str]) -> None:
    """Check `name` selects every one of `paths`, a nonempty list, and not the unrelated `README.md`."""
    case.assertTrue(paths, f"{name}: no path to select")
    selected = pre_commit.select_checks([check(name)], paths)
    covered = set(selected[0][1]) if selected else set()
    case.assertEqual(sorted(set(paths) - covered), [], f"{name} does not select these inputs")
    case.assertEqual(pre_commit.select_checks([check(name)], [UNRELATED]), [], f"{name} selects {UNRELATED}")


def assert_fixture_check(case: unittest.TestCase, name: str, generator: str, fixture: str,
                         shared_inputs: bool = True) -> None:
    """Check `name` is selected by its generator, which renders its SQL and inputs, the tracked files under
    `fixture`, the reference pin and, with `shared_inputs`, the shared pilot inputs;
    never by a tooling module its generator imports, ``pyproject.toml`` or ``uv.lock``
    (tools/AGENTS.md#stored-oracle-values)."""
    paths = [generator, "tests/fixtures/reference-environment.json", *tracked(fixture)]
    if shared_inputs:
        paths += tracked("tests/fixtures/pilot-workflow-inputs/")
    assert_selects(case, name, paths)
    helpers = [path for path in local_closure(generator)
               if path != generator and not path.startswith("tools/pilot_workflow_input")]
    case.assertIn("tools/oracle_manifest.py", helpers)
    for path in [*helpers, "pyproject.toml", "uv.lock"]:
        case.assertEqual(pre_commit.select_checks([check(name)], [path]), [], path)
