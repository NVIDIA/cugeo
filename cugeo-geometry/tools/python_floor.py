#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Python floor parse check (read-only) over the tracked Python files of the project.

    python tools/python_floor.py [--root <project directory>]

The floor is the `>=` bound of `requires-python` in the root's pyproject.toml `[project]` table. The check runs
that interpreter itself (`uv run --no-project --python <floor>`, which may download it) and compiles every tracked
`*.py` file under the root to a syntax tree there, so a form a later release accepts, such as a backslash in an
f-string expression, is a finding. `ast.parse(feature_version=...)` is not used: it accepts those forms. It prints
one line per file that does not parse. Exit 0 when every file parses; 1 on a finding; 2 when it cannot establish the
result: no floor or more than one, no tracked Python file, no floor interpreter, an interpreter of another version,
or a count of parsed files that differs from the count listed.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from project_root import ROOT

FLOOR = re.compile(r">=\s*(\d+\.\d+)(?:\.\d+)?\s*$")
TABLE = re.compile(r"^\s*\[([^\[\]]+)\]\s*(?:#.*)?$")
REQUIRES = re.compile(r'^\s*requires-python\s*=\s*"([^"]*)"\s*(?:#.*)?$')
PARSER = r"""
import ast, json, sys
paths = [path for path in sys.stdin.buffer.read().decode().split("\0") if path]
failures = []
for path in paths:
    try:
        with open(path, "rb") as source:
            compile(source.read(), path, "exec", ast.PyCF_ONLY_AST)
    except (SyntaxError, ValueError, OSError) as error:
        failures.append([path, f"{type(error).__name__}: {error}"])
print(json.dumps({"version": list(sys.version_info[:2]), "parsed": len(paths) - len(failures),
                  "failures": failures}))
"""


class Unestablished(Exception):
    """The check cannot say whether the files parse (exit 2)."""


def floor_of(root: Path) -> str:
    """`MAJOR.MINOR` of the one `>=` clause of `requires-python` in the `[project]` table of root/pyproject.toml."""
    try:
        lines = (root / "pyproject.toml").read_text().splitlines()
    except OSError as error:
        raise Unestablished(f"no pyproject.toml in {root}: {error}") from error
    table, specifiers = None, []
    for line in lines:
        header = TABLE.match(line)
        if header:
            table = header.group(1).strip()
        elif table == "project" and (declared := REQUIRES.match(line)):
            specifiers.append(declared.group(1))
    if len(specifiers) != 1:
        raise Unestablished(f"{root}/pyproject.toml has {len(specifiers)} `requires-python` settings in [project]")
    bounds = [clause.strip() for clause in specifiers[0].split(",") if clause.strip().startswith(">=")]
    found = FLOOR.fullmatch(bounds[0]) if len(bounds) == 1 else None
    if not found:
        raise Unestablished(f"`requires-python = {specifiers[0]!r}` has no single `>=MAJOR.MINOR` floor")
    return found.group(1)


def tracked_python(root: Path) -> list[str]:
    listed = subprocess.run(["git", "-C", str(root), "ls-files", "-z", "--", "*.py"], capture_output=True,
                            check=False)
    if listed.returncode != 0:
        raise Unestablished(f"git ls-files failed in {root}: {listed.stderr.decode(errors='replace').strip()}")
    files = sorted(path for path in listed.stdout.decode().split("\0") if path)
    if not files:
        raise Unestablished(f"{root} tracks no Python file")
    return files


def parse_at(root: Path, floor: str, files: list[str]) -> list[list[str]]:
    """The `[path, error]` of each of `files` that the interpreter `floor` does not parse."""
    try:
        done = subprocess.run(["uv", "run", "--no-project", "--no-env-file", "--python", floor, "python", "-I", "-c",
                               PARSER], input="\0".join(files).encode(), capture_output=True, cwd=root,
                              check=False)
    except OSError as error:
        raise Unestablished(f"cannot run uv: {error}") from error
    if done.returncode != 0:
        raise Unestablished(f"no Python {floor} interpreter ran the parse: "
                            f"{done.stderr.decode(errors='replace').strip()}")
    try:
        result = json.loads(done.stdout.decode().splitlines()[-1])
        version, parsed, failures = result["version"], result["parsed"], result["failures"]
    except (IndexError, ValueError, KeyError) as error:
        raise Unestablished(f"the Python {floor} parse printed no result: {done.stdout.decode()[-200:]!r}") from error
    if f"{version[0]}.{version[1]}" != floor:
        raise Unestablished(f"the interpreter is Python {version[0]}.{version[1]}, not the floor {floor}")
    if parsed + len(failures) != len(files):
        raise Unestablished(f"the parse covered {parsed + len(failures)} of {len(files)} files")
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=ROOT)
    root = parser.parse_args(argv).root.resolve()
    try:
        floor = floor_of(root)
        files = tracked_python(root)
        failures = parse_at(root, floor, files)
    except Unestablished as error:
        print(f"python-floor: {error}", file=sys.stderr)
        return 2
    for path, error in failures:
        print(f"{path}: does not parse on Python {floor}: {error}")
    if failures:
        return 1
    print(f"python-floor: {len(files)} files parse on Python {floor}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
