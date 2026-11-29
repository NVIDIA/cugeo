#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Select executable paths from a successful Cargo build's JSON messages.

``executable INPUT NAME KIND`` prints the required executable path. INPUT is
the build's ``--message-format=json-render-diagnostics`` stdout. Missing,
malformed, non-executable, or ambiguous artifacts exit nonzero.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Iterator


def compiler_artifacts(output: str) -> Iterator[dict]:
    for line in output.splitlines():
        message = json.loads(line)
        if not isinstance(message, dict):
            raise ValueError("Cargo message is not an object")
        if message.get("reason") == "compiler-artifact":
            yield message


def required_executable(output: str, name: str, kind: str) -> Path:
    paths = []
    for message in compiler_artifacts(output):
        target = message.get("target") or {}
        if target.get("name") != name or kind not in target.get("kind", []):
            continue
        if message.get("executable"):
            paths.append(Path(message["executable"]))
    if len(paths) != 1 or not paths[0].is_file() or not os.access(paths[0], os.X_OK):
        raise ValueError(f"missing, ambiguous or unusable Cargo executable for {kind} {name}")
    return paths[0]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=("executable",))
    parser.add_argument("input", type=Path)
    parser.add_argument("name")
    parser.add_argument("kind")
    args = parser.parse_args()
    try:
        print(required_executable(args.input.read_text(), args.name, args.kind))
    except (OSError, ValueError, json.JSONDecodeError) as error:
        parser.exit(1, f"cargo_artifacts: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
