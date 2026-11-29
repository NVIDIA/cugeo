#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Write tests/router_coverage_paths.tsv from ctest logs of the router coverage paths entries.

    router_coverage_paths.py LOG... [--output FILE]

Reads each LOG, a ctest LastTest.log, and takes from every entry named
``*_router_coverage_paths`` the binary its Command line runs and the
section and query path of each line of the binary's report "router
coverage per section and query path" (tests/live_stage_router_coverage.hpp).
Writes them as sorted lines of binary, section and path, tab-separated, to
FILE (default: router_coverage_paths.tsv beside this script).

Exits 1, writing nothing, when no LOG holds such an entry, when an entry
has no Command line or reports no path, or when two logs report different
paths for one binary.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ENTRY = re.compile(r"^\d+/\d+ Testing: (\S+)$", re.MULTILINE)
COMMAND = re.compile(r'^Command: "([^"]+)"', re.MULTILINE)
PATH = re.compile(r"^  (\S+) (.+) x\d+: routed \d+/\d+ ", re.MULTILINE)
SUFFIX = "_router_coverage_paths"


def entries(text: str) -> list[tuple[str, str]]:
    """Each paths entry of a log and its output."""
    starts = list(ENTRY.finditer(text))
    found = []
    for index, start in enumerate(starts):
        if not start.group(1).endswith(SUFFIX):
            continue
        end = starts[index + 1].start() if index + 1 < len(starts) else len(text)
        found.append((start.group(1), text[start.end():end]))
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("logs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parent / "router_coverage_paths.tsv")
    args = parser.parse_args()
    paths: dict[str, set[tuple[str, str]]] = {}
    for log in args.logs:
        for name, output in entries(log.read_text(errors="replace")):
            command = COMMAND.search(output)
            if command is None:
                print(f"{log}: {name} has no Command line", file=sys.stderr)
                return 1
            binary = Path(command.group(1)).name
            reached = set(PATH.findall(output))
            if not reached:
                print(f"{log}: {name} reports no query path", file=sys.stderr)
                return 1
            if binary in paths and paths[binary] != reached:
                print(f"{log}: {name} reports other paths of {binary} than an earlier log",
                      file=sys.stderr)
                return 1
            paths[binary] = reached
    if not paths:
        print(f"no log holds an entry named *{SUFFIX}", file=sys.stderr)
        return 1
    lines = sorted(f"{binary}\t{section}\t{path}"
                   for binary, reached in paths.items() for section, path in reached)
    args.output.write_text("".join(f"{line}\n" for line in lines))
    print(f"{len(lines)} query paths of {len(paths)} binaries to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
