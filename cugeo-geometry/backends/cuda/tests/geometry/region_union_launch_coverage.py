# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Check merge-scope kernel/block/shared-memory coverage from complete Nsight traces.

`capture EXECUTABLE FIXTURES OUTPUT` profiles the full, model and launch scopes.
`check FULL MERGE...` reads retained SQLite exports without executing CUDA.
Missing, empty, unresolved or ambiguous kernel records fail closed. Capture exits
77 when Nsight Systems is unavailable; a missing trace never reports a pass.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import tempfile


def configurations(path: Path) -> tuple[int, set[tuple]]:
    with sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True) as database:
        rows = database.execute(
            "SELECT d.value,m.value,k.blockX,k.blockY,k.blockZ,k.dynamicSharedMemory "
            "FROM CUPTI_ACTIVITY_KIND_KERNEL k "
            "LEFT JOIN StringIds d ON d.id=k.demangledName "
            "LEFT JOIN StringIds m ON m.id=k.mangledName"
        ).fetchall()
    if not rows:
        raise ValueError(f"empty kernel trace: {path}")
    names: dict[str, set[str]] = {}
    configs = set()
    for name, mangled, x, y, z, shared in rows:
        if (not isinstance(name, str) or not name.strip() or
                not isinstance(mangled, str) or not mangled.strip() or
                any(not isinstance(n, int) or n <= 0 for n in (x, y, z)) or
                not isinstance(shared, int) or shared < 0):
            raise ValueError(f"unresolved kernel configuration: {path}")
        names.setdefault(name, set()).add(mangled)
        configs.add((name, x, y, z, shared))
    if any(len(values) != 1 for values in names.values()):
        raise ValueError(f"ambiguous demangled kernel identity: {path}")
    return len(rows), configs


def check(full: Path, merge: list[Path]) -> dict:
    count, complete = configurations(full)
    selected = set()
    for path in merge:
        _, configs = configurations(path)
        selected.update(configs)
    if not merge:
        raise ValueError("missing merge traces")
    missing = complete - selected
    result = {"full_launches": count, "full_configurations": len(complete),
              "merge_configurations": len(selected), "full_kernels": len({c[0] for c in complete}),
              "merge_kernels": len({c[0] for c in selected}), "missing": sorted(missing)}
    print(json.dumps(result, indent=2), flush=True)
    if missing:
        raise ValueError(f"merge scopes miss {len(missing)} kernel configurations")
    return {**result, "full": sorted(complete), "merge": sorted(selected)}


def capture(executable: Path, fixtures: Path, output: Path, nsys: Path | None = None) -> None:
    nsys = str(nsys) if nsys is not None else shutil.which("nsys")
    if nsys is None:
        print("SKIP Nsight Systems is unavailable", flush=True)
        raise SystemExit(77)
    output.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="region-union-launch-", dir=output))
    traces = []
    scopes = (("full", [str(fixtures)], "paired retained:"),
              ("models", ["--models"], "paired tolerance models:"),
              ("launches", ["--launches", str(fixtures)], "paired launch scope:"))
    for name, arguments, summary in scopes:
        report = directory / name
        command = [nsys, "profile", "--trace=cuda", "--sample=none", "--cpuctxsw=none",
                   "--output", str(report), str(executable), *arguments]
        with report.with_suffix(".log").open("w") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        if summary not in report.with_suffix(".log").read_text():
            raise ValueError(f"unrecognized comparison summary: {report}")
        trace = report.with_suffix(".sqlite")
        subprocess.run([nsys, "export", "--type=sqlite", "--output", str(trace),
                        str(report.with_suffix(".nsys-rep"))], check=True)
        traces.append(trace)
    result = check(traces[0], traces[1:])
    result["traces"] = [str(path) for path in traces]
    (directory / "coverage.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"COVERAGE_COMPLETE {directory}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)
    compare = subparsers.add_parser("check")
    compare.add_argument("full", type=Path)
    compare.add_argument("merge", type=Path, nargs="+")
    profile = subparsers.add_parser("capture")
    profile.add_argument("executable", type=Path)
    profile.add_argument("fixtures", type=Path)
    profile.add_argument("output", type=Path)
    profile.add_argument("--nsys", type=Path)
    args = parser.parse_args()
    try:
        if args.mode == "check":
            check(args.full, args.merge)
        else:
            capture(args.executable, args.fixtures, args.output, args.nsys)
    except (OSError, ValueError, sqlite3.Error, subprocess.CalledProcessError) as error:
        parser.exit(1, f"launch coverage: {error}\n")


if __name__ == "__main__":
    main()
