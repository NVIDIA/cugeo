#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Harness of the cuGeo and cuSpatial point-in-polygon comparison (README.md).

`run` runs one family of cells.tsv: for each cell and each repetition, cuSpatial's process then cuGeo's (A, B,
A, B, ...), each a fresh process that generates the cell into device memory and times --iterations iterations
(cuspatial_side.py, cugeo_side.py). Each process appends one record to OUT/records.jsonl and writes its
iteration-0 sampled pairs under OUT/pairs/. A process that exits without appending its record gets an `error`
record with its exit status. Every record carries a context: the repetition and position in the run order, the
GPU name, driver and memory nvidia-smi reports, this checkout's commit and whether its tree is clean, and the
command. Run it under `tools/gpu_run --exclusive` for timing: the harness takes no lock itself.

`--sample` runs each cell's reference sample instead: grid.sample_ids chooses, within SAMPLE_BUDGET WKB bytes,
points of the cell and the polygons they can meet, workloads.py exports them to OUT/samples/<spec>/ for
check.py, and both sides run on that directory: one repetition, two iterations, every pair kept, records
in OUT/samples/records.jsonl. A boundary family runs only with --sample.

This process runs in the repository's uv project and starts cuGeo's side with its own interpreter; cuSpatial's
side runs with --cuspatial-python and NUMBA_CUDA_USE_NVIDIA_BINDING=1. --cugeo-env and --cuspatial-env add
variables to one side's environment.

    run.py run --family F --out OUT --cuspatial-python PY [--sample] [--reps 3] [--iterations 4]
               [--cells cells.tsv] [--sides S,...] [--timeout S] [--max-depth D] [--max-size S]
               [--allocator pool|async] [--stride N]
               [--cugeo-env NAME=VALUE ...] [--cuspatial-env NAME=VALUE ...]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from cuspatial_comparison import grid  # noqa: E402

CELLS = HERE / "cells.tsv"
SAMPLE_BUDGET = 1 << 20
SIDES = ("cuspatial", "cugeo")


def read_cells(path: Path, family: str) -> list[grid.Cell]:
    with path.open(newline="") as handle:
        rows = [row for row in csv.DictReader(handle, delimiter="\t") if row["family"] == family]
    if not rows:
        raise SystemExit(f"{path}: no cell of family {family!r}")
    return [grid.Cell.parse(row["cell"]) for row in rows]


def device_context() -> dict:
    query = ["nvidia-smi", "-i", "0", "--query-gpu=name,driver_version,memory.total,memory.used",
             "--format=csv,noheader,nounits"]
    name, driver, total, used = (f.strip() for f in subprocess.run(query, check=True, capture_output=True,
                                                                     text=True).stdout.strip().split(","))
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, check=True, capture_output=True,
                            text=True).stdout.strip()
    clean = not subprocess.run(["git", "status", "--porcelain"], cwd=HERE, check=True, capture_output=True,
                               text=True).stdout.strip()
    return {"gpu": name, "driver": driver, "memory_total_mib": int(total), "memory_used_mib_at_start": int(used),
            "commit": commit, "clean": clean}


def environment(pairs: list[str]) -> dict:
    out = {}
    for pair in pairs:
        name, sep, value = pair.partition("=")
        if not sep or not name:
            raise SystemExit(f"{pair!r}: expected NAME=VALUE")
        out[name] = value
    return out


def run_side(side: str, cell: grid.Cell, args, out: Path, context: dict, sample: Path | None) -> None:
    key = hashlib.sha256(cell.spec().encode()).hexdigest()[:16]
    pairs = out / "pairs" / f"{side}-{key}-{context['rep']}.parquet"
    pairs.parent.mkdir(parents=True, exist_ok=True)
    records = out / "records.jsonl"
    before = records.read_text().count("\n") if records.exists() else 0
    command = [args.cuspatial_python if side == "cuspatial" else sys.executable, str(HERE / f"{side}_side.py"),
               *(["--sample", str(sample)] if sample else ["--cell", cell.spec()]), "--record", str(records),
               "--pairs", str(pairs), "--iterations", str(args.iterations)]
    command += ["--stride", str(args.stride)] if args.stride and not sample else []
    env = dict(os.environ)
    if side == "cuspatial":
        command += ["--max-depth", str(args.max_depth), "--max-size", str(args.max_size),
                    "--allocator", args.allocator]
        env |= {"NUMBA_CUDA_USE_NVIDIA_BINDING": "1"} | environment(args.cuspatial_env)
    else:
        env |= environment(args.cugeo_env)
    context = context | {"pairs_file": str(pairs.relative_to(out)), "command": " ".join(command[1:])}
    try:
        status = subprocess.run(command + ["--context", json.dumps(context)], env=env, timeout=args.timeout).returncode
    except subprocess.TimeoutExpired:
        status = "timeout"
    after = records.read_text().count("\n") if records.exists() else 0
    if after == before:
        with records.open("a") as handle:
            handle.write(json.dumps({"record": 1, "side": side, "cell": cell.spec(), "sample": sample is not None,
                                     "status": "error",
                                     "returncode": status, "context": context, "iterations": []},
                                    sort_keys=True) + "\n")
    print(f"{side}\t{cell.spec()}\trep {context['rep']}\texit {status}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--family", required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--cuspatial-python", required=True)
    run.add_argument("--cells", type=Path, default=CELLS)
    run.add_argument("--sample", action="store_true")
    run.add_argument("--reps", type=int, default=3)
    run.add_argument("--iterations", type=int, default=4)
    run.add_argument("--timeout", type=float, default=900)
    run.add_argument("--max-depth", type=int, default=15)
    run.add_argument("--max-size", type=int, default=128)
    run.add_argument("--allocator", choices=("pool", "async"), default="pool")
    run.add_argument("--stride", type=int, help="both sides keep the pairs of point ids it divides")
    run.add_argument("--sides", default=",".join(SIDES), help="comma-separated, in run order (default: %(default)s)")
    run.add_argument("--cugeo-env", action="append", default=[])
    run.add_argument("--cuspatial-env", action="append", default=[])
    args = parser.parse_args()
    cells = read_cells(args.cells, args.family)
    sides = args.sides.split(",")
    if not sides or any(side not in SIDES for side in sides):
        raise SystemExit(f"--sides {args.sides!r}: expected a comma-separated subset of {', '.join(SIDES)}")
    out = args.out
    if not args.sample and any(cell.b for cell in cells):
        raise SystemExit(f"family {args.family!r} holds boundary cells, which are checked with --sample, never timed")
    cells = list(dict.fromkeys(cells))
    samples: dict[grid.Cell, Path | None] = dict.fromkeys(cells)
    if args.sample:
        from cuspatial_comparison import workloads
        out = out / "samples"
        args.reps, args.iterations = 1, 2
        for cell in cells:
            samples[cell] = out / cell.spec()
            point_ids, poly_ids = grid.sample_ids(cell, SAMPLE_BUDGET)
            workloads.export_sample(cell, point_ids, poly_ids, samples[cell])
    out.mkdir(parents=True, exist_ok=True)
    base = device_context() | {"family": args.family}
    order = 0
    for cell in cells:
        for rep in range(args.reps):
            for side in sides:
                run_side(side, cell, args, out, base | {"rep": rep, "order": order}, samples[cell])
                order += 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
