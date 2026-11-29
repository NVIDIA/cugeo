# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record existing execution shapes and compare a candidate with a frozen artifact.

A frozen artifact directory holds a release ``libcugeo_proj.so`` and a copy of the
``cugeo.proj`` Python package from the same commit. Each side is imported under
its own module name and binds its own library, so baseline and candidate run
in one process with their own wrappers.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import platform
import subprocess
import sys
import time
from typing import Any, Sequence

from ..paths import ROOT
from .shape_corpus import (
    CORPUS_SEED,
    Shape,
    _input_digest,
    all_shapes,
    build_inputs,
)
from .shape_execution import (
    _COUNTER_ENVIRONMENT,
    CallCounter,
    Runner,
    Side,
    _device_inputs,
    _hash_result,
    _run_once,
    _sha256_file,
    build_counter,
    count_calls,
    freeze,
    load_side,
    side_identity,
)
from .shape_timing import (
    BOUNDARIES,
    MEDIAN_RATIO_LIMIT,
    RETRY_SAMPLE_PAIRS,
    SAMPLE_PAIRS,
    TIMING_ROWS,
    WARMUP_PAIRS,
    TimingPlan,
    time_shape,
)

SCHEMA = "cugeo.proj.shape-baseline.v1"
REGISTRY_PATH = ROOT / "registry/operations.json"
FINGERPRINT_RANDOM_ROWS = 256
LAUNCH_COUNT_ROWS = (64, 1 << 16)


_EXPLAIN_IDENTITY_KEYS = (
    "artifact_id",
    "cuda_artifacts",
    "argument_layout_version",
    "stage_sequence",
    "scratch_bytes",
    "workspace_scratch",
    "selected_operation",
    "method_profile",
    "semantic_fingerprint",
    "stage_graph",
    "kernel_preload",
)


def explain_identity(explain: dict[str, Any]) -> dict[str, Any]:
    """Keep explain fields that identify the executed schedule and workspace."""

    result: dict[str, Any] = {}
    for section, values in explain.items():
        if not isinstance(values, dict):
            continue
        kept = {key: values[key] for key in _EXPLAIN_IDENTITY_KEYS if key in values}
        if kept:
            result[section] = kept
    return result


def record_shape(side: Side, shape: Shape, *, pyproj: Any, np: Any, cp: Any) -> dict[str, Any]:
    record: dict[str, Any] = {"shape": dataclasses.asdict(shape)}
    try:
        runner = Runner(side, shape)
    except Exception as exc:  # noqa: BLE001
        record["unavailable"] = f"{type(exc).__name__}: {exc}"
        return record
    try:
        record["explain"] = explain_identity(runner.explain())
    except Exception as exc:  # noqa: BLE001
        record["explain_error"] = f"{type(exc).__name__}: {exc}"
    host = build_inputs(shape, FINGERPRINT_RANDOM_ROWS, fingerprint=True, pyproj=pyproj, np=np)
    record["fingerprint_input_sha256"] = _input_digest(host)
    stream = cp.cuda.Stream(non_blocking=True)
    fingerprints: dict[str, Any] = {}
    for layout in ("contiguous", "contiguous-validity", "strided"):
        device = _device_inputs(host, cp, strided=layout == "strided")
        try:
            result = _run_once(runner, device, validity=layout.endswith("validity"), stream=stream)
            fingerprints[layout] = _hash_result(result, cp)
        except Exception as exc:  # noqa: BLE001
            fingerprints[layout] = {"error": f"{type(exc).__name__}: {exc}"}
    record["output_sha256"] = fingerprints
    counter = CallCounter()
    calls: dict[str, Any] = {}
    for rows in LAUNCH_COUNT_ROWS:
        rows_host = build_inputs(shape, rows, fingerprint=False, pyproj=pyproj, np=np)
        device = _device_inputs(rows_host, cp, strided=False)
        for validity in (False, True):
            key = f"{rows}{'-validity' if validity else ''}"
            try:
                calls[key] = count_calls(runner, device, validity=validity, counter=counter, cp=cp)
            except Exception as exc:  # noqa: BLE001
                calls[key] = {"error": f"{type(exc).__name__}: {exc}"}
    record["cuda_calls"] = calls
    return record


def environment_identity(np: Any, cp: Any, pyproj: Any) -> dict[str, Any]:
    device = cp.cuda.Device(0)
    properties = cp.cuda.runtime.getDeviceProperties(0)
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain", "--untracked-files=no"],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = "unknown", True
    return {
        "working_tree_commit": commit,
        "working_tree_dirty": dirty,
        "gpu": properties["name"].decode() if isinstance(properties["name"], bytes) else properties["name"],
        "compute_capability": device.compute_capability,
        "driver_version": cp.cuda.runtime.driverGetVersion(),
        "runtime_version": cp.cuda.runtime.runtimeGetVersion(),
        "cupy": cp.__version__,
        "numpy": np.__version__,
        "pyproj": pyproj.__version__,
        "proj": pyproj.proj_version_str,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "registry_sha256": _sha256_file(REGISTRY_PATH),
    }


def _imports() -> tuple[Any, Any, Any]:
    import cupy as cp
    import numpy as np
    import pyproj

    return np, cp, pyproj


def _select(shapes: list[Shape], patterns: Sequence[str] | None) -> list[Shape]:
    if not patterns:
        return shapes
    return [shape for shape in shapes if any(pattern in shape.id for pattern in patterns)]


def _baseline_side(baseline_dir: pathlib.Path) -> Side:
    artifact = baseline_dir / "artifact"
    return load_side("baseline", artifact / "cugeo" / "proj", artifact / "libcugeo_proj.so")


def command_record(args: argparse.Namespace) -> dict[str, Any]:
    np, cp, pyproj = _imports()
    cp.cuda.Device(0).use()
    side = _baseline_side(args.baseline_dir) if args.library is None else load_side(
        "record", ROOT / "cugeo" / "proj", args.library
    )
    registry = json.loads(REGISTRY_PATH.read_text())
    shapes = _select(all_shapes(registry, pyproj), args.shape)
    records = []
    for shape in shapes:
        records.append(record_shape(side, shape, pyproj=pyproj, np=np, cp=cp))
        print(f"recorded {shape.id}", file=sys.stderr)
    return {
        "schema": SCHEMA,
        "kind": "shape-record",
        "recorded_at_unix_seconds": int(time.time()),
        "environment": environment_identity(np, cp, pyproj),
        "side": side_identity(side),
        "corpus": {
            "seed": CORPUS_SEED,
            "fingerprint_random_rows": FINGERPRINT_RANDOM_ROWS,
            "call_count_rows": list(LAUNCH_COUNT_ROWS),
        },
        "not_covered": [
            "exact in-place and Arrow bindings are covered by native GPU tests, not this adapter harness",
        ],
        "shapes": records,
    }


def compare_records(baseline: dict[str, Any], candidate: dict[str, Any]) -> list[dict[str, Any]]:
    """Report every deterministic difference between two shape records.

    Records from different runtime PROJ versions or databases are not
    comparable, so a PROJ identity difference is reported alone.
    """

    proj_fields = ("proj_version", "proj_database_version")
    baseline_proj = {field: baseline.get("side", {}).get(field) for field in proj_fields}
    candidate_proj = {field: candidate.get("side", {}).get(field) for field in proj_fields}
    if baseline_proj != candidate_proj:
        return [{"shape": None, "field": "proj", "baseline": baseline_proj, "candidate": candidate_proj}]
    candidate_by_id = {record["shape"]["id"]: record for record in candidate["shapes"]}
    differences = []
    for record in baseline["shapes"]:
        shape_id = record["shape"]["id"]
        other = candidate_by_id.get(shape_id)
        if other is None:
            differences.append({"shape": shape_id, "field": "shape", "difference": "missing"})
            continue
        for field in ("unavailable", "explain", "output_sha256", "cuda_calls"):
            if record.get(field) != other.get(field):
                differences.append(
                    {
                        "shape": shape_id,
                        "field": field,
                        "baseline": record.get(field),
                        "candidate": other.get(field),
                    }
                )
    return differences


def command_check(args: argparse.Namespace) -> dict[str, Any]:
    baseline = json.loads((args.baseline_dir / "shapes.json").read_text())
    args.library = args.candidate_library
    candidate = command_record(args)
    differences = compare_records(baseline, candidate)
    return {
        "schema": SCHEMA,
        "kind": "shape-check",
        "baseline_record_sha256": _sha256_file(args.baseline_dir / "shapes.json"),
        "candidate": candidate,
        "differences": differences,
        "passed": not differences,
    }


def command_time(args: argparse.Namespace) -> dict[str, Any]:
    np, cp, pyproj = _imports()
    cp.cuda.Device(0).use()
    baseline = _baseline_side(args.baseline_dir)
    candidate = load_side("candidate", args.candidate_package, args.candidate_library)
    registry = json.loads(REGISTRY_PATH.read_text())
    shapes = _select(all_shapes(registry, pyproj), args.shape)
    custom = args.sample_pairs is not None or args.warmup_pairs is not None
    plans = [
        TimingPlan(
            boundary=boundary,
            rows=rows,
            validity=args.validity,
            warmup_pairs=WARMUP_PAIRS if args.warmup_pairs is None else args.warmup_pairs,
            sample_pairs=SAMPLE_PAIRS if args.sample_pairs is None else args.sample_pairs,
            retry=not custom,
        )
        for boundary in (args.boundary or ["adapter"])
        for rows in (args.rows or [TIMING_ROWS])
    ]
    results = []
    for shape in shapes:
        runs = [(False, plan) for plan in plans]
        if not args.no_host_proj and shape.host_timing and shape.kind == "projection":
            runs.append((True, plans[0]))
        for host, plan in runs:
            try:
                outcome = time_shape(
                    baseline, candidate, shape, pyproj=pyproj, np=np, cp=cp, host=host, plan=plan
                )
            except Exception as exc:  # noqa: BLE001
                outcome = {"shape": shape.id, "host": host, "error": f"{type(exc).__name__}: {exc}", "passed": False}
            results.append(outcome)
            ratio = outcome.get("attempts", [{}])[-1].get("median_ratio")
            print(f"timed {shape.id} {outcome.get('boundary')} ratio={ratio}", file=sys.stderr)
    return {
        "schema": SCHEMA,
        "kind": "shape-timing",
        "recorded_at_unix_seconds": int(time.time()),
        "environment": environment_identity(np, cp, pyproj),
        "baseline": side_identity(baseline),
        "candidate": side_identity(candidate),
        "gate": {
            "warmup_pairs": plans[0].warmup_pairs,
            "sample_pairs": plans[0].sample_pairs,
            "retry_sample_pairs": RETRY_SAMPLE_PAIRS if plans[0].retry else None,
            "median_ratio_limit": MEDIAN_RATIO_LIMIT,
        },
        "results": results,
        "passed": all(result["passed"] for result in results),
    }


def command_freeze(args: argparse.Namespace) -> dict[str, Any]:
    return {"schema": SCHEMA, "kind": "frozen-artifact", **freeze(args.baseline_dir, args.library)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", type=pathlib.Path, default=ROOT / ".baselines/shared-host-domain")
    parser.add_argument("--shape", action="append", help="substring filter on shape identifiers")
    parser.add_argument("--output", type=pathlib.Path)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze_parser = commands.add_parser("freeze")
    freeze_parser.add_argument("--library", type=pathlib.Path, required=True)
    record_parser = commands.add_parser("record")
    record_parser.add_argument("--library", type=pathlib.Path)
    check_parser = commands.add_parser("check")
    check_parser.add_argument("--candidate-library", type=pathlib.Path, default=ROOT / "target/release/libcugeo_proj.so")
    time_parser = commands.add_parser("time")
    time_parser.add_argument("--candidate-library", type=pathlib.Path, default=ROOT / "target/release/libcugeo_proj.so")
    time_parser.add_argument("--candidate-package", type=pathlib.Path, default=ROOT / "cugeo" / "proj")
    time_parser.add_argument("--rows", type=int, action="append", help=f"rows per timed call (default {TIMING_ROWS})")
    time_parser.add_argument(
        "--boundary",
        choices=BOUNDARIES,
        action="append",
        help="adapter: CUDA events around the Python adapter enqueue (default); "
        "device-ready: CUDA events around repeated enqueues queued behind a spin kernel; "
        "caller: wall time of host-to-device copies, transform and device-to-host copies; "
        "planning: wall time to construct a transformer and complete its first execution",
    )
    time_parser.add_argument("--validity", action="store_true", help="pass input validity, which requests output validity")
    time_parser.add_argument("--warmup-pairs", type=int, help=f"default {WARMUP_PAIRS}; disables the retry")
    time_parser.add_argument("--sample-pairs", type=int, help=f"default {SAMPLE_PAIRS}; disables the retry")
    time_parser.add_argument("--no-host-proj", action="store_true", help="skip the host PROJ timing")
    return parser


def _reexec_with_counter(argv: Sequence[str]) -> None:
    import os

    library = build_counter()
    environment = dict(os.environ)
    preload = environment.get("LD_PRELOAD")
    environment["LD_PRELOAD"] = f"{library}:{preload}" if preload else str(library)
    environment[_COUNTER_ENVIRONMENT] = "1"
    os.execve(
        sys.executable,
        [sys.executable, "-m", __spec__.name if __spec__ else __name__, *argv],
        environment,
    )


def main(argv: Sequence[str] | None = None) -> int:
    import os

    arguments = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(arguments)
    if args.command in ("record", "check") and os.environ.get(_COUNTER_ENVIRONMENT) != "1":
        _reexec_with_counter(arguments)
    handlers = {
        "freeze": command_freeze,
        "record": command_record,
        "check": command_check,
        "time": command_time,
    }
    result = handlers[args.command](args)
    text = json.dumps(result, indent=2, sort_keys=True, default=str)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    else:
        print(text)
    return 0 if result.get("passed", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
