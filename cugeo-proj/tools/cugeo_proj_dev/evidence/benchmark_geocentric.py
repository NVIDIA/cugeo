#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark every public geocentric CUDA profile on two deterministic corpora.

The timed boundary contains only allocation-free native enqueue through CUDA
kernel completion on one non-default stream. Planning, workspace/output
allocation, transfers, and result materialization are performed outside the
CUDA-event interval. Formal evidence additionally requires an exact clean-tree
geocentric numerical qualification record for the same library and lane.
"""

from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import json
import math
import pathlib
import subprocess
import sys
from dataclasses import dataclass
from typing import Any

import jsonschema

from ..corpus.geocentric_workloads import SEED, TOLERANCE_METRES
from ..qualification import qualify_geocentric
from ..qualification.identity import (
    GEOCENTRIC_GENERATOR,
    loaded_library_identity,
    release_source_paths,
    source_bundle_identity,
)
from .device_identity import cuda_runtime_lane


from ..paths import ROOT, prepare_output
SCHEMA = ROOT / "schemas/geocentric-performance.schema.json"
QUALIFICATION_SCHEMA = ROOT / "schemas/geocentric-qualification.schema.json"
CORPORA = ("representative", "adversarial")
PROFILE_CASES = (
    (
        "geocentric:epsg-4979-to-epsg-4978",
        4979,
        4978,
        "forward",
        3,
        ("cuda-c-geocentric-fp64-v1",),
    ),
    (
        "geocentric:epsg-4979-to-epsg-4978",
        4978,
        4979,
        "inverse",
        3,
        ("cuda-c-geocentric-fp64-v1",),
    ),
    (
        "geocentric:epsg-4326-height-zero-to-epsg-4978",
        4326,
        4978,
        "forward",
        2,
        ("cuda-c-geocentric-fp64-v1",),
    ),
    (
        "geocentric:epsg-3857-height-zero-to-epsg-4978",
        3857,
        4978,
        "forward",
        2,
        ("cuda-c-cylindrical-fp64-v1", "cuda-c-geocentric-fp64-v1"),
    ),
    (
        "geocentric:epsg-32631-height-zero-to-epsg-4978",
        32631,
        4978,
        "forward",
        2,
        ("cuda-c-poder-engsager6-v2", "cuda-c-geocentric-fp64-v1"),
    ),
)


class BenchmarkError(RuntimeError):
    """A benchmark prerequisite or invariant failed."""


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _nearest_rank(values: list[float], percentile: float) -> float:
    if not values:
        raise BenchmarkError("cannot summarize an empty timing sample")
    ordered = sorted(values)
    index = max(0, math.ceil(percentile * len(ordered)) - 1)
    return float(ordered[index])


def _status_counts(np: Any, status: Any) -> dict[str, int]:
    return {str(code): int(np.count_nonzero(status == code)) for code in range(5)}


def _output_sha256(outputs: tuple[Any, Any, Any], status: Any) -> str:
    digest = hashlib.sha256()
    for value in (*outputs, status):
        contiguous = value if value.flags.c_contiguous else value.copy(order="C")
        digest.update(memoryview(contiguous).cast("B"))
    return digest.hexdigest()


def _benchmark_inputs(
    np: Any,
    pyproj: Any,
    source: int,
    target: int,
    direction: str,
    dimensions: int,
    corpus: str,
    count: int,
    profile_index: int,
) -> tuple[tuple[Any, ...], Any]:
    generator = np.random.default_rng(
        SEED ^ ((profile_index + 1) * 0x9E3779B1) ^ (0xBAD5EED if corpus == "adversarial" else 0)
    )
    longitude = generator.uniform(-179.5, 179.5, count).astype(np.float64)
    latitude = generator.uniform(-84.0, 84.0, count).astype(np.float64)
    height = generator.uniform(-1_000.0, 5_000.0, count).astype(np.float64)
    if (source, target, direction) == (4979, 4978, "forward"):
        values = [longitude, latitude, height]
    elif (source, target, direction) == (4978, 4979, "inverse"):
        to_ecef = pyproj.Transformer.from_crs(4979, 4978, always_xy=True)
        values = [
            np.asarray(value, dtype=np.float64)
            for value in to_ecef.transform(longitude, latitude, height)
        ]
    elif source == 4326:
        values = [longitude, latitude]
    elif source == 3857:
        to_web = pyproj.Transformer.from_crs(4326, 3857, always_xy=True)
        values = [
            np.asarray(value, dtype=np.float64)
            for value in to_web.transform(longitude, latitude)
        ]
    elif source == 32631:
        zone_longitude = generator.uniform(0.0, 6.0, count).astype(np.float64)
        zone_latitude = generator.uniform(0.0, 84.0, count).astype(np.float64)
        to_utm = pyproj.Transformer.from_crs(4326, 32631, always_xy=True)
        values = [
            np.asarray(value, dtype=np.float64)
            for value in to_utm.transform(zone_longitude, zone_latitude)
        ]
    else:
        raise BenchmarkError("unrecognized geocentric benchmark profile")
    if len(values) != dimensions:
        raise BenchmarkError("benchmark corpus dimensionality is inconsistent")

    validity = np.ones(count, dtype=np.bool_)
    if corpus == "adversarial" and count:
        values = [value.copy() for value in values]
        values[0][::17] = np.nan
        validity[3::29] = False
        if direction == "inverse":
            values[0][1::19] = 0.0
            values[1][1::19] = 0.0
            values[2][1::19] = 0.0
            values[2][2::23] = 7_000_000.0
        elif source in {4979, 4326}:
            values[1][1::19] = 91.0
            if dimensions == 3:
                values[2][2::23] = 200_001.0
        elif source == 3857:
            values[1][1::19] = 20_037_509.0
        elif source == 32631:
            values[0][1::19] = 99_999.0
    return tuple(values), validity


@dataclass
class _PreparedCase:
    case_id: str
    operation_id: str
    source: int
    target: int
    direction: str
    corpus: str
    dimensions: int
    cuda_artifacts: tuple[str, ...]
    transformer: Any
    io: Any
    outputs: tuple[Any, Any, Any]
    status: Any
    output_validity: Any
    expected_outputs: tuple[Any, Any, Any]
    expected_status: Any
    expected_validity: Any
    owners: tuple[Any, ...]
    explain: dict[str, Any]
    prepared: dict[str, Any]

    def enqueue(self, core: Any, stream: Any) -> Any:
        execution = ct.c_void_p()
        error = core._error()
        result = core._lib().cugeo_proj_geocentric_enqueue_v1(
            self.transformer._prepared,
            self.transformer._workspace,
            ct.byref(self.io),
            int(stream.ptr),
            ct.byref(execution),
            ct.byref(error),
        )
        if result != 0:
            if execution:
                core._lib().cugeo_proj_geocentric_execution_release_v1(execution)
            core._check(result, error)
        return execution

    @staticmethod
    def finish(core: Any, execution: Any) -> None:
        error = core._error()
        try:
            core._check(
                core._lib().cugeo_proj_geocentric_execution_wait_v1(
                    execution, ct.byref(error)
                ),
                error,
            )
        finally:
            core._lib().cugeo_proj_geocentric_execution_release_v1(execution)

    def close(self) -> None:
        self.transformer.close()


def _prepare_case(
    np: Any,
    cp: Any,
    pyproj: Any,
    cugeo_proj: Any,
    core: Any,
    stream: Any,
    profile: tuple[str, int, int, str, int, tuple[str, ...]],
    corpus: str,
    count: int,
    profile_index: int,
) -> _PreparedCase:
    operation_id, source, target, direction, dimensions, artifacts = profile
    host_inputs, validity = _benchmark_inputs(
        np, pyproj, source, target, direction, dimensions, corpus, count, profile_index
    )
    transformer = cugeo_proj.GeocentricTransformer.from_crs(source, target)
    expected = transformer.transform(
        *host_inputs, validity=validity, return_status=True
    )
    expected_outputs = tuple(expected[:3])
    expected_status = expected[3]
    with stream:
        inputs = tuple(cp.asarray(value, dtype=cp.float64) for value in host_inputs)
        outputs = tuple(cp.empty(count, dtype=cp.float64) for _ in range(3))
        status = cp.empty(count, dtype=cp.uint8)
        packed = cp.asarray(np.packbits(validity, bitorder="little"))
        output_packed = cp.zeros_like(packed)
    stream.synchronize()
    transformer._prepare(count)
    input_bitmap = core._device_bitmap(packed, count)
    output_bitmap = core._device_bitmap(output_packed, count)
    io = core._Io3d(
        ct.sizeof(core._Io3d),
        0,
        core._device_buffer(inputs[0]),
        core._device_buffer(inputs[1]),
        core._unused_buffer()
        if dimensions == 2
        else core._device_buffer(inputs[2]),
        *(core._device_buffer(value) for value in outputs),
        ct.pointer(input_bitmap),
        ct.pointer(output_bitmap),
        core._device_status(status),
    )
    case_id = f"{operation_id}/{direction}/{corpus}"
    return _PreparedCase(
        case_id=case_id,
        operation_id=operation_id,
        source=source,
        target=target,
        direction=direction,
        corpus=corpus,
        dimensions=dimensions,
        cuda_artifacts=artifacts,
        transformer=transformer,
        io=io,
        outputs=outputs,
        status=status,
        output_validity=output_packed,
        expected_outputs=expected_outputs,
        expected_status=expected_status,
        expected_validity=validity,
        owners=(
            *inputs,
            *outputs,
            status,
            packed,
            output_packed,
            input_bitmap,
            output_bitmap,
        ),
        explain=transformer.explain(),
        prepared=transformer.prepared_explain(),
    )


def _execute_correctness(
    np: Any,
    cp: Any,
    pyproj: Any,
    core: Any,
    stream: Any,
    case: _PreparedCase,
) -> dict[str, Any]:
    execution = case.enqueue(core, stream)
    case.finish(core, execution)
    actual_outputs = tuple(cp.asnumpy(value) for value in case.outputs)
    actual_status = cp.asnumpy(case.status)
    actual_validity = np.unpackbits(
        cp.asnumpy(case.output_validity), bitorder="little", count=actual_status.size
    ).astype(np.bool_, copy=False)
    mismatch = int(np.count_nonzero(actual_status != case.expected_status))
    if mismatch:
        raise BenchmarkError(f"{case.case_id} has {mismatch} status mismatches")
    validity_mismatch = int(
        np.count_nonzero(actual_validity != case.expected_validity)
    )
    if validity_mismatch:
        raise BenchmarkError(
            f"{case.case_id} has {validity_mismatch} output-validity mismatches"
        )
    failed = actual_status != 0
    failed_non_nan = 0
    for value in actual_outputs:
        bits = np.asarray(value[failed], dtype=np.float64).view(np.uint64)
        exponent = bits & np.uint64(0x7FF0000000000000)
        mantissa = bits & np.uint64(0x000FFFFFFFFFFFFF)
        quiet = bits & np.uint64(0x0008000000000000)
        failed_non_nan += int(
            np.count_nonzero(
                (exponent != np.uint64(0x7FF0000000000000))
                | (mantissa == 0)
                | (quiet == 0)
            )
        )
    if failed_non_nan:
        raise BenchmarkError(f"{case.case_id} emitted non-NaN failed coordinates")
    success = actual_status == 0
    if case.direction == "inverse":
        to_ecef = pyproj.Transformer.from_crs(4979, 4978, always_xy=True)
        actual_metric = to_ecef.transform(
            *(value[success] for value in actual_outputs)
        )
        expected_metric = to_ecef.transform(
            *(value[success] for value in case.expected_outputs)
        )
    else:
        actual_metric = tuple(value[success] for value in actual_outputs)
        expected_metric = tuple(value[success] for value in case.expected_outputs)
    residual = np.sqrt(
        sum(
            (np.asarray(actual_metric[index]) - np.asarray(expected_metric[index])) ** 2
            for index in range(3)
        )
    )
    maximum = float(np.max(residual, initial=0.0))
    if not math.isfinite(maximum) or maximum > TOLERANCE_METRES:
        raise BenchmarkError(
            f"{case.case_id} ECEF error {maximum:.17g} exceeds {TOLERANCE_METRES:.17g}"
        )
    return {
        "case_id": case.case_id,
        "rows_by_status": _status_counts(np, actual_status),
        "status_mismatch_count": 0,
        "validity_mismatch_count": 0,
        "failed_row_non_nan_count": 0,
        "maximum_ecef_error_metres": maximum,
        "output_sha256": _output_sha256(actual_outputs, actual_status),
    }


def _measure(core: Any, cp: Any, stream: Any, case: _PreparedCase) -> float:
    start = cp.cuda.Event()
    stop = cp.cuda.Event()
    start.record(stream)
    execution = case.enqueue(core, stream)
    stop.record(stream)
    stop.synchronize()
    elapsed = float(cp.cuda.get_elapsed_time(start, stop))
    case.finish(core, execution)
    if not math.isfinite(elapsed) or elapsed <= 0.0:
        raise BenchmarkError(f"{case.case_id} produced an invalid CUDA-event timing")
    return elapsed


def _power_clock_controls(device: int) -> str:
    command = [
        "nvidia-smi",
        f"--id={device}",
        "--query-gpu=persistence_mode,power.limit,clocks.current.sm,clocks.max.sm",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(
            command, check=True, capture_output=True, text=True, timeout=10
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return "unrecorded"
    output = result.stdout.strip()
    return output if output else "unrecorded"


def _load_qualification(
    path: pathlib.Path,
    library: dict[str, Any],
    source_bundle: dict[str, Any],
    lane: dict[str, Any],
    git_head: str,
) -> str:
    try:
        record = json.loads(path.read_text())
        schema = json.loads(QUALIFICATION_SCHEMA.read_text())
        jsonschema.Draft202012Validator(schema).validate(record)
    except (OSError, UnicodeError, json.JSONDecodeError, jsonschema.ValidationError) as error:
        raise BenchmarkError(f"invalid geocentric qualification record: {error}") from error
    source = record["source_identity"]
    if (
        source["git_head"] != git_head
        or source["git_status"] != ""
        or source["library"]["sha256"] != library["sha256"]
        or source["source_bundle"]["sha256"] != source_bundle["sha256"]
        or record["lane"]["device_uuid"] != lane["device_uuid"]
        or record["lane"]["driver_version"] != lane["driver_version"]
        or record["lane"]["runtime_version"] != lane["runtime_version"]
    ):
        raise BenchmarkError(
            "geocentric qualification record does not identify this source, library, and CUDA lane"
        )
    return _sha256(path)


def _validate_schema(record: dict[str, Any]) -> None:
    try:
        schema = json.loads(SCHEMA.read_text())
        jsonschema.Draft202012Validator.check_schema(schema)
        jsonschema.Draft202012Validator(schema).validate(record)
    except (OSError, UnicodeError, json.JSONDecodeError, jsonschema.ValidationError) as error:
        raise BenchmarkError(f"performance record failed schema validation: {error}") from error


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", default="target/release/libcugeo_proj.so")
    parser.add_argument("--qualification", type=pathlib.Path)
    parser.add_argument("--output", default=".local-evidence/geocentric-performance.json")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--rows", type=int, default=1_000_000)
    parser.add_argument("--warmups", type=int, default=20)
    parser.add_argument("--samples", type=int, default=102)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--preflight-output", type=pathlib.Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.rows <= 0 or args.warmups < 0 or args.samples <= 0:
        raise SystemExit("rows and samples must be positive; warmups must be nonnegative")
    sampling_floor = args.warmups >= 20 and args.samples >= 102 and args.samples % 2 == 0
    if not args.preflight and not sampling_floor:
        raise SystemExit("formal evidence requires at least 20 warmups and 102 even samples")
    if not args.preflight and args.qualification is None:
        raise SystemExit("formal evidence requires --qualification")
    if not args.preflight and args.preflight_output is not None:
        raise SystemExit("--preflight-output requires --preflight")

    git_status = qualify_geocentric._git(["status", "--short", "--untracked-files=all"])
    if git_status and not args.preflight:
        print("benchmark refused: formal evidence requires a clean source tree", file=sys.stderr)
        return 2
    library_path = pathlib.Path(args.library)
    if not library_path.is_absolute():
        library_path = ROOT / library_path
    cases: list[_PreparedCase] = []
    try:
        np, cp, pyproj, cugeo_proj = qualify_geocentric._runtime(
            library_path, args.device
        )
        from cugeo.proj import _core as core

        library = loaded_library_identity(cugeo_proj)
        embedded = qualify_geocentric._embedded_runtime_identity(cugeo_proj)
        source_bundle = source_bundle_identity(
            release_source_paths(GEOCENTRIC_GENERATOR)
        )
        git_head = qualify_geocentric._git(["rev-parse", "HEAD"])
        lane = cuda_runtime_lane(cp)
        qualification_sha = None
        if args.qualification is not None:
            qualification_sha = _load_qualification(
                args.qualification.resolve(), library, source_bundle, lane, git_head
            )
        stream = cp.cuda.Stream(non_blocking=True)
        for profile_index, profile in enumerate(PROFILE_CASES):
            for corpus in CORPORA:
                cases.append(
                    _prepare_case(
                        np,
                        cp,
                        pyproj,
                        cugeo_proj,
                        core,
                        stream,
                        profile,
                        corpus,
                        args.rows,
                        profile_index,
                    )
                )
        correctness = [
            _execute_correctness(np, cp, pyproj, core, stream, case)
            for case in cases
        ]
        case_order = [case.case_id for case in cases]
        for round_index in range(args.warmups):
            offset = round_index % len(cases)
            for case in cases[offset:] + cases[:offset]:
                _measure(core, cp, stream, case)
        rounds = []
        retained: dict[str, list[float]] = {case.case_id: [] for case in cases}
        for round_index in range(args.samples):
            offset = round_index % len(cases)
            order = cases[offset:] + cases[:offset]
            elapsed: dict[str, float] = {}
            for case in order:
                value = _measure(core, cp, stream, case)
                elapsed[case.case_id] = value
                retained[case.case_id].append(value)
            rounds.append(
                {
                    "index": round_index,
                    "order": [case.case_id for case in order],
                    "elapsed_ms": elapsed,
                }
            )
        summaries = []
        for case in cases:
            samples = retained[case.case_id]
            median = _nearest_rank(samples, 0.5)
            summaries.append(
                {
                    "case_id": case.case_id,
                    "operation_id": case.operation_id,
                    "direction": case.direction,
                    "corpus": case.corpus,
                    "dimensions": case.dimensions,
                    "semantic_fingerprint": case.explain["semantic_fingerprint"],
                    "prepared_source_digest": case.prepared["source_digest"],
                    "cuda_artifacts": list(case.cuda_artifacts),
                    "argument_layout_version": 1,
                    "samples": len(samples),
                    "median_ms": median,
                    "p97_5_ms": _nearest_rank(samples, 0.975),
                    "median_coordinates_per_second": args.rows / (median / 1_000.0),
                }
            )
        controls = _power_clock_controls(args.device)
        reason = None
        if args.preflight:
            reasons = []
            if git_status:
                reasons.append("source-tree-dirty")
            if qualification_sha is None:
                reasons.append("formal-geocentric-qualification-not-supplied")
            if not sampling_floor:
                reasons.append("release-sampling-floor-not-met")
            if controls == "unrecorded":
                reasons.append("power-clock-controls-unrecorded")
            reason = ",".join(reasons) if reasons else "preflight-requested"
        record = {
            "schema": (
                "cugeo.proj.geocentric-performance-preflight.v1"
                if args.preflight
                else "cugeo.proj.geocentric-performance.v1"
            ),
            "qualification_status": "preflight-only" if args.preflight else "evidence",
            "reason": reason,
            "identity": {
                "git_head": git_head,
                "git_status": git_status,
                "source_tree_clean": not bool(git_status),
                "source_bundle_sha256": source_bundle["sha256"],
                "library": library,
                "registry_sha256": embedded["registry_sha256"],
                "cuda_source_sha256": embedded["cuda_source_sha256"],
                "benchmark_sha256": _sha256(pathlib.Path(__file__)),
                "schema_sha256": _sha256(SCHEMA),
                "workloads_sha256": _sha256(ROOT / "tools/geocentric_workloads.py"),
                "qualification_record_sha256": qualification_sha,
                "cugeo_proj_version": cugeo_proj.__version__,
                "cupy_version": cp.__version__,
                "pyproj_version": pyproj.__version__,
                "proj_version": pyproj.proj_version_str,
                "proj_network_enabled": False,
                "cuda": lane,
                "power_clock_controls": controls,
            },
            "configuration": {
                "rows": args.rows,
                "warmups": args.warmups,
                "samples_per_case": args.samples,
                "release_sampling_floor_met": sampling_floor,
                "seed": SEED,
                "dtype": "float64",
                "layout": "contiguous-soa",
                "stream": "non-blocking non-default caller stream",
                "timed_boundary": "device-resident-enqueue-through-kernel-completion",
                "planning_included": False,
                "allocation_included": False,
                "transfers_included": False,
                "synchronization_included": True,
                "result_materialization_included": False,
                "correctness_oracle": "cugeo-proj-host-PROJ-network-disabled",
                "corpora": list(CORPORA),
                "case_order": case_order,
            },
            "correctness": correctness,
            "rounds": rounds,
            "summaries": summaries,
        }
        _validate_schema(record)
    except (BenchmarkError, qualify_geocentric.QualificationError) as error:
        print(f"geocentric benchmark unavailable: {error}", file=sys.stderr)
        return 2
    finally:
        for case in cases:
            case.close()

    if args.preflight and args.preflight_output is None:
        print(json.dumps(record, indent=2))
    elif args.preflight:
        output = args.preflight_output
        if not output.is_absolute():
            output = ROOT / output
        output.parent.mkdir(parents=True, exist_ok=True)
        prepare_output(output).write_text(json.dumps(record, indent=2) + "\n")
        print(f"wrote {output}; {len(cases)} preflight cases; pass")
    else:
        output = pathlib.Path(args.output)
        if not output.is_absolute():
            output = ROOT / output
        output.parent.mkdir(parents=True, exist_ok=True)
        prepare_output(output).write_text(json.dumps(record, indent=2) + "\n")
        print(f"wrote {output}; {len(cases)} cases; pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
