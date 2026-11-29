#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AF1 stage-separated CUDA affine baseline and evidence packet writer.

The runner never infers GPU performance from process wall time.  A measured
lane must come from ``benchmark_affine_stages.cu`` and carry same-stream CUDA
event samples plus exact correctness and route receipts.  Without a visible
device it emits a schema-valid no-device packet for the complete frozen matrix.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.characterization.common import (  # noqa: E402
    atomic_write_json,
    environment_identity,
    repository_identity,
    sha256_bytes,
    sha256_file,
    timing_summary,
    utc_now,
    validate_named,
)

SCHEMA_ID = "https://cugeo-raster.local/schemas/affine-baseline-packet-v1.json"
SCHEMA_NAME = "affine-baseline-packet.schema.json"
AGREEMENT_SCHEMA_NAME = "affine-repeat-agreement.schema.json"
RAW_SCHEMA = "cugeo.raster.affine-stage-raw/v1"
OUTPUT_SQUARES = (64, 256, 512, 2048, 4096)
BANDS = (1, 3, 4)
WARMUPS = 5
REPETITIONS = 30
RUN_GROUPS = 2
TIMEOUT_SECONDS = 300
REPEAT_MEDIAN_MAX_RELATIVE_DELTA = 0.10
TRANSFORM = [0.375, 1.0, 0.0, 0.375, 0.0, 1.0]

# One generic physical layout for each band cell, plus reachable qualified
# pitched-BIP specialization cells. The logical recipe is identical.
GENERIC_LAYOUT = {1: "general-strided", 3: "pitched-bil", 4: "pitched-bsq"}


def lane_specs() -> list[dict[str, Any]]:
    lanes: list[dict[str, Any]] = []
    for size in OUTPUT_SQUARES:
        for bands in BANDS:
            lanes.append(
                {
                    "width": size,
                    "height": size,
                    "bands": bands,
                    "layout": GENERIC_LAYOUT[bands],
                    "backend": "cuda-generic",
                }
            )
            # Every C1 view is deliberately single-band/generic in the public
            # CUDA classifier because its interleave is physically ambiguous.
            # The native restricted predicate mirrors that contract.
            if bands in (3, 4):
                lanes.append(
                    {
                        "width": size,
                        "height": size,
                        "bands": bands,
                        "layout": "pitched-bip",
                        "backend": "cuda-u16-bip-pixel-double",
                    }
                )
    return lanes


def lane_id(spec: dict[str, Any]) -> str:
    return (
        f"{spec['backend']}.u16.c{spec['bands']}.{spec['layout']}."
        f"{spec['width']}x{spec['height']}.nearest-offset-0p375"
    )


def protocol() -> dict[str, Any]:
    return {
        "output_squares": list(OUTPUT_SQUARES),
        "bands": list(BANDS),
        "layouts": ["pitched-bip", "pitched-bil", "pitched-bsq", "general-strided"],
        "backends": ["cuda-generic", "cuda-u16-bip-pixel-double"],
        "dtype": "uint16",
        "interpolation": "nearest",
        "transform": TRANSFORM,
        "warmups": WARMUPS,
        "repetitions": REPETITIONS,
        "run_groups": RUN_GROUPS,
        "timeout_seconds": TIMEOUT_SECONDS,
        "stream": "explicit-non-default",
        "cache_policy": "not-applicable-device-resident-compute",
        "power_clock_controlled": False,
        "correctness_oracle": "exact-host-affine-v1-plus-cross-backend",
        "thresholds": {
            "compute_specialization_minimum_speedup": 1.15,
            "representative_lane_count": 2,
            "maximum_required_lane_regression": 0.05,
        },
    }


def _dirty_paths() -> list[str]:
    completed = subprocess.run(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        check=False,
    )
    return sorted(
        path
        for line in completed.stdout.splitlines()
        for path in line[3:].split(" -> ")
        if path
    )


def _artifact(path: pathlib.Path | None, version: str | None) -> dict[str, Any]:
    if path is None:
        return {
            "status": "unavailable",
            "path": None,
            "sha256": None,
            "version": version,
        }
    resolved = path.resolve(strict=True)
    return {
        "status": "used",
        "path": str(resolved),
        "sha256": sha256_file(resolved),
        "version": version,
    }


def compiler_identity() -> dict[str, Any]:
    configured = os.environ.get("CUDACXX")
    if configured:
        resolved = shutil.which(configured)
        candidate = pathlib.Path(resolved) if resolved else pathlib.Path(configured)
    elif os.environ.get("CUDA_HOME"):
        candidate = pathlib.Path(os.environ["CUDA_HOME"]) / "bin/nvcc"
    else:
        found = shutil.which("nvcc")
        candidate = (
            pathlib.Path(found) if found else pathlib.Path("/usr/local/cuda/bin/nvcc")
        )
    if not candidate.is_file():
        return _artifact(None, "nvcc was not found")
    completed = subprocess.run(
        [str(candidate), "--version"],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=10,
        check=False,
    )
    version = completed.stdout.strip() if completed.returncode == 0 else None
    return _artifact(candidate, version)


def executable_identity(engine: pathlib.Path | None) -> dict[str, Any]:
    if engine is None:
        return {"status": "not-supplied", "path": None, "sha256": None, "version": None}
    return _artifact(engine, RAW_SCHEMA)


def _stable_environment(environment: dict[str, Any]) -> dict[str, Any]:
    """Remove observations which are expected to move between matched runs."""

    stable = copy.deepcopy(environment)
    stable.pop("sha256", None)
    stable.pop("comparison_sha256", None)
    storage = stable.get("storage")
    if isinstance(storage, dict):
        storage.pop("free_bytes", None)
    topology = stable.get("cpu_topology")
    if isinstance(topology, str):
        try:
            parsed = json.loads(topology)
        except json.JSONDecodeError:
            pass
        else:
            rows = parsed.get("lscpu")
            if isinstance(rows, list):
                parsed["lscpu"] = [
                    row
                    for row in rows
                    if not (
                        isinstance(row, dict)
                        and row.get("field") == "CPU(s) scaling MHz:"
                    )
                ]
                stable["cpu_topology"] = json.dumps(
                    parsed, sort_keys=True, separators=(",", ":")
                )
    return stable


def _environment_hashes(environment: dict[str, Any]) -> tuple[str, str]:
    full = copy.deepcopy(environment)
    full.pop("sha256", None)
    full.pop("comparison_sha256", None)
    full_hash = sha256_bytes(
        json.dumps(full, sort_keys=True, separators=(",", ":")).encode()
    )
    stable_hash = sha256_bytes(
        json.dumps(
            _stable_environment(full), sort_keys=True, separators=(",", ":")
        ).encode()
    )
    return full_hash, stable_hash


def _validate_environment_identity(environment: dict[str, Any]) -> None:
    full_hash, stable_hash = _environment_hashes(environment)
    if environment.get("sha256") != full_hash:
        raise ValueError("environment full identity hash is stale or corrupt")
    if environment.get("comparison_sha256") != stable_hash:
        raise ValueError("environment stable comparison hash is stale or corrupt")


def identity(engine: pathlib.Path | None, runtime: dict[str, Any]) -> dict[str, Any]:
    repository = repository_identity(["cuda"])
    digest = hashlib.sha256(b"cugeo.raster.af1-benchmark-source-v1\0")
    for relative in (
        "benchmarks/benchmark_affine_baseline.py",
        "benchmarks/benchmark_affine_stages.cu",
        "benchmarks/characterization/schemas/affine-baseline-packet.schema.json",
        "benchmarks/characterization/schemas/affine-repeat-agreement.schema.json",
        "benchmarks/run_affine_baseline.sh",
    ):
        digest.update(relative.encode())
        digest.update(b"\0")
        digest.update((ROOT / relative).read_bytes())
        digest.update(b"\0")
    compiled_sms = repository["compiled_sms"]
    if compiled_sms is None:
        value = os.environ.get("CUGEO_RASTER_CUDA_ARCH")
        compiled_sms = [value] if value else None
    environment = environment_identity(ROOT)
    environment.pop("gpu_probe", None)
    environment.pop("sha256", None)
    environment.pop("comparison_sha256", None)
    environment["gpu_identity"] = "identity.runtime.selected_device is authoritative"
    environment["sha256"], environment["comparison_sha256"] = _environment_hashes(
        environment
    )
    return {
        "revision": repository["revision"],
        "dirty": repository["dirty"],
        "dirty_paths": _dirty_paths(),
        "dirty_source_sha256": repository["dirty_source_sha256"],
        "cargo_lock_sha256": repository["cargo_lock_sha256"],
        "benchmark_source_sha256": digest.hexdigest(),
        "build_profile": "release",
        "features": ["cuda"],
        "compiled_sms": compiled_sms,
        "compiler": compiler_identity(),
        "benchmark_executable": executable_identity(engine),
        "runtime": runtime,
        "environment": environment,
    }


def source_identity() -> dict[str, Any]:
    generator = ROOT / "benchmarks/benchmark_affine_stages.cu"
    return {
        "kind": "deterministic-generated",
        "recipe": "uint16 value = (row_major_logical_index * 17 + 23) % 65521",
        "seed": None,
        "generator_path": "benchmarks/benchmark_affine_stages.cu",
        "generator_sha256": sha256_file(generator),
        "provenance": "first-party cugeo-raster AF1 generated source; no external fixture bytes",
        "license": "Apache-2.0",
    }


def stage(
    availability: str,
    clock: str,
    boundary: str,
    samples: list[int] | None = None,
    fusion: str | None = None,
) -> dict[str, Any]:
    values = samples or []
    return {
        "availability": availability,
        "clock": clock,
        "boundary": boundary,
        "fusion": fusion,
        "samples_ns": values,
        "summary_ns": timing_summary(values),
    }


def unavailable_stages(reason: str) -> dict[str, Any]:
    return {
        "plan": stage("unavailable", "none", f"plan creation: {reason}"),
        "prepare": stage("unavailable", "none", f"CUDA preparation: {reason}"),
        "grid_generation": stage(
            "fused",
            "none",
            "affine coordinate evaluation occurs in the sampling kernel",
            fusion="sampling_status_validity",
        ),
        "submission": stage("unavailable", "none", f"validated enqueue: {reason}"),
        "sampling_status_validity": stage(
            "unavailable",
            "none",
            f"same-stream fused sampling/status/validity kernels: {reason}",
        ),
        "device_completion_wait": stage(
            "unavailable", "none", f"host wait for owned completion event: {reason}"
        ),
        "caller_wall": stage(
            "unavailable", "none", f"enqueue through successful wait: {reason}"
        ),
    }


def workload(spec: dict[str, Any], raw: dict[str, Any] | None = None) -> dict[str, Any]:
    pixels = spec["width"] * spec["height"]
    logical = pixels * spec["bands"] * 2
    raw_workload = raw.get("workload", {}) if raw else {}
    return {
        **spec,
        "dtype": "uint16",
        "interpolation": "nearest",
        "transform": TRANSFORM,
        "source_row_stride_bytes": raw_workload.get("source_row_stride_bytes"),
        "destination_row_stride_bytes": raw_workload.get(
            "destination_row_stride_bytes"
        ),
        "source_extent_bytes": raw_workload.get("source_extent_bytes"),
        "destination_extent_bytes": raw_workload.get("destination_extent_bytes"),
        "logical_raster_bytes": logical,
        "status_bytes": pixels,
        "validity_bytes": (pixels + 7) // 8,
        "launch_count": raw_workload.get("launch_count"),
    }


def empty_correctness() -> dict[str, Any]:
    return {
        "status": "not-run",
        "pixels_exact": None,
        "status_exact": None,
        "validity_exact": None,
        "padding_exact": None,
        "unused_validity_bits_exact": None,
        "route_exact": None,
        "fingerprints": {
            "algorithm": "fnv1a64-logical-order-v1",
            "source": None,
            "pixels": None,
            "status": None,
            "validity": None,
        },
    }


def empty_resources() -> dict[str, Any]:
    return {
        "caller_allocation_count": None,
        "caller_capacity_bytes": None,
        "planned_live_bytes": None,
        "measured_peak_live_bytes": None,
        "cugeo_raster_allocation_count": None,
        "cugeo_raster_owned_bytes": None,
        "setup_h2d_bytes_excluded": None,
        "validation_d2h_bytes_excluded": None,
        "h2d_bytes_inside_timing": None,
        "d2h_bytes_inside_timing": None,
        "d2d_bytes_inside_timing": None,
        "known_foreign_bytes": None,
        "unknown_foreign_scope": "CUDA runtime/driver allocations were not observed",
        "memory_budget_bytes": None,
        "capacity_one_byte_below_test": "not-run",
    }


def unavailable_lane(spec: dict[str, Any], status: str, reason: str) -> dict[str, Any]:
    return {
        "id": lane_id(spec),
        "status": status,
        "reason": reason,
        "workload": workload(spec),
        "runtime": None,
        "stages": unavailable_stages(reason),
        "run_groups": [],
        "correctness": empty_correctness(),
        "resources": empty_resources(),
        "route_receipt": None,
    }


def validate_raw(raw: dict[str, Any], spec: dict[str, Any]) -> None:
    if raw.get("schema") != RAW_SCHEMA:
        raise ValueError("engine returned an unsupported raw schema")
    expected = {
        key: spec[key] for key in ("width", "height", "bands", "layout", "backend")
    }
    observed = raw.get("workload", {})
    if any(observed.get(key) != value for key, value in expected.items()):
        raise ValueError(f"engine workload differs from requested lane {lane_id(spec)}")
    if raw.get("warmups") != WARMUPS:
        raise ValueError("engine did not return exactly five warmups")
    if (
        len(raw.get("cold_plan_ns", [])) != 5
        or len(raw.get("cold_prepare_ns", [])) != 5
    ):
        raise ValueError("engine did not return exactly five cold plan/prepare samples")
    groups = raw.get("run_groups", [])
    if len(groups) != RUN_GROUPS or [group.get("group") for group in groups] != [1, 2]:
        raise ValueError("engine did not return the exact ordered two-group protocol")
    required = (
        "submission_ns",
        "sampling_status_validity_device_ns",
        "device_completion_wait_ns",
        "caller_wall_ns",
    )
    for group in groups:
        for name in required:
            if len(group.get(name, [])) != REPETITIONS:
                raise ValueError(f"run group does not have exactly 30 {name} samples")
    correctness = raw.get("correctness", {})
    for name in (
        "pixels_exact",
        "status_exact",
        "validity_exact",
        "padding_exact",
        "unused_validity_bits_exact",
        "route_exact",
    ):
        if correctness.get(name) is not True:
            raise ValueError(f"timing rejected because correctness.{name} is not true")
    if raw.get("stream") != "explicit-non-default":
        raise ValueError(
            "timing rejected because the caller stream is not explicit/non-default"
        )
    receipt = raw.get("route_receipt", {})
    if (
        receipt.get("layout_conversion_bytes") != 0
        or receipt.get("fallback") is not False
    ):
        raise ValueError("timing rejected because conversion or fallback was observed")
    expected_route = 4 if spec["backend"] == "cuda-generic" else 2
    expected_backend = 2 if spec["backend"] == "cuda-generic" else 5
    if (
        receipt.get("route") != expected_route
        or receipt.get("backend") != expected_backend
    ):
        raise ValueError("typed route receipt differs from the requested lane")
    logical = spec["width"] * spec["height"] * spec["bands"] * 2
    if (
        receipt.get("logical_bytes") != logical
        or receipt.get("output_bytes") != logical
    ):
        raise ValueError("typed route receipt byte counts differ from the workload")
    if correctness.get("fingerprints", {}).get("source") != correctness.get(
        "fingerprints", {}
    ).get("pixels"):
        raise ValueError("analytic identity lane source/output fingerprints differ")
    runtime = raw.get("runtime", {})
    if set(runtime) != {
        "ordinal",
        "uuid",
        "model",
        "driver_version",
        "runtime_version",
    }:
        raise ValueError("engine runtime identity is incomplete")
    resources = raw.get("resources", {})
    capacity = resources.get("caller_capacity_bytes")
    if (
        capacity is None
        or resources.get("planned_live_bytes") != capacity
        or resources.get("measured_peak_live_bytes") != capacity
    ):
        raise ValueError("caller live-allocation accounting is incomplete")
    for name in ("setup_h2d_bytes_excluded", "validation_d2h_bytes_excluded"):
        if not isinstance(resources.get(name), int) or resources[name] < 0:
            raise ValueError(f"resource accounting is missing {name}")


def measured_lane(spec: dict[str, Any], raw: dict[str, Any]) -> dict[str, Any]:
    validate_raw(raw, spec)
    groups = raw["run_groups"]

    def samples(name: str) -> list[int]:
        return [int(value) for group in groups for value in group[name]]

    plan_samples = [int(value) for value in raw["cold_plan_ns"]]
    prepare_samples = [int(value) for value in raw["cold_prepare_ns"]]
    correctness = dict(raw["correctness"])
    correctness["status"] = "passed"
    return {
        "id": lane_id(spec),
        "status": "measured",
        "reason": None,
        "workload": workload(spec, raw),
        "runtime": raw["runtime"],
        "stages": {
            "plan": stage(
                "measured",
                "host-monotonic",
                "cugeo_raster_plan_create only; five fresh plan owners",
                plan_samples,
            ),
            "prepare": stage(
                "measured",
                "host-monotonic",
                "cugeo_raster_prepare_cuda only; five fresh prepared owners",
                prepare_samples,
            ),
            "grid_generation": stage(
                "fused",
                "none",
                "destination-center affine coordinate evaluation is fused into the sampling kernel",
                fusion="sampling_status_validity",
            ),
            "submission": stage(
                "measured",
                "host-monotonic",
                "Rust validation/route binding plus native launch/event submission; no wait",
                samples("submission_ns"),
            ),
            "sampling_status_validity": stage(
                "measured",
                "cuda-event-caller-stream",
                "same-stream event interval bracketing public enqueue; contains the affine kernels and any device-idle submission gap between the start event and first kernel",
                samples("sampling_status_validity_device_ns"),
                fusion="grid_generation,status,validity",
            ),
            "device_completion_wait": stage(
                "measured",
                "host-monotonic",
                "time inside cugeo_raster_execution_wait after enqueue",
                samples("device_completion_wait_ns"),
            ),
            "caller_wall": stage(
                "measured",
                "host-monotonic",
                "cugeo_raster_warp_cuda_enqueue through successful completion wait, including the benchmark stop-event record; allocation, transfer, and receipt query excluded",
                samples("caller_wall_ns"),
            ),
        },
        "run_groups": groups,
        "correctness": correctness,
        "resources": raw["resources"],
        "route_receipt": raw["route_receipt"],
    }


def engine_command(
    engine: pathlib.Path, spec: dict[str, Any], device_ordinal: int
) -> list[str]:
    return [
        str(engine),
        "--device-ordinal",
        str(device_ordinal),
        "--width",
        str(spec["width"]),
        "--height",
        str(spec["height"]),
        "--bands",
        str(spec["bands"]),
        "--layout",
        spec["layout"],
        "--backend",
        spec["backend"],
        "--warmups",
        str(WARMUPS),
        "--repetitions",
        str(REPETITIONS),
        "--run-groups",
        str(RUN_GROUPS),
        "--cold-samples",
        "5",
    ]


def run_engine(
    engine: pathlib.Path, spec: dict[str, Any], device_ordinal: int
) -> dict[str, Any]:
    completed = subprocess.run(
        engine_command(engine, spec, device_ordinal),
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=TIMEOUT_SECONDS,
        check=False,
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise RuntimeError(f"engine exited {completed.returncode}: {detail}")
    try:
        return json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        raise RuntimeError(f"engine did not return one JSON object: {error}") from error


def device_probe(engine: pathlib.Path | None, device_ordinal: int) -> dict[str, Any]:
    if engine is None:
        return {
            "status": "unavailable",
            "reason": "no compiled AF1 engine was supplied for the CUDA runtime probe",
            "selected_device": None,
        }
    try:
        completed = subprocess.run(
            [str(engine), "--probe", "--device-ordinal", str(device_ordinal)],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return {
            "status": "failed",
            "reason": f"CUDA runtime probe failed: {error}",
            "selected_device": None,
        }
    try:
        value = json.loads(completed.stdout)
    except json.JSONDecodeError:
        detail = (
            completed.stderr.strip() or completed.stdout.strip() or "empty probe output"
        )
        return {
            "status": "failed",
            "reason": f"CUDA runtime probe returned invalid JSON: {detail}",
            "selected_device": None,
        }
    if value.get("schema") != "cugeo.raster.affine-device-probe/v1":
        return {
            "status": "failed",
            "reason": "CUDA runtime probe schema mismatch",
            "selected_device": None,
        }
    status = value.get("status")
    if status == "selected" and completed.returncode == 0:
        return {
            "status": "selected",
            "reason": None,
            "selected_device": value.get("selected_device"),
        }
    reason = (
        value.get("reason") or completed.stderr.strip() or "CUDA runtime probe failed"
    )
    if status not in {"no-device", "failed"}:
        status = "failed"
    return {"status": status, "reason": reason, "selected_device": None}


def profiling(device_reason: str | None, device_ordinal: int) -> dict[str, Any]:
    representative = [
        "cuda-generic.u16.c4.pitched-bsq.4096x4096.nearest-offset-0p375",
        "cuda-u16-bip-pixel-double.u16.c4.pitched-bip.4096x4096.nearest-offset-0p375",
        "cuda-u16-bip-pixel-double.u16.c3.pitched-bip.64x64.nearest-offset-0p375",
    ]
    lane_arguments = [
        ("generic-c4-4096", 4096, 4, "pitched-bsq", "cuda-generic"),
        ("pixel-double-c4-4096", 4096, 4, "pitched-bip", "cuda-u16-bip-pixel-double"),
        ("pixel-double-c3-64", 64, 3, "pitched-bip", "cuda-u16-bip-pixel-double"),
    ]

    def arguments(
        size: int, bands: int, layout: str, backend: str, repetitions: int
    ) -> list[str]:
        return [
            "--device-ordinal",
            str(device_ordinal),
            "--width",
            str(size),
            "--height",
            str(size),
            "--bands",
            str(bands),
            "--layout",
            layout,
            "--backend",
            backend,
            "--warmups",
            "5",
            "--repetitions",
            str(repetitions),
            "--run-groups",
            "1",
            "--cold-samples",
            "1",
        ]

    metrics = "dram__bytes_read.sum,dram__bytes_write.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum,smsp__sass_average_branch_targets_threads_uniform.pct,launch__registers_per_thread,sm__warps_active.avg.pct_of_peak_sustained_active,dram__throughput.avg.pct_of_peak_sustained_elapsed"
    return {
        "status": "not-captured",
        "reason": device_reason
        or "baseline must identify a representative bottleneck before capture",
        "representative_lanes": representative,
        "nsys_commands": [
            [
                "nsys",
                "profile",
                "--trace=cuda,nvtx,osrt",
                "--sample=none",
                "--output",
                f"artifacts/af1/{name}-nsys",
                "ENGINE",
                *arguments(size, bands, layout, backend, 30),
            ]
            for name, size, bands, layout, backend in lane_arguments
        ],
        "ncu_commands": [
            [
                "ncu",
                "--target-processes",
                "all",
                "--kernel-name-base",
                "demangled",
                "--metrics",
                metrics,
                "--export",
                f"artifacts/af1/{name}-ncu",
                "ENGINE",
                *arguments(size, bands, layout, backend, 1),
            ]
            for name, size, bands, layout, backend in lane_arguments
        ],
        "requested_metrics": [
            "global-load efficiency",
            "source locality",
            "branch divergence",
            "register pressure",
            "occupancy",
            "achieved bandwidth",
            "launch count",
            "synchronization gaps",
        ],
        "artifact_policy": "write-under-ignored-artifacts/af1-only",
    }


def _expected_layout_detail(spec: dict[str, Any], row_stride: int) -> int:
    width = spec["width"]
    bands = spec["bands"]
    layout = spec["layout"]
    if layout == "general-strided":
        return 8
    if layout == "pitched-bip":
        return 1 if row_stride == width * bands * 2 else 2
    if layout == "pitched-bil":
        return 3 if row_stride == width * bands * 2 else 4
    if layout == "pitched-bsq":
        return 5 if row_stride == width * 2 else 6
    raise ValueError(f"unsupported AF1 layout {layout}")


def validate_packet_semantics(
    packet: dict[str, Any], *, small_bip_launch_count: int = 2
) -> None:
    if small_bip_launch_count not in (1, 2):
        raise ValueError("small pitched-BIP launch count must be one or two")
    measured_stage_contract = {
        "plan": (
            "measured",
            "host-monotonic",
            "cugeo_raster_plan_create only; five fresh plan owners",
            None,
        ),
        "prepare": (
            "measured",
            "host-monotonic",
            "cugeo_raster_prepare_cuda only; five fresh prepared owners",
            None,
        ),
        "grid_generation": (
            "fused",
            "none",
            "destination-center affine coordinate evaluation is fused into the sampling kernel",
            "sampling_status_validity",
        ),
        "submission": (
            "measured",
            "host-monotonic",
            "Rust validation/route binding plus native launch/event submission; no wait",
            None,
        ),
        "sampling_status_validity": (
            "measured",
            "cuda-event-caller-stream",
            "same-stream event interval bracketing public enqueue; contains the affine kernels and any device-idle submission gap between the start event and first kernel",
            "grid_generation,status,validity",
        ),
        "device_completion_wait": (
            "measured",
            "host-monotonic",
            "time inside cugeo_raster_execution_wait after enqueue",
            None,
        ),
        "caller_wall": (
            "measured",
            "host-monotonic",
            "cugeo_raster_warp_cuda_enqueue through successful completion wait, including the benchmark stop-event record; allocation, transfer, and receipt query excluded",
            None,
        ),
    }
    group_to_stage = {
        "submission_ns": "submission",
        "sampling_status_validity_device_ns": "sampling_status_validity",
        "device_completion_wait_ns": "device_completion_wait",
        "caller_wall_ns": "caller_wall",
    }
    specs = lane_specs()
    lanes = packet.get("lanes", [])
    expected_ids = [lane_id(spec) for spec in specs]
    actual_ids = [lane.get("id") for lane in lanes]
    if actual_ids != expected_ids or len(set(actual_ids)) != len(expected_ids):
        raise ValueError(
            "packet lanes are not the exact ordered unique 25-lane AF1 matrix"
        )
    for spec, lane in zip(specs, lanes, strict=True):
        for name in ("width", "height", "bands", "layout", "backend"):
            if lane.get("workload", {}).get(name) != spec[name]:
                raise ValueError(f"lane {lane_id(spec)} workload drifted at {name}")
        for stage_name, value in lane["stages"].items():
            if value["summary_ns"] != timing_summary(value["samples_ns"]):
                raise ValueError(
                    f"lane {lane['id']} stage {stage_name} summary does not match samples"
                )
        if lane["status"] == "measured":
            if lane["reason"] is not None or lane["runtime"] is None:
                raise ValueError("measured lane lacks selected runtime identity")
            if len(lane["run_groups"]) != 2 or [
                group.get("group") for group in lane["run_groups"]
            ] != [1, 2]:
                raise ValueError("measured lane lacks exact ordered run groups")
            expected_group_keys = {"group", *group_to_stage}
            for group in lane["run_groups"]:
                if set(group) != expected_group_keys or any(
                    len(group[name]) != 30 for name in group_to_stage
                ):
                    raise ValueError(
                        "measured lane lacks exact run-group fields or sample counts"
                    )
            for raw_name, stage_name in group_to_stage.items():
                concatenated = [
                    value for group in lane["run_groups"] for value in group[raw_name]
                ]
                if lane["stages"][stage_name]["samples_ns"] != concatenated:
                    raise ValueError(
                        f"lane {lane['id']} stage {stage_name} samples differ from run groups"
                    )
            if (
                len(lane["stages"]["plan"]["samples_ns"]) != 5
                or len(lane["stages"]["prepare"]["samples_ns"]) != 5
            ):
                raise ValueError("measured lane lacks five cold plan/prepare samples")
            for stage_name, expected in measured_stage_contract.items():
                observed = lane["stages"][stage_name]
                metadata = (
                    observed["availability"],
                    observed["clock"],
                    observed["boundary"],
                    observed["fusion"],
                )
                if metadata != expected:
                    raise ValueError(
                        f"lane {lane['id']} stage {stage_name} contract drifted"
                    )
            correctness = lane["correctness"]
            if correctness["status"] != "passed" or not all(
                correctness[name] is True
                for name in (
                    "pixels_exact",
                    "status_exact",
                    "validity_exact",
                    "padding_exact",
                    "unused_validity_bits_exact",
                    "route_exact",
                )
            ):
                raise ValueError("measured lane lacks exact correctness")
            if lane["route_receipt"] is None:
                raise ValueError("measured lane lacks a typed route receipt")
            if (
                correctness["fingerprints"]["source"]
                != correctness["fingerprints"]["pixels"]
            ):
                raise ValueError(
                    "measured identity lane source/output fingerprints differ"
                )

            workload = lane["workload"]
            pixels = spec["width"] * spec["height"]
            logical = pixels * spec["bands"] * 2
            validity = (pixels + 7) // 8
            if (
                workload["logical_raster_bytes"] != logical
                or workload["status_bytes"] != pixels
                or workload["validity_bytes"] != validity
                or workload["source_row_stride_bytes"]
                != workload["destination_row_stride_bytes"]
                or workload["source_extent_bytes"]
                != workload["destination_extent_bytes"]
                or workload["launch_count"]
                != (
                    1
                    if spec["backend"] == "cuda-generic"
                    or (
                        spec["width"] == 64
                        and spec["bands"] in (3, 4)
                        and small_bip_launch_count == 1
                    )
                    else 2
                )
            ):
                raise ValueError(
                    f"lane {lane['id']} workload byte/launch accounting drifted"
                )

            receipt = lane["route_receipt"]
            expected_route = 4 if spec["backend"] == "cuda-generic" else 2
            expected_backend = 2 if spec["backend"] == "cuda-generic" else 5
            expected_layout = _expected_layout_detail(
                spec, workload["source_row_stride_bytes"]
            )
            if (
                receipt["route"] != expected_route
                or receipt["backend"] != expected_backend
                or receipt["source_layout"] != expected_layout
                or receipt["destination_layout"] != expected_layout
                or receipt["logical_bytes"] != logical
                or receipt["output_bytes"] != logical
                or receipt["layout_conversion_bytes"] != 0
                or receipt["allocation_count"] != 0
                or receipt["allocated_bytes"] != 0
                or receipt["host_to_device_transfer_bytes"] != 0
                or receipt["device_to_host_transfer_bytes"] != 0
                or receipt["device_to_device_transfer_bytes"] != 0
                or receipt["fallback"] is not False
            ):
                raise ValueError(f"lane {lane['id']} route receipt is incoherent")

            resources = lane["resources"]
            caller_bytes = (
                workload["source_extent_bytes"]
                + workload["destination_extent_bytes"]
                + pixels
                + validity
            )
            setup_h2d = (
                workload["source_extent_bytes"] + workload["destination_extent_bytes"]
            )
            if (
                resources["caller_allocation_count"] != 4
                or resources["caller_capacity_bytes"] != caller_bytes
                or resources["planned_live_bytes"] != caller_bytes
                or resources["measured_peak_live_bytes"] != caller_bytes
                or resources["cugeo_raster_allocation_count"] != 0
                or resources["cugeo_raster_owned_bytes"] != 0
                or resources["setup_h2d_bytes_excluded"] != setup_h2d
                or resources["validation_d2h_bytes_excluded"] != caller_bytes
                or resources["h2d_bytes_inside_timing"] != 0
                or resources["d2h_bytes_inside_timing"] != 0
                or resources["d2d_bytes_inside_timing"] != 0
                or resources["known_foreign_bytes"] != 0
                or resources["unknown_foreign_scope"]
                != "CUDA runtime event and context allocator metadata"
                or resources["memory_budget_bytes"] is not None
                or resources["capacity_one_byte_below_test"]
                != "not-applicable-caller-owned"
            ):
                raise ValueError(f"lane {lane['id']} resource accounting is incoherent")
        else:
            expected_stages = unavailable_stages(lane["reason"])
            for stage_name, expected in expected_stages.items():
                observed = lane["stages"][stage_name]
                for name in ("availability", "clock", "boundary", "fusion"):
                    if observed[name] != expected[name]:
                        raise ValueError(
                            f"unmeasured lane {lane['id']} stage contract drifted"
                        )
            if (
                lane["reason"] is None
                or lane["runtime"] is not None
                or lane["run_groups"]
                or lane["route_receipt"] is not None
            ):
                raise ValueError("unmeasured lane carries measured state")
            if any(value["samples_ns"] for value in lane["stages"].values()):
                raise ValueError("unmeasured lane carries timing samples")
            if lane["correctness"]["status"] != "not-run":
                raise ValueError("unmeasured lane claims correctness")
            nullable_resources = (
                "caller_allocation_count",
                "caller_capacity_bytes",
                "planned_live_bytes",
                "measured_peak_live_bytes",
                "cugeo_raster_allocation_count",
                "cugeo_raster_owned_bytes",
                "setup_h2d_bytes_excluded",
                "validation_d2h_bytes_excluded",
                "h2d_bytes_inside_timing",
                "d2h_bytes_inside_timing",
                "d2d_bytes_inside_timing",
                "known_foreign_bytes",
                "memory_budget_bytes",
            )
            if any(lane["resources"][name] is not None for name in nullable_resources):
                raise ValueError("unmeasured lane claims resource observations")
    status = packet["status"]
    _validate_environment_identity(packet["identity"]["environment"])
    lane_statuses = [lane["status"] for lane in lanes]
    if status == "measured" and any(value != "measured" for value in lane_statuses):
        raise ValueError("top-level measured packet contains an unmeasured lane")
    if status == "measured":
        identity_value = packet["identity"]
        if (
            identity_value["compiler"]["status"] != "used"
            or identity_value["benchmark_executable"]["status"] != "used"
            or identity_value["runtime"]["status"] != "selected"
        ):
            raise ValueError(
                "measured packet lacks compiler/executable/selected-runtime identity"
            )
        selected = identity_value["runtime"]["selected_device"]
        if any(lane["runtime"] != selected for lane in lanes):
            raise ValueError(
                "measured lanes disagree with the selected runtime identity"
            )
    if status in {"no-device", "unavailable"} and any(
        value != status for value in lane_statuses
    ):
        raise ValueError(f"top-level {status} packet has incoherent lane states")
    if status == "failed" and (
        "failed" not in lane_statuses
        or any(value not in {"measured", "failed"} for value in lane_statuses)
    ):
        raise ValueError("top-level failed packet has incoherent lane states")


def _relative_delta(first: float, second: float) -> float:
    denominator = (first + second) / 2.0
    return 0.0 if denominator == 0.0 else abs(first - second) / denominator


def _agreement_source_sha256() -> str:
    digest = hashlib.sha256(b"cugeo.raster.affine-repeat-agreement-source-v1\0")
    for relative in (
        "benchmarks/benchmark_affine_baseline.py",
        "benchmarks/characterization/common.py",
        "benchmarks/characterization/schemas/affine-baseline-packet.schema.json",
        "benchmarks/characterization/schemas/affine-repeat-agreement.schema.json",
    ):
        digest.update(relative.encode())
        digest.update(b"\0")
        digest.update((ROOT / relative).read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def validate_agreement_receipt(receipt: dict[str, Any]) -> None:
    validate_named(receipt, AGREEMENT_SCHEMA_NAME)
    expected_ids = [lane_id(spec) for spec in lane_specs()]
    actual_ids = [lane.get("id") for lane in receipt.get("lanes", [])]
    if actual_ids != expected_ids or len(set(actual_ids)) != len(expected_ids):
        raise ValueError("agreement receipt lacks the exact ordered unique AF1 lanes")
    threshold = receipt["threshold"]["maximum_median_relative_delta"]
    if threshold != REPEAT_MEDIAN_MAX_RELATIVE_DELTA:
        raise ValueError("agreement receipt threshold drifted")
    if len(receipt["packets"]) != 2:
        raise ValueError("agreement receipt must identify exactly two packets")
    for artifact in receipt["packets"]:
        path = artifact["path"]
        digest = artifact["sha256"]
        if (path is None) != (digest is None):
            raise ValueError("agreement packet path/hash presence is incoherent")
        if path is not None:
            packet_path = pathlib.Path(path)
            if not packet_path.is_file() or sha256_file(packet_path) != digest:
                raise ValueError(
                    "agreement packet path/hash does not identify its file"
                )
    identity_value = receipt["identity"]
    expected_schema_hash = sha256_file(
        ROOT / "benchmarks/characterization/schemas" / AGREEMENT_SCHEMA_NAME
    )
    if identity_value["agreement_schema_sha256"] != expected_schema_hash:
        raise ValueError("agreement schema digest is stale or corrupt")
    if identity_value["agreement_source_sha256"] != _agreement_source_sha256():
        raise ValueError("agreement checker source digest is stale or corrupt")
    maximums = {
        name: max(lane["median_relative_delta"][name] for lane in receipt["lanes"])
        for name in ("sampling_status_validity", "caller_wall")
    }
    if receipt["maximum_median_relative_delta"] != maximums:
        raise ValueError("agreement maximums do not match the lane deltas")
    if any(value > threshold for value in maximums.values()):
        raise ValueError("agreement receipt exceeds its repeat threshold")


def compare_packets(
    first: dict[str, Any],
    second: dict[str, Any],
    first_path: pathlib.Path | None = None,
    second_path: pathlib.Path | None = None,
    *,
    small_bip_launch_count: int = 2,
) -> dict[str, Any]:
    """Validate two measured packets and return a compact agreement receipt."""

    for packet in (first, second):
        validate_packet_semantics(packet, small_bip_launch_count=small_bip_launch_count)
        validate_named(packet, SCHEMA_NAME)
        if packet["status"] != "measured":
            raise ValueError("repeat agreement requires two measured packets")
    identity_fields = (
        "revision",
        "dirty",
        "dirty_source_sha256",
        "cargo_lock_sha256",
        "benchmark_source_sha256",
        "build_profile",
        "features",
        "compiled_sms",
    )
    for name in identity_fields:
        if first["identity"][name] != second["identity"][name]:
            raise ValueError(f"repeat identity differs at {name}")
    for section, names in (
        ("compiler", ("sha256", "version")),
        ("benchmark_executable", ("sha256", "version")),
    ):
        for name in names:
            if first["identity"][section][name] != second["identity"][section][name]:
                raise ValueError(f"repeat identity differs at {section}.{name}")
    if first["identity"]["runtime"] != second["identity"]["runtime"]:
        raise ValueError("repeat CUDA runtime/device identity differs")
    first_stable_environment = _stable_environment(first["identity"]["environment"])
    second_stable_environment = _stable_environment(second["identity"]["environment"])
    if first_stable_environment != second_stable_environment:
        raise ValueError("repeat stable environment identity differs")
    _, stable_environment_hash = _environment_hashes(first["identity"]["environment"])
    if first["source"] != second["source"] or first["protocol"] != second["protocol"]:
        raise ValueError("repeat source or protocol differs")

    lane_receipts: list[dict[str, Any]] = []
    for before, after in zip(first["lanes"], second["lanes"], strict=True):
        if before["id"] != after["id"]:
            raise ValueError("repeat lane order differs")
        for name in ("workload", "correctness", "resources", "route_receipt"):
            if before[name] != after[name]:
                raise ValueError(f"repeat lane {before['id']} differs at {name}")
        deltas: dict[str, float] = {}
        for stage_name in ("sampling_status_validity", "caller_wall"):
            first_median = before["stages"][stage_name]["summary_ns"]["median"]
            second_median = after["stages"][stage_name]["summary_ns"]["median"]
            assert first_median is not None and second_median is not None
            deltas[stage_name] = _relative_delta(first_median, second_median)
        lane_receipts.append({"id": before["id"], "median_relative_delta": deltas})
    maximums = {
        name: max(lane["median_relative_delta"][name] for lane in lane_receipts)
        for name in ("sampling_status_validity", "caller_wall")
    }
    if any(value > REPEAT_MEDIAN_MAX_RELATIVE_DELTA for value in maximums.values()):
        raise ValueError(
            "repeat stage-median disagreement exceeds "
            f"{REPEAT_MEDIAN_MAX_RELATIVE_DELTA:.0%}: {maximums}"
        )

    def packet_artifact(path: pathlib.Path | None) -> dict[str, Any]:
        if path is None:
            return {"path": None, "sha256": None}
        return {"path": str(path), "sha256": sha256_file(path)}

    receipt = {
        "schema": "cugeo.raster.affine-repeat-agreement/v1",
        "status": "passed",
        "threshold": {
            "maximum_median_relative_delta": REPEAT_MEDIAN_MAX_RELATIVE_DELTA
        },
        "packets": [packet_artifact(first_path), packet_artifact(second_path)],
        "identity": {
            "revision": first["identity"]["revision"],
            "dirty_source_sha256": first["identity"]["dirty_source_sha256"],
            "benchmark_source_sha256": first["identity"]["benchmark_source_sha256"],
            "benchmark_executable_sha256": first["identity"]["benchmark_executable"][
                "sha256"
            ],
            "environment_comparison_sha256": stable_environment_hash,
            "agreement_schema_sha256": sha256_file(
                ROOT / "benchmarks/characterization/schemas" / AGREEMENT_SCHEMA_NAME
            ),
            "agreement_source_sha256": _agreement_source_sha256(),
            "runtime": first["identity"]["runtime"],
        },
        "maximum_median_relative_delta": maximums,
        "lanes": lane_receipts,
    }
    validate_agreement_receipt(receipt)
    return receipt


def build_packet(
    engine: pathlib.Path | None,
    force_no_device: bool = False,
    device_ordinal: int = 0,
    small_bip_launch_count: int = 2,
) -> dict[str, Any]:
    runtime = device_probe(engine, device_ordinal)
    if force_no_device:
        runtime = {
            "status": "no-device",
            "reason": "forced no-device packet for protocol validation",
            "selected_device": None,
        }
    lanes: list[dict[str, Any]] = []
    if runtime["status"] == "no-device":
        reason = runtime["reason"]
        lanes = [unavailable_lane(spec, "no-device", reason) for spec in lane_specs()]
        status = "no-device"
    elif runtime["status"] == "unavailable":
        reason = runtime["reason"]
        lanes = [unavailable_lane(spec, "unavailable", reason) for spec in lane_specs()]
        status = "unavailable"
    elif runtime["status"] == "failed":
        reason = runtime["reason"]
        lanes = [unavailable_lane(spec, "failed", reason) for spec in lane_specs()]
        status = "failed"
    else:
        assert engine is not None
        failures: list[str] = []
        for spec in lane_specs():
            try:
                raw = run_engine(engine, spec, device_ordinal)
                if raw.get("runtime") != runtime["selected_device"]:
                    raise ValueError(
                        "lane runtime identity differs from the selected probe device"
                    )
                lanes.append(measured_lane(spec, raw))
            except Exception as error:  # retain complete matrix and exact failure
                lane_reason = str(error)
                failures.append(f"{lane_id(spec)}: {lane_reason}")
                lanes.append(unavailable_lane(spec, "failed", lane_reason))
        if failures:
            status, reason = "failed", "; ".join(failures)
        else:
            status, reason = "measured", None
    measured = status == "measured"
    packet = {
        "$schema": SCHEMA_ID,
        "schema_version": 1,
        "packet_type": "affine-stage-baseline",
        "status": status,
        "reason": reason,
        "generated_at": utc_now(),
        "identity": identity(engine, runtime),
        "source": source_identity(),
        "protocol": protocol(),
        "lanes": lanes,
        "profiling": profiling(None if measured else reason, device_ordinal),
        "conclusion": {
            "promotion_decision": (
                "none-baseline-only"
                if measured
                else {
                    "failed": "blocked-failed-run",
                    "unavailable": "blocked-unavailable",
                    "no-device": "blocked-no-device",
                }[status]
            ),
            "bottlenecks": [],
            "claims_allowed": (
                [
                    "stage-separated measurements only; no optimization promotion decision"
                ]
                if measured
                else [
                    "protocol and environment availability only; no GPU performance claim"
                ]
            ),
            "remaining_gate": (
                "capture matched same-host repeat runs with uncontrolled power/clocks, attribute at least two bottleneck classes, then capture representative Nsight evidence"
                if measured
                else "run the compiled engine twice on one controlled visible CUDA host and capture representative Nsight evidence"
            ),
        },
    }
    validate_packet_semantics(packet, small_bip_launch_count=small_bip_launch_count)
    validate_named(packet, SCHEMA_NAME)
    return packet


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=pathlib.Path)
    parser.add_argument(
        "--compare", nargs=2, type=pathlib.Path, metavar=("FIRST", "SECOND")
    )
    parser.add_argument("--output", type=pathlib.Path)
    parser.add_argument("--device-ordinal", type=int, default=0)
    parser.add_argument(
        "--small-bip-launch-count",
        type=int,
        choices=(1, 2),
        default=2,
        help="expected launches for the two 64-square pitched-BIP AF2 target lanes",
    )
    parser.add_argument(
        "--force-no-device", action="store_true", help=argparse.SUPPRESS
    )
    arguments = parser.parse_args()
    if arguments.compare is not None:
        if arguments.engine is not None or arguments.force_no_device:
            parser.error(
                "--compare cannot be combined with --engine or --force-no-device"
            )
        first_path, second_path = arguments.compare
        try:
            first = json.loads(first_path.read_text())
            second = json.loads(second_path.read_text())
            receipt = compare_packets(
                first,
                second,
                first_path,
                second_path,
                small_bip_launch_count=arguments.small_bip_launch_count,
            )
        except (OSError, json.JSONDecodeError, ValueError) as error:
            parser.error(str(error))
        if arguments.output:
            atomic_write_json(arguments.output, receipt)
        else:
            json.dump(receipt, sys.stdout, indent=2, sort_keys=True)
            sys.stdout.write("\n")
        return 0
    if arguments.engine is not None and not arguments.engine.is_file():
        parser.error(f"engine is not a file: {arguments.engine}")
    if arguments.device_ordinal < 0:
        parser.error("device ordinal must be nonnegative")
    packet = build_packet(
        arguments.engine,
        arguments.force_no_device,
        arguments.device_ordinal,
        arguments.small_bip_launch_count,
    )
    if arguments.output:
        atomic_write_json(arguments.output, packet)
    else:
        json.dump(packet, sys.stdout, indent=2, sort_keys=True)
        sys.stdout.write("\n")
    return 0 if packet["status"] in {"measured", "no-device"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
