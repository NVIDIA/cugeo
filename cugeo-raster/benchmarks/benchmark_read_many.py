#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark one native 64-window same-dataset read_many submission."""

from __future__ import annotations


import argparse
import ctypes as ct
import dataclasses
import datetime
import enum
import hashlib
import json
import os
import pathlib
import platform
import random
import resource
import statistics
import subprocess
import sys
import time
from collections.abc import Sequence
from typing import Any

import numpy as np

import cugeo.raster
from cugeo.raster import _core


REQUEST_COUNT = 64
BASE_WINDOW_COUNT = REQUEST_COUNT // 2
DEFAULT_SEED = 20260913
EVIDENCE_SCHEMA_VERSION = 5


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def command_output(*arguments: str, cwd: pathlib.Path | None = None) -> str | None:
    try:
        return subprocess.check_output(
            arguments,
            cwd=cwd,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def rustc_version() -> str | None:
    version = command_output("rustc", "--version")
    if version is not None:
        return version
    return command_output(str(pathlib.Path.home() / ".cargo/bin/rustc"), "--version")


def cpu_model() -> str | None:
    try:
        lines = pathlib.Path("/proc/cpuinfo").read_text().splitlines()
    except OSError:
        return platform.processor() or None
    for label in ("model name", "hardware", "processor"):
        for line in lines:
            key, separator, value = line.partition(":")
            if separator and key.strip().lower() == label:
                return value.strip()
    return platform.processor() or None


CPU_CONFIGURED_FREQUENCY_FIELDS = (
    "scaling_driver",
    "scaling_governor",
    "scaling_min_freq",
    "scaling_max_freq",
    "cpuinfo_min_freq",
    "cpuinfo_max_freq",
    "energy_performance_preference",
)
CPU_OBSERVED_FREQUENCY_FIELDS = ("scaling_cur_freq",)
CPU_TURBO_BOOST_CONTROLS = {
    "intel_pstate_no_turbo": pathlib.Path(
        "/sys/devices/system/cpu/intel_pstate/no_turbo"
    ),
    "cpufreq_boost": pathlib.Path("/sys/devices/system/cpu/cpufreq/boost"),
}


def observed_text(path: pathlib.Path) -> dict[str, Any]:
    try:
        value = path.read_text().strip()
    except OSError:
        return {
            "status": "unknown",
            "value": None,
            "reason": "not-readable-or-not-present",
        }
    if not value:
        return {"status": "unknown", "value": None, "reason": "empty"}
    return {"status": "known", "value": value}


def cpu_affinity_observation() -> dict[str, Any]:
    try:
        cpus = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return {
            "status": "unknown",
            "cpus": None,
            "reason": "process-affinity-query-unavailable",
        }
    return {"status": "known", "cpus": cpus}


def cpu_policy_snapshot() -> dict[str, Any]:
    affinity = cpu_affinity_observation()
    cpus = affinity["cpus"] if affinity["status"] == "known" else []
    per_cpu = []
    for cpu in cpus:
        root = pathlib.Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq")
        per_cpu.append(
            {
                "cpu": cpu,
                "configured": {
                    field: observed_text(root / field)
                    for field in CPU_CONFIGURED_FREQUENCY_FIELDS
                },
                "observed": {
                    field: observed_text(root / field)
                    for field in CPU_OBSERVED_FREQUENCY_FIELDS
                },
            }
        )
    configured_observations = [
        observation for cpu in per_cpu for observation in cpu["configured"].values()
    ]
    known_configured = sum(
        observation["status"] == "known" for observation in configured_observations
    )
    if configured_observations and known_configured == len(configured_observations):
        frequency_status = "known"
    elif known_configured:
        frequency_status = "partial"
    else:
        frequency_status = "unknown"
    controls = {
        name: {"path": str(path), **observed_text(path)}
        for name, path in CPU_TURBO_BOOST_CONTROLS.items()
    }
    turbo_status = (
        "known"
        if any(control["status"] == "known" for control in controls.values())
        else "unknown"
    )
    return {
        "schema_version": 1,
        "affinity": affinity,
        "frequency_policy": {
            "status": frequency_status,
            "configured_fields": list(CPU_CONFIGURED_FREQUENCY_FIELDS),
            "observed_fields": list(CPU_OBSERVED_FREQUENCY_FIELDS),
            "per_cpu": per_cpu,
        },
        "turbo_boost_controls": {"status": turbo_status, "controls": controls},
    }


def configured_cpu_policy(snapshot: dict[str, Any]) -> dict[str, Any]:
    frequency = snapshot["frequency_policy"]
    return {
        "schema_version": snapshot["schema_version"],
        "affinity": snapshot["affinity"],
        "frequency_policy": {
            "status": frequency["status"],
            "configured_fields": frequency["configured_fields"],
            "per_cpu": [
                {"cpu": cpu["cpu"], "configured": cpu["configured"]}
                for cpu in frequency["per_cpu"]
            ],
        },
        "turbo_boost_controls": snapshot["turbo_boost_controls"],
    }


def cpu_policy_evidence(
    before_timing: dict[str, Any], after_timing: dict[str, Any]
) -> dict[str, Any]:
    before_configured = configured_cpu_policy(before_timing)
    after_configured = configured_cpu_policy(after_timing)
    configured_stable = before_configured == after_configured
    affinity = before_configured["affinity"]
    controlled = (
        configured_stable
        and affinity.get("status") == "known"
        and bool(affinity.get("cpus"))
        and before_configured["frequency_policy"].get("status") == "known"
        and before_configured["turbo_boost_controls"].get("status") == "known"
    )
    return {
        "before_timing": before_timing,
        "after_timing": after_timing,
        "configured_identity": before_configured,
        "configured_identity_stable": configured_stable,
        "control_status": "controlled" if controlled else "uncontrolled",
        "instantaneous_frequency_note": (
            "scaling_cur_freq is observed at both boundaries but excluded from the "
            "configured-identity equality because dynamic frequency may vary normally"
        ),
    }


def peak_rss_bytes() -> int:
    multiplier = 1024 if sys.platform.startswith("linux") else 1
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * multiplier


def current_rss_bytes() -> int | None:
    try:
        fields = pathlib.Path("/proc/self/statm").read_text().split()
        return int(fields[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, IndexError, ValueError):
        return None


def json_value(value: Any) -> Any:
    if isinstance(value, enum.IntEnum):
        return value.name.lower()
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: json_value(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(item) for item in value]
    if isinstance(value, pathlib.Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def output_fingerprint(
    requests: Sequence[cugeo.raster.io.ReadRequest], outputs: Sequence[np.ndarray]
) -> str:
    """Hash logical samples plus request/schema boundaries in request order."""
    digest = hashlib.sha256()
    for request, output in zip(requests, outputs, strict=True):
        contiguous = np.ascontiguousarray(output)
        header = {
            "request_id": request.request_id,
            "window": request.window.flatten(),
            "dtype": contiguous.dtype.str,
            "shape": contiguous.shape,
        }
        digest.update(json.dumps(header, separators=(",", ":")).encode("utf-8"))
        digest.update(b"\0")
        digest.update(memoryview(contiguous).cast("B"))
    return digest.hexdigest()


def make_requests(
    width: int,
    height: int,
    requested_window_size: int,
    seed: int,
    *,
    duplicate_windows: bool = False,
) -> tuple[cugeo.raster.io.ReadRequest, ...]:
    """Build the historical distinct lane or an explicit duplicate-work lane."""
    side = min(requested_window_size, width, height)
    if side <= 0:
        raise ValueError("the selected image has no positive two-dimensional extent")
    rng = random.Random(seed)
    base_count = BASE_WINDOW_COUNT if duplicate_windows else REQUEST_COUNT
    available_origins = (width - side + 1) * (height - side + 1)
    if available_origins < base_count:
        raise ValueError(
            f"the image/window combination has only {available_origins} origins; "
            f"this lane requires {base_count} distinct windows"
        )
    bases = []
    seen = set()
    while len(bases) < base_count:
        window = cugeo.raster.windows.Window(
            rng.randrange(width - side + 1),
            rng.randrange(height - side + 1),
            side,
            side,
        )
        if window not in seen:
            bases.append(window)
            seen.add(window)
    windows = tuple(bases + bases) if duplicate_windows else tuple(bases)
    requests = tuple(
        cugeo.raster.io.ReadRequest(window, request_id=10_000 + index)
        for index, window in enumerate(windows)
    )
    if len(requests) != REQUEST_COUNT:
        raise RuntimeError("the benchmark workload must contain exactly 64 requests")
    return requests


def allocate_outputs(
    requests: Sequence[cugeo.raster.io.ReadRequest], image: dict[str, Any]
) -> tuple[np.ndarray, ...]:
    bands = int(image["bands"])
    dtype = np.dtype(image["dtype"])
    return tuple(
        (np.empty((request.window.height, request.window.width), dtype=dtype)
         if bands == 1 else
         np.empty((request.window.height, request.window.width, bands), dtype=dtype)
         .transpose(2, 0, 1))
        for request in requests
    )


def gdal_oracle(
    path: pathlib.Path, requests: Sequence[cugeo.raster.io.ReadRequest]
) -> tuple[tuple[np.ndarray, ...], dict[str, Any]]:
    """Read exact native-band windows with the external GTiff oracle."""
    try:
        from osgeo import gdal
    except ImportError as error:
        raise RuntimeError(
            "GDAL Python bindings are required only by this benchmark's independent "
            "correctness oracle"
        ) from error

    gdal.UseExceptions()
    dataset = gdal.OpenEx(
        str(path),
        gdal.OF_RASTER | gdal.OF_READONLY,
        allowed_drivers=["GTiff"],
    )
    if dataset is None:
        raise RuntimeError(f"GDAL GTiff could not open {path}")
    try:
        if any(request.image != 0 for request in requests):
            raise ValueError("the benchmark GDAL oracle supports TIFF image zero only")
        outputs = []
        for request in requests:
            window = request.window
            pixels = dataset.ReadAsArray(
                window.col_off, window.row_off, window.width, window.height
            )
            if pixels is None:
                raise RuntimeError(f"GDAL failed to read request {request.request_id}")
            pixels = np.asarray(pixels)
            outputs.append(np.ascontiguousarray(pixels))
    finally:
        dataset = None
    return tuple(outputs), {
        "implementation": "GDAL GTiff ReadAsArray",
        "version": gdal.VersionInfo("RELEASE_NAME"),
        "allowed_drivers": ["GTiff"],
        "runtime_role": "external benchmark oracle only",
        "timed": False,
        "comparison": "exact native dtype and logical sample equality",
    }


def validate_outputs(
    requests: Sequence[cugeo.raster.io.ReadRequest],
    actual: Sequence[np.ndarray],
    expected: Sequence[np.ndarray],
) -> None:
    if len(actual) != REQUEST_COUNT or len(expected) != REQUEST_COUNT:
        raise RuntimeError("correctness validation did not receive exactly 64 outputs")
    for request, candidate, reference in zip(requests, actual, expected, strict=True):
        if candidate.dtype != reference.dtype:
            raise RuntimeError(
                f"request {request.request_id} dtype differs from GDAL: "
                f"{candidate.dtype} != {reference.dtype}"
            )
        if candidate.shape != reference.shape or not np.array_equal(
            candidate, reference
        ):
            raise RuntimeError(
                f"request {request.request_id} does not exactly match the GDAL oracle"
            )


class NativeBatchCallCounter:
    """Count the read_many ABI transition without changing native execution."""

    def __init__(self) -> None:
        self.count = 0
        self._library: Any = None
        self._native: Any = None

    def __enter__(self) -> "NativeBatchCallCounter":
        self._library = _core._lib()
        self._native = self._library.cugeo_raster_dataset_read_many_v1

        def counted(*arguments: Any) -> int:
            self.count += 1
            return self._native(*arguments)

        self._library.cugeo_raster_dataset_read_many_v1 = counted
        return self

    def __exit__(self, *_: Any) -> None:
        self._library.cugeo_raster_dataset_read_many_v1 = self._native

    def execute(
        self,
        source: cugeo.raster.lowlevel.RasterSource,
        plan: cugeo.raster.io.ReadBatchPlan,
        outputs: tuple[np.ndarray, ...],
    ) -> tuple[cugeo.raster.io.ReadBatch, float]:
        before = self.count
        started = time.perf_counter()
        batch = source.read_many_into(plan, outputs)
        duration = time.perf_counter() - started
        if self.count - before != 1:
            raise RuntimeError(
                "one read_many invocation must make exactly one native call"
            )
        return batch, duration


def assert_reused_outputs(
    batch: cugeo.raster.io.ReadBatch,
    outputs: tuple[np.ndarray, ...],
    identities: tuple[tuple[int, int], ...],
) -> None:
    if len(batch.outputs) != REQUEST_COUNT:
        raise RuntimeError("read_many did not return exactly 64 output references")
    for index, (returned, caller, identity) in enumerate(
        zip(batch.outputs, outputs, identities, strict=True)
    ):
        if returned is not caller:
            raise RuntimeError(f"output {index} was not returned by object identity")
        if (id(caller), int(caller.ctypes.data)) != identity:
            raise RuntimeError(f"output {index} object or data pointer changed")


def assert_complete(batch: cugeo.raster.io.ReadBatch) -> None:
    if batch.receipt.request_count != REQUEST_COUNT:
        raise RuntimeError("receipt request count is not 64")
    if batch.receipt.completed_requests != REQUEST_COUNT:
        raise RuntimeError("read_many did not complete all 64 requests")
    if batch.receipt.completed_prefix_count != REQUEST_COUNT:
        raise RuntimeError("read_many did not report a complete ordered prefix")
    if batch.receipt.completion is not cugeo.raster.io.ReadBatchCompletion.COMPLETE:
        raise RuntimeError(f"read_many completion was {batch.receipt.completion.name}")
    if any(
        result.status is not cugeo.raster.io.ReadStatus.COMPLETED for result in batch.results
    ):
        raise RuntimeError("one or more per-request statuses were not completed")


def validate_memory_contract(
    info: cugeo.raster.io.ReadBatchPlanInfo, receipt: cugeo.raster.io.ReadBatchReceipt | None = None
) -> None:
    if info.payload_arena_required_bytes != info.peak_planned_live_bytes:
        raise RuntimeError("payload arena and planned live peak disagree")
    if info.payload_arena_alignment_bytes <= 0:
        raise RuntimeError("payload arena alignment must be positive")
    if (
        info.peak_encoded_staging_bytes > info.payload_arena_required_bytes
        or info.peak_endian_conversion_scratch_bytes > info.payload_arena_required_bytes
    ):
        raise RuntimeError("payload subcategory peak exceeds the retained arena")
    retained_sum = (
        info.payload_arena_required_bytes
        + info.schedule_bytes
        + info.workspace_io_scratch_bytes
        + info.worker_stack_bytes
        + info.worker_queue_requested_bytes
    )
    if retained_sum != info.total_retained_host_requested_bytes:
        raise RuntimeError("plan retained-memory components do not sum to the total")
    if info.total_retained_host_requested_bytes > info.memory_budget_bytes:
        raise RuntimeError("plan retained-memory total exceeds its policy budget")
    if not info.requested_byte_accounting_is_exact:
        raise RuntimeError("plan requested-byte accounting must be exact")
    if (
        info.retained_heap_memory_resource
        is not cugeo.raster.io.ReadBatchMemoryResource.RUST_GLOBAL_ALLOCATOR
        or info.worker_stack_memory_resource
        is not cugeo.raster.io.ReadBatchMemoryResource.SYSTEM_THREAD_STACK
    ):
        raise RuntimeError("plan memory resources are not explicitly attributed")
    if info.retained_allocation_count <= 0:
        raise RuntimeError("plan retained allocation count must be positive")
    if info.chunk_cache_high_water_bytes != info.chunk_cache_resident_bytes:
        raise RuntimeError("batch cache high-water must equal planning residency")
    if info.allocator_bytes_are_exact or info.allocator_bytes_are_measured:
        raise RuntimeError("host allocator bytes must remain explicitly unmeasured")
    for name in (
        "device_bytes",
        "pinned_host_bytes",
        "host_to_device_transfer_bytes",
        "device_to_host_transfer_bytes",
        "codec_scratch_bytes",
    ):
        if getattr(info, name) != 0:
            raise RuntimeError(f"host plan {name} must be explicitly zero")
    if receipt is None:
        return
    if (
        receipt.retained_plan_requested_bytes
        != info.total_retained_host_requested_bytes
    ):
        raise RuntimeError("receipt retained-plan bytes do not match the plan")
    if not (
        0 < receipt.active_payload_high_water_bytes <= info.payload_arena_required_bytes
    ):
        raise RuntimeError("complete execution active payload high-water is invalid")
    if (
        receipt.execution_allocation_count <= 0
        or receipt.execution_allocation_bytes <= 0
    ):
        raise RuntimeError("C execution marshalling allocations were not reported")
    if not receipt.execution_requested_byte_accounting_is_exact:
        raise RuntimeError("execution requested-byte accounting must be exact")
    if (
        receipt.execution_memory_resource
        is not cugeo.raster.io.ReadBatchMemoryResource.RUST_GLOBAL_ALLOCATOR
    ):
        raise RuntimeError("execution allocations lack resource attribution")
    if (
        receipt.execution_allocator_bytes_are_exact
        or receipt.execution_allocator_bytes_are_measured
    ):
        raise RuntimeError(
            "execution allocator bytes must remain explicitly unmeasured"
        )
    if receipt.physical_storage_range_count <= 0:
        raise RuntimeError("complete execution did not report physical storage ranges")
    for name in (
        "device_bytes",
        "pinned_host_bytes",
        "host_to_device_transfer_bytes",
        "device_to_host_transfer_bytes",
        "codec_scratch_bytes",
    ):
        if getattr(receipt, name) != 0:
            raise RuntimeError(f"host receipt {name} must be explicitly zero")


def receipt_stage_timing(
    receipt: cugeo.raster.io.ReadBatchReceipt, caller_seconds: float
) -> dict[str, Any]:
    fields = {
        "storage_read_time_ns": receipt.storage_read_time_ns,
        "decode_endian_predictor_time_ns": receipt.decode_endian_predictor_time_ns,
        "scatter_conversion_time_ns": receipt.scatter_conversion_time_ns,
    }
    if any(not isinstance(value, int) or value < 0 for value in fields.values()):
        raise RuntimeError(
            "native stage timings must be nonnegative integer nanoseconds"
        )
    native_sum = sum(fields.values())
    caller_ns = round(caller_seconds * 1_000_000_000)
    if native_sum > caller_ns + 100_000:
        raise RuntimeError(
            "native stage timing sum exceeds caller-visible execution duration"
        )
    return {
        "status": "measured",
        **fields,
        "native_stage_sum_ns": native_sum,
        "caller_visible_time_ns": caller_ns,
        "caller_unattributed_time_ns": max(0, caller_ns - native_sum),
    }


def capacity_boundary_evidence(
    source: cugeo.raster.lowlevel.RasterSource,
    requests: tuple[cugeo.raster.io.ReadRequest, ...],
    outputs: tuple[np.ndarray, ...],
    expected: tuple[np.ndarray, ...],
    minimum_required_bytes: int,
    max_workers: int,
) -> dict[str, Any]:
    """Prove planning succeeds at, and rejects just below, its exact minimum."""
    if minimum_required_bytes <= 0:
        raise RuntimeError("batch plan reported a nonpositive minimum capacity")
    exact_policy = cugeo.raster.io.ReadPolicy(
        backend="native-tiff",
        memory_budget_bytes=minimum_required_bytes,
        allow_sub_batches=True,
        max_workers=max_workers,
    )
    below_bytes = minimum_required_bytes - 1
    for output in outputs:
        packed = output if output.ndim == 2 else output.transpose(1, 2, 0)
        packed.view(np.uint8).fill(0xA5)
    sentinel_before = output_fingerprint(requests, outputs)
    try:
        below_plan = source.plan_reads(
            requests,
            out=outputs,
            policy=cugeo.raster.io.ReadPolicy(
                backend="native-tiff",
                memory_budget_bytes=below_bytes,
                allow_sub_batches=True,
                max_workers=max_workers,
            ),
        )
    except (ValueError, cugeo.raster.CugeoRasterError) as error:
        below_rejection = {
            "status": "rejected-as-required",
            "exception_type": type(error).__name__,
            "message": str(error),
        }
    else:
        below_plan.close()
        raise RuntimeError("planning unexpectedly succeeded below minimum capacity")
    sentinel_after = output_fingerprint(requests, outputs)
    if sentinel_after != sentinel_before:
        raise RuntimeError("below-minimum planning rejection mutated a destination")

    exact_plan = source.plan_reads(requests, out=outputs, policy=exact_policy)
    try:
        validate_memory_contract(exact_plan.info)
        exact_info = json_value(exact_plan.info)
        exact_batch = source.read_many_into(exact_plan, outputs)
        assert_complete(exact_batch)
        validate_memory_contract(exact_plan.info, exact_batch.receipt)
        validate_outputs(requests, outputs, expected)
        exact_receipt = json_value(exact_batch.receipt)
    finally:
        exact_plan.close()
    return {
        "timed": False,
        "minimum_required_bytes": minimum_required_bytes,
        "exactly_at_minimum": {
            "status": "executed-and-exactly-matched-oracle",
            "plan_info": exact_info,
            "receipt": exact_receipt,
        },
        "just_below_minimum": {
            "memory_budget_bytes": below_bytes,
            "destination_sentinel_sha256_before": sentinel_before,
            "destination_sentinel_sha256_after": sentinel_after,
            "destinations_unchanged": True,
            **below_rejection,
        },
    }


def run_scalar_comparator(
    source: cugeo.raster.lowlevel.RasterSource,
    requests: Sequence[cugeo.raster.io.ReadRequest],
    expected: Sequence[np.ndarray],
    image: dict[str, Any],
    warmup: int,
    iterations: int,
) -> dict[str, Any]:
    outputs = allocate_outputs(requests, image)

    def operation() -> None:
        for request, output in zip(requests, outputs, strict=True):
            source.read_into(
                output,
                request.window,
                image=request.image,
            )

    for _ in range(warmup):
        operation()
    durations = []
    for _ in range(iterations):
        started = time.perf_counter()
        operation()
        durations.append(time.perf_counter() - started)
    validate_outputs(requests, outputs, expected)
    return {
        "name": "cugeo-raster scalar read_into loop",
        "status": "measured",
        "execution_order": "after the read_many lane in the same process",
        "timing_boundary": "Python loop plus 64 native scalar read submissions",
        "native_submissions_per_iteration": REQUEST_COUNT,
        "caller_outputs_allocated_before_timing": REQUEST_COUNT,
        "output_shape": outputs[0].shape,
        "output_strides_bytes": outputs[0].strides,
        "seconds": durations,
        "seconds_sha256": canonical_sha256(durations),
        "median_seconds": statistics.median(durations),
        "minimum_seconds": min(durations),
        "maximum_seconds": max(durations),
        "correctness": "exact GDAL agreement",
        "interpretation": (
            "same-host descriptive comparator; execution order and uncontrolled OS "
            "page-cache state preclude a standalone adoption or speedup claim"
        ),
    }


def source_state_identity(root: pathlib.Path) -> dict[str, Any]:
    tracked_result = subprocess.run(
        ["git", "diff", "--binary", "HEAD"],
        cwd=root,
        check=False,
        stdout=subprocess.PIPE,
    )
    tracked_patch = tracked_result.stdout
    untracked_output = command_output(
        "git", "ls-files", "--others", "--exclude-standard", cwd=root
    )
    untracked = sorted(untracked_output.splitlines() if untracked_output else [])
    digest = hashlib.sha256()
    digest.update(b"tracked-diff\0")
    digest.update(tracked_patch)
    for relative in untracked:
        digest.update(b"untracked\0")
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update((root / relative).read_bytes())
    return {
        "status": (
            "known"
            if tracked_result.returncode == 0 and untracked_output is not None
            else "unknown"
        ),
        "sha256": digest.hexdigest(),
        "tracked_diff_bytes": len(tracked_patch),
        "untracked_paths": untracked,
    }


def inferred_build_profile(library: pathlib.Path) -> str:
    parts = library.parts
    if "release" in parts:
        return "release"
    if "debug" in parts:
        return "debug"
    return "unknown"


def repository_identity(
    root: pathlib.Path, cargo_profile: str, cargo_features: str
) -> dict[str, Any]:
    library = _core._library_path().resolve()
    dirty = command_output("git", "status", "--short", cwd=root)
    inferred_profile = inferred_build_profile(library)
    return {
        "root": str(root.resolve()),
        "revision": command_output("git", "rev-parse", "HEAD", cwd=root),
        "worktree_dirty": None if dirty is None else bool(dirty),
        "worktree_status": None if dirty is None else dirty.splitlines(),
        "source_state": source_state_identity(root),
        "cargo_lock_sha256": sha256_file(root / "Cargo.lock"),
        "cargo_build": {
            "profile": inferred_profile if cargo_profile == "auto" else cargo_profile,
            "profile_inferred_from_library_path": inferred_profile,
            "features_declared_by_caller": cargo_features,
            "manifest_default_features": [],
            "feature_identity_limitation": (
                "Cargo features are not embedded in the library; pass the exact build "
                "feature list with --cargo-features"
            ),
        },
        "native_library": str(library),
        "native_library_sha256": sha256_file(library),
        "cugeo_raster_version": cugeo.raster.__version__,
        "capabilities": cugeo.raster.diagnostics.capabilities(),
    }


def memory_snapshot() -> dict[str, int | None]:
    return {
        "current_rss_bytes": current_rss_bytes(),
        "process_peak_rss_bytes": peak_rss_bytes(),
    }


def execution_only_child(arguments: argparse.Namespace) -> dict[str, Any]:
    """Measure process memory without importing or retaining the GDAL oracle."""
    path = arguments.path.resolve()
    snapshots = {"baseline_after_imports": memory_snapshot()}
    with cugeo.raster.lowlevel.RasterSource(path, cache_bytes=arguments.cache_bytes) as source:
        snapshots["after_source_open"] = memory_snapshot()
        image = source.info["images"][0]
        requests = make_requests(
            int(image["width"]),
            int(image["height"]),
            arguments.window_size,
            arguments.seed,
            duplicate_windows=arguments.duplicate_windows,
        )
        outputs = allocate_outputs(requests, image)
        output_identities = tuple(
            (id(output), int(output.ctypes.data)) for output in outputs
        )
        snapshots["after_caller_output_allocation"] = memory_snapshot()
        policy = cugeo.raster.io.ReadPolicy(
            backend="native-tiff",
            memory_budget_bytes=arguments.memory_budget_bytes,
            allow_sub_batches=True,
            max_workers=arguments.max_workers,
        )
        with source.plan_reads(requests, out=outputs, policy=policy) as plan:
            validate_memory_contract(plan.info)
            snapshots["after_plan_construction"] = memory_snapshot()
            with NativeBatchCallCounter() as counter:
                batch, duration = counter.execute(source, plan, outputs)
            assert_complete(batch)
            validate_memory_contract(plan.info, batch.receipt)
            assert_reused_outputs(
                batch,
                outputs,
                output_identities,
            )
            stages = receipt_stage_timing(batch.receipt, duration)
            snapshots["after_one_execution"] = memory_snapshot()
            plan_info = json_value(plan.info)
            receipt = json_value(batch.receipt)
    baseline_current = snapshots["baseline_after_imports"]["current_rss_bytes"] or 0
    sampled_current_peak = max(
        snapshot["current_rss_bytes"] or 0 for snapshot in snapshots.values()
    )
    return {
        "schema_version": 1,
        "role": "cugeo-raster-read-many-execution-only-memory",
        "status": "measured",
        "scope": (
            "fresh child process with NumPy/cugeo-raster imports, one source, 64 caller "
            "outputs, one plan, and one synchronous execution; no GDAL, oracle, "
            "fingerprinting, scalar comparator, or timing repetitions"
        ),
        "identity": {
            "native_library": str(_core._library_path().resolve()),
            "native_library_sha256": sha256_file(_core._library_path().resolve()),
            "fixture": str(path),
            "fixture_sha256": sha256_file(path),
        },
        "workload": {
            "request_count": REQUEST_COUNT,
            "window_size": arguments.window_size,
            "seed": arguments.seed,
            "duplicate_windows": arguments.duplicate_windows,
            "max_workers": arguments.max_workers,
            "memory_budget_bytes": arguments.memory_budget_bytes,
        },
        "snapshots": snapshots,
        "sampled_current_rss_peak_bytes": sampled_current_peak,
        "sampled_current_rss_increment_over_import_baseline_bytes": max(
            0, sampled_current_peak - baseline_current
        ),
        "plan_info": plan_info,
        "receipt": receipt,
        "stage_timing": stages,
        "limitations": (
            "current RSS is sampled at lifecycle boundaries through Linux "
            "/proc/self/statm, not continuously; ru_maxrss is also recorded but can "
            "retain a pre-exec high-water mark from subprocess creation; allocator "
            "arenas, OS thread guards, and channel bookkeeping are included but not "
            "separable"
        ),
    }


def run_execution_only_child(
    arguments: argparse.Namespace, root: pathlib.Path
) -> dict[str, Any]:
    command = [
        sys.executable,
        str(pathlib.Path(__file__).resolve()),
        str(arguments.path.resolve()),
        "--window-size",
        str(arguments.window_size),
        "--seed",
        str(arguments.seed),
        "--memory-budget-bytes",
        str(arguments.memory_budget_bytes),
        "--max-workers",
        str(arguments.max_workers),
        "--cache-bytes",
        str(arguments.cache_bytes),
        "--execution-only-child",
    ]
    if arguments.duplicate_windows:
        command.append("--duplicate-windows")
    environment = os.environ.copy()
    environment["CUGEO_RASTER_LIBRARY"] = str(_core._library_path().resolve())
    existing = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(root)] + ([existing] if existing else [])
    )
    completed = subprocess.run(
        command,
        cwd=root,
        env=environment,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=900,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "execution-only memory child failed: " + completed.stderr.strip()
        )
    try:
        return json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        raise RuntimeError(
            "execution-only memory child returned invalid JSON"
        ) from error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=pathlib.Path)
    parser.add_argument("--window-size", type=int, default=512)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--duplicate-windows",
        action="store_true",
        help="use 32 distinct windows twice as a separate source-sharing lane",
    )
    parser.add_argument(
        "--cargo-profile",
        choices=("auto", "debug", "release", "custom"),
        default="auto",
        help="record the profile used to build CUGEO_RASTER_LIBRARY",
    )
    parser.add_argument(
        "--cargo-features",
        default="not-supplied",
        help="record the exact Cargo feature list used for CUGEO_RASTER_LIBRARY",
    )
    parser.add_argument("--memory-budget-bytes", type=int, default=64 * 1024 * 1024)
    parser.add_argument(
        "--max-workers",
        type=int,
        default=0,
        help="native worker ceiling; zero selects the bounded native default",
    )
    parser.add_argument("--cache-bytes", type=int, default=0)
    parser.add_argument(
        "--scalar-comparator",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="measure the 64-call scalar read_into loop after the batch lane",
    )
    parser.add_argument("--output", type=pathlib.Path)
    parser.add_argument(
        "--execution-only-child",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    arguments = parser.parse_args()
    run_started_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
    if not arguments.path.is_file():
        parser.error(f"source does not exist: {arguments.path}")
    if arguments.window_size <= 0:
        parser.error("--window-size must be positive")
    if arguments.iterations <= 0:
        parser.error("--iterations must be positive")
    if arguments.warmup < 0:
        parser.error("--warmup must be nonnegative")
    if arguments.memory_budget_bytes <= 0:
        parser.error("--memory-budget-bytes must be positive")
    if not 0 <= arguments.max_workers <= 8:
        parser.error("--max-workers must be between zero and eight")
    if arguments.cache_bytes < 0:
        parser.error("--cache-bytes must be nonnegative")

    if arguments.execution_only_child:
        sys.stdout.write(
            json.dumps(json_value(execution_only_child(arguments)), sort_keys=True)
            + "\n"
        )
        return

    path = arguments.path.resolve()
    root = pathlib.Path(__file__).resolve().parent.parent
    cpu_policy_before_timing = cpu_policy_snapshot()
    oracle_outputs: tuple[np.ndarray, ...]
    oracle: dict[str, Any]
    with cugeo.raster.lowlevel.RasterSource(path, cache_bytes=arguments.cache_bytes) as source:
        image = source.info["images"][0]
        requests = make_requests(
            int(image["width"]),
            int(image["height"]),
            arguments.window_size,
            arguments.seed,
            duplicate_windows=arguments.duplicate_windows,
        )
        outputs = allocate_outputs(requests, image)
        output_identities = tuple(
            (id(output), int(output.ctypes.data)) for output in outputs
        )

        # The independent oracle is deliberately outside every reported timing.
        # It may warm OS pages, which is recorded explicitly below.
        oracle_outputs, oracle = gdal_oracle(path, requests)
        oracle_fingerprint = output_fingerprint(requests, oracle_outputs)

        policy = cugeo.raster.io.ReadPolicy(
            backend="native-tiff",
            memory_budget_bytes=arguments.memory_budget_bytes,
            allow_sub_batches=True,
            max_workers=arguments.max_workers,
        )
        plan_started = time.perf_counter()
        plan = source.plan_reads(requests, out=outputs, policy=policy)
        plan_seconds = time.perf_counter() - plan_started
        try:
            if plan.info.request_count != REQUEST_COUNT:
                raise RuntimeError("batch plan does not contain exactly 64 requests")
            validate_memory_contract(plan.info)
            capacity_evidence = capacity_boundary_evidence(
                source,
                requests,
                outputs,
                oracle_outputs,
                plan.info.minimum_required_bytes,
                arguments.max_workers,
            )
            rss_before_execution = peak_rss_bytes()
            with NativeBatchCallCounter() as counter:
                first_batch, first_seconds = counter.execute(source, plan, outputs)
                assert_reused_outputs(first_batch, outputs, output_identities)
                assert_complete(first_batch)
                validate_memory_contract(plan.info, first_batch.receipt)
                validate_outputs(requests, outputs, oracle_outputs)
                first_fingerprint = output_fingerprint(requests, outputs)
                first_stage_timing = receipt_stage_timing(
                    first_batch.receipt, first_seconds
                )

                for _ in range(arguments.warmup):
                    warmup_batch, _ = counter.execute(source, plan, outputs)
                    assert_reused_outputs(warmup_batch, outputs, output_identities)
                    assert_complete(warmup_batch)
                    validate_memory_contract(plan.info, warmup_batch.receipt)

                steady_seconds = []
                steady_receipts = []
                steady_fingerprints = []
                steady_stage_timings = []
                for _ in range(arguments.iterations):
                    batch, duration = counter.execute(source, plan, outputs)
                    assert_reused_outputs(batch, outputs, output_identities)
                    assert_complete(batch)
                    validate_memory_contract(plan.info, batch.receipt)
                    fingerprint = output_fingerprint(requests, outputs)
                    if fingerprint != oracle_fingerprint:
                        raise RuntimeError("steady-state output fingerprint changed")
                    steady_seconds.append(duration)
                    steady_receipts.append(json_value(batch.receipt))
                    steady_fingerprints.append(fingerprint)
                    steady_stage_timings.append(
                        receipt_stage_timing(batch.receipt, duration)
                    )
                expected_native_calls = 1 + arguments.warmup + arguments.iterations
                if counter.count != expected_native_calls:
                    raise RuntimeError(
                        f"expected {expected_native_calls} total batch ABI calls, "
                        f"observed {counter.count}"
                    )

            if not arguments.scalar_comparator:
                comparator = {
                    "name": "cugeo-raster scalar read_into loop",
                    "status": "not-requested",
                }
            elif image["dtype"] not in {"uint8", "uint16", "float32"}:
                comparator = {
                    "name": "cugeo-raster scalar read_into loop",
                    "status": "unsupported",
                    "reason": (
                        "the compatibility scalar Python descriptor does not expose "
                        f"the batch reader's {image['dtype']} native sample type"
                    ),
                }
            else:
                comparator = run_scalar_comparator(
                    source,
                    requests,
                    oracle_outputs,
                    image,
                    arguments.warmup,
                    arguments.iterations,
                )
            source_info = source.refresh_info()
            rss_after_execution = peak_rss_bytes()
            plan_info = json_value(plan.info)
        finally:
            plan.close()

    cpu_policy_after_timing = cpu_policy_snapshot()
    execution_cpu_policy = cpu_policy_evidence(
        cpu_policy_before_timing, cpu_policy_after_timing
    )
    median_seconds = statistics.median(steady_seconds)
    isolated_memory = run_execution_only_child(arguments, root)
    total_output_bytes = sum(output.nbytes for output in outputs)
    fixture_sha256 = sha256_file(path)
    repository = repository_identity(
        root, arguments.cargo_profile, arguments.cargo_features
    )
    distinct_window_count = len({request.window for request in requests})
    report: dict[str, Any] = {
        "schema_version": EVIDENCE_SCHEMA_VERSION,
        "role": "cugeo-raster-read-many-64-window-evidence",
        "run_started_at": run_started_at,
        "correctness_status": "pass",
        "identity": {
            "repository": repository,
            "host": {
                "node": platform.node(),
                "platform": platform.platform(),
                "machine": platform.machine(),
                "processor": platform.processor(),
                "cpu_model": cpu_model(),
                "cpu_count": os.cpu_count(),
                "cpu_execution_policy": execution_cpu_policy["configured_identity"],
            },
            "toolchain": {
                "python": sys.version,
                "numpy": np.__version__,
                "rustc": rustc_version(),
                "gdal": oracle["version"],
                "cuda": "not-applicable: native host TIFF path",
                "compiled_cuda_sms": "not-applicable: native host TIFF path",
            },
            "fixture": {
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": fixture_sha256,
                "provenance": (
                    "repository generated benchmark corpus"
                    if root / "benchmarks" / "data" / "generated" in path.parents
                    else "caller-supplied local fixture"
                ),
                "image": image,
            },
            "command": sys.argv,
        },
        "execution_environment": {"cpu_policy": execution_cpu_policy},
        "workload": {
            "operation": "same-dataset native TIFF read_many_into",
            "request_count": REQUEST_COUNT,
            "lane": (
                "duplicate-window-source-sharing"
                if arguments.duplicate_windows
                else "distinct-random"
            ),
            "base_window_count": (
                BASE_WINDOW_COUNT if arguments.duplicate_windows else REQUEST_COUNT
            ),
            "distinct_window_count": distinct_window_count,
            "request_id_policy": "caller-selected unique IDs 10000..10063",
            "requests": [
                {
                    "request_id": request.request_id,
                    "image": request.image,
                    "window": dataclasses.asdict(request.window),
                }
                for request in requests
            ],
            "seed": arguments.seed,
            "requested_window_size": arguments.window_size,
            "output_layout": "packed BIP (2-D for one-band images)",
            "output_shape": outputs[0].shape,
            "output_strides_bytes": outputs[0].strides,
            "output_allocation": {
                "caller_preallocated_arrays": REQUEST_COUNT,
                "allocated_before_plan_and_execution": True,
                "reused_across_all_executions": True,
                "per_request_output_allocation_in_timing": False,
            },
            "python_worker_pool": False,
            "host_submission_threads": 1,
            "memory_budget_bytes": arguments.memory_budget_bytes,
            "native_worker_policy": {
                "requested_max_workers": arguments.max_workers,
                "selection": "native-default"
                if arguments.max_workers == 0
                else "explicit",
                "resolved_plan_worker_count": plan_info["worker_count"],
                "first_execution_actual_worker_count": first_batch.receipt.worker_count,
                "steady_actual_worker_counts": [
                    receipt["worker_count"] for receipt in steady_receipts
                ],
            },
        },
        "correctness": {
            "status": "pass",
            "oracle": oracle,
            "oracle_sha256": oracle_fingerprint,
            "first_execution_sha256": first_fingerprint,
            "steady_execution_sha256": steady_fingerprints,
            "per_request_status_order": [
                {
                    "request_id": result.request_id,
                    "status": result.status.name.lower(),
                }
                for result in first_batch.results
            ],
        },
        "cache_protocol": {
            "source_chunk_cache_capacity_bytes": arguments.cache_bytes,
            "source_chunk_cache_population_by_batch": False,
            "os_page_cache": "uncontrolled; the correctness oracle runs first",
            "first_execution_definition": (
                "first read_many execution for this plan/source/process; not a "
                "storage-cold claim because the oracle may warm OS pages"
            ),
            "steady_state_definition": (
                "same immutable plan, source, and 64 destination objects after the "
                "first execution and requested untimed warmups"
            ),
        },
        "planning": {
            "timed_separately": True,
            "seconds": plan_seconds,
            "info": plan_info,
            "capacity_boundary": capacity_evidence,
        },
        "first_execution": {
            "seconds": first_seconds,
            "native_batch_submissions": 1,
            "receipt": json_value(first_batch.receipt),
        },
        "steady_state": {
            "warmup_iterations": arguments.warmup,
            "iterations": arguments.iterations,
            "seconds": steady_seconds,
            "seconds_sha256": canonical_sha256(steady_seconds),
            "median_seconds": median_seconds,
            "minimum_seconds": min(steady_seconds),
            "maximum_seconds": max(steady_seconds),
            "native_batch_submissions_per_iteration": 1,
            "total_native_batch_submissions_instrumented": (
                1 + arguments.warmup + arguments.iterations
            ),
            "logical_output_bytes_per_iteration": total_output_bytes,
            "median_logical_output_gib_per_second": (
                total_output_bytes / median_seconds / (1024**3)
            ),
            "receipts": steady_receipts,
        },
        "memory_and_transfer": {
            "planned_payload_arena_bytes": plan_info["payload_arena_required_bytes"],
            "plan_retained_host_requested_bytes": plan_info[
                "total_retained_host_requested_bytes"
            ],
            "process_peak_rss_before_execution_bytes": rss_before_execution,
            "process_peak_rss_after_all_lanes_bytes": rss_after_execution,
            "caller_output_bytes": total_output_bytes,
            "caller_output_allocation_count": REQUEST_COUNT,
            "native_reusable_plan_payload_arena_count": 1,
            "per_request_destination_allocation_during_execution": 0,
            "h2d_bytes": first_batch.receipt.host_to_device_transfer_bytes,
            "d2h_bytes": first_batch.receipt.device_to_host_transfer_bytes,
            "residency": "host",
            "isolated_execution_process": isolated_memory,
            "known_categories": {
                "caller_output": {
                    "bytes": total_output_bytes,
                    "array_count": REQUEST_COUNT,
                    "resource": "caller-owned NumPy host allocations",
                },
                "plan_pixel_payload_arena": {
                    "active_peak_bytes": first_batch.receipt.active_payload_high_water_bytes,
                    "retained_capacity_bytes": plan_info[
                        "payload_arena_required_bytes"
                    ],
                    "alignment_bytes": plan_info["payload_arena_alignment_bytes"],
                    "resource": "plan-owned reusable native host arena",
                },
                "plan_schedule_and_workspace": {
                    "schedule_bytes": plan_info["schedule_bytes"],
                    "workspace_io_scratch_bytes": plan_info[
                        "workspace_io_scratch_bytes"
                    ],
                    "total_retained_host_requested_bytes": plan_info[
                        "total_retained_host_requested_bytes"
                    ],
                    "retained_allocation_count": plan_info["retained_allocation_count"],
                },
                "worker_requested_stack": {
                    "total_bytes": plan_info["worker_stack_bytes"],
                    "resolved_worker_count": plan_info["worker_count"],
                    "bytes_per_worker": (
                        plan_info["worker_stack_bytes"] // plan_info["worker_count"]
                        if plan_info["worker_stack_bytes"] and plan_info["worker_count"]
                        else 0
                    ),
                    "resource": "native plan-retained worker threads",
                },
                "worker_queues": {
                    "queue_count": 2 if plan_info["worker_count"] > 1 else 0,
                    "capacity_items_per_queue": plan_info["worker_queue_capacity"],
                    "requested_bytes": plan_info["worker_queue_requested_bytes"],
                    "exact_allocator_bytes": None,
                },
                "source_encoded_chunk_cache": {
                    "capacity_bytes_at_planning": plan_info[
                        "chunk_cache_capacity_bytes"
                    ],
                    "resident_bytes_at_planning": plan_info[
                        "chunk_cache_resident_bytes"
                    ],
                    "projected_high_water_bytes": plan_info[
                        "chunk_cache_high_water_bytes"
                    ],
                    "resident_bytes_after_all_lanes": source_info["chunk_cache"][
                        "resident_bytes"
                    ],
                    "charged_to_plan_budget": False,
                    "resource": "dataset-owned bounded encoded-chunk LRU",
                },
                "c_execution_marshalling": {
                    "transient_high_water_bytes": first_batch.receipt.transient_host_high_water_bytes,
                    "allocation_count": first_batch.receipt.execution_allocation_count,
                    "allocation_requested_bytes": first_batch.receipt.execution_allocation_bytes,
                    "resource": first_batch.receipt.execution_memory_resource.name.lower(),
                    "requested_bytes_exact": first_batch.receipt.execution_requested_byte_accounting_is_exact,
                    "allocator_bytes_exact": first_batch.receipt.execution_allocator_bytes_are_exact,
                    "allocator_bytes_measured": first_batch.receipt.execution_allocator_bytes_are_measured,
                },
                "python_facade_plan_retained_records": {
                    "request_record_count": REQUEST_COUNT,
                    "request_record_bytes": REQUEST_COUNT
                    * ct.sizeof(_core._ReadRequestV1),
                    "destination_pointer_slot_view_count": REQUEST_COUNT,
                    "output_validator_record_count": REQUEST_COUNT,
                    "python_object_graph_exact_bytes": None,
                    "python_object_graph_measurement_limitation": (
                        "ctypes pointer views and cached NumPy dtype/shape/stride "
                        "validator objects have interpreter-dependent allocator size"
                    ),
                    "result_record_count": REQUEST_COUNT,
                    "result_record_bytes": REQUEST_COUNT
                    * ct.sizeof(_core._ReadResultV1),
                    "receipt_record_count": 1,
                    "receipt_record_bytes": ct.sizeof(_core._ReadBatchReceiptV1),
                    "result_template_payload_bytes": REQUEST_COUNT
                    * ct.sizeof(_core._ReadResultV1),
                    "receipt_template_payload_bytes": ct.sizeof(
                        _core._ReadBatchReceiptV1
                    ),
                    "execution_lock_count": 1,
                    "execution_lock_exact_bytes": None,
                    "lifetime": "allocated once and retained by the reusable plan",
                    "successful_reused_plan_execution_request_result_receipt_record_allocations": 0,
                    "per_execution_fixed_error_record_count": 1,
                    "per_execution_fixed_error_record_payload_bytes": ct.sizeof(
                        _core._Error
                    ),
                },
                "python_post_ffi_result_materialization_per_execution": {
                    "read_result_record_count": REQUEST_COUNT,
                    "read_batch_receipt_record_count": 1,
                    "result_tuple_count": 1,
                    "read_batch_record_count": 1,
                    "exact_allocator_bytes": None,
                    "lifetime": (
                        "new immutable Python result/receipt/tuple/batch values are "
                        "materialized only after the native call returns"
                    ),
                },
                "native_per_call_bookkeeping": {
                    "exact_bytes": None,
                    "scope": (
                        "destination/result vectors, mutex guard, allocator metadata, "
                        "bounded queue synchronization, and OS thread guards"
                    ),
                    "accounting": (
                        "outside the pixel-payload budget; included only in isolated "
                        "child current/peak RSS"
                    ),
                },
            },
        },
        "comparator": comparator,
        "stage_timings": {
            "plan_construction": {
                "status": "measured",
                "seconds": plan_seconds,
            },
            "caller_visible_batch_execution": {
                "status": "measured",
                "first_seconds": first_seconds,
                "steady_seconds": steady_seconds,
            },
            "storage_read": {
                "status": "measured-in-native-receipt",
                "first_time_ns": first_stage_timing["storage_read_time_ns"],
                "steady_time_ns": [
                    timing["storage_read_time_ns"] for timing in steady_stage_timings
                ],
            },
            "decode_endian_predictor": {
                "status": "measured-in-native-receipt",
                "first_time_ns": first_stage_timing["decode_endian_predictor_time_ns"],
                "steady_time_ns": [
                    timing["decode_endian_predictor_time_ns"]
                    for timing in steady_stage_timings
                ],
            },
            "layout_scatter_conversion": {
                "status": "measured-in-native-receipt",
                "first_time_ns": first_stage_timing["scatter_conversion_time_ns"],
                "steady_time_ns": [
                    timing["scatter_conversion_time_ns"]
                    for timing in steady_stage_timings
                ],
            },
            "per_execution_coherence": {
                "first": first_stage_timing,
                "steady": steady_stage_timings,
                "invariant": (
                    "nonnegative native stages; stage sum no greater than "
                    "caller-visible duration within 100 microseconds"
                ),
            },
            "compute_consumer": {"status": "not-applicable"},
            "device_completion": {"status": "not-applicable"},
        },
        "interpretation": {
            "timing_boundary": (
                "Python read_many_into call through the one-call instrumentation shim, "
                "including the complete synchronous native host execution and receipt"
            ),
            "included": [
                "native storage reads",
                "TIFF chunk decode/copy",
                "layout scatter",
                "native result and receipt production",
                "Python/native transition",
            ],
            "excluded": [
                "RasterSource open and metadata parse",
                "GDAL correctness oracle",
                "destination allocation",
                "batch plan construction",
                "output fingerprinting",
            ],
            "claim_scope": (
                "measured evidence for this exact identity packet only; do not project "
                "to compressed, masked, overview, remote COG, GPU, or write workloads"
            ),
        },
        "source_info_after_measurement": source_info,
    }
    if comparator.get("status") == "measured":
        report["comparator"]["median_scalar_over_batch_ratio"] = (
            comparator["median_seconds"] / median_seconds
        )
    rendered = json.dumps(json_value(report), indent=2, sort_keys=True) + "\n"
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        with arguments.output.open("x") as destination:
            destination.write(rendered)
    else:
        sys.stdout.write(rendered)


if __name__ == "__main__":
    main()
