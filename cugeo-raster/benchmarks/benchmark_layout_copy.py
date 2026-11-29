#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark explicit cugeo-raster host BIP/BSQ layout copies with JSON evidence."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import pathlib
import platform
import resource
import shutil
import statistics
import subprocess
import sys
import time
from typing import Any

import numpy as np

import cugeo.raster
from cugeo.raster import _core


SCHEMA_VERSION = 1
DEFAULT_SEED = 20260913
RECEIPT_FIELDS = (
    "source_layout",
    "destination_layout",
    "source_residency",
    "destination_residency",
    "backend",
    "path",
    "logical_bytes",
    "output_bytes",
    "conversion_bytes",
    "copy_bytes",
    "allocation_count",
    "allocated_bytes",
    "host_to_device_transfer_bytes",
    "device_to_host_transfer_bytes",
    "device_to_device_copy_bytes",
    "execution_time_ns",
)
PHASE3_UNTRACKED_PATHS = (
    "benchmarks/benchmark_layout_copy.py",
    "docs/layout-copy-benchmark.md",
    "examples/prepared_layout_probe.rs",
    "python_tests/test_layout_copy.py",
    "src/layout_copy.rs",
    "src/layout_copy/prepared.rs",
    "tests/layout_copy.rs",
    "tests/layout_copy_prepared.rs",
)


def command_output(*arguments: str, cwd: pathlib.Path | None = None) -> str | None:
    try:
        return subprocess.check_output(
            arguments, cwd=cwd, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def tool_version(name: str) -> str | None:
    executable = shutil.which(name)
    if executable is None:
        candidate = pathlib.Path.home() / ".cargo" / "bin" / name
        executable = str(candidate) if candidate.is_file() else None
    return command_output(executable, "--version") if executable is not None else None


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_state_identity(root: pathlib.Path) -> dict[str, Any]:
    tracked_patch = subprocess.run(
        ["git", "diff", "--binary", "HEAD"],
        cwd=root,
        check=False,
        stdout=subprocess.PIPE,
    ).stdout
    untracked_output = command_output(
        "git", "ls-files", "--others", "--exclude-standard", cwd=root
    )
    untracked = set(untracked_output.splitlines() if untracked_output else [])
    digest = hashlib.sha256()
    digest.update(b"tracked-diff\0")
    digest.update(tracked_patch)
    hashed_untracked = []
    for relative in PHASE3_UNTRACKED_PATHS:
        if relative not in untracked:
            continue
        path = root / relative
        if not path.is_file():
            continue
        content = path.read_bytes()
        digest.update(b"untracked\0")
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(content)
        hashed_untracked.append(
            {"path": relative, "bytes": len(content), "sha256": sha256_bytes(content)}
        )
    return {
        "sha256": digest.hexdigest(),
        "tracked_diff_bytes": len(tracked_patch),
        "untracked_files": hashed_untracked,
        "excluded_untracked_paths": sorted(untracked - set(PHASE3_UNTRACKED_PATHS)),
        "limitation": (
            "The hash includes every tracked diff plus the explicit Phase 3 "
            "untracked source allowlist; excluded untracked contents are not hashed."
        ),
    }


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


def peak_rss_bytes() -> int:
    multiplier = 1024 if sys.platform.startswith("linux") else 1
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * multiplier


def enum_value(value: Any) -> Any:
    return value.value if hasattr(value, "value") else value


def receipt_evidence(receipt: Any) -> dict[str, Any]:
    if dataclasses.is_dataclass(receipt) and not isinstance(receipt, type):
        raw = dataclasses.asdict(receipt)
    else:
        raw = {name: getattr(receipt, name) for name in RECEIPT_FIELDS}
    return {name: enum_value(raw[name]) for name in RECEIPT_FIELDS}


def prepared_receipt_evidence(receipt: Any) -> dict[str, Any]:
    return {
        "route": receipt.route.name.lower().replace("_", "-"),
        "worker_count": receipt.worker_count,
        "retained_host_requested_bytes": receipt.retained_host_requested_bytes,
        "retained_host_high_water_bytes": receipt.retained_host_high_water_bytes,
        "execution_allocation_count": receipt.execution_allocation_count,
        "execution_allocated_bytes": receipt.execution_allocated_bytes,
        "memory_resource": receipt.memory_resource,
        "requested_byte_accounting_is_exact": (
            receipt.requested_byte_accounting_is_exact
        ),
        "allocator_bytes_are_exact": receipt.allocator_bytes_are_exact,
        "allocator_bytes_are_measured": receipt.allocator_bytes_are_measured,
    }


def prepared_memory_evidence(memory: Any) -> dict[str, Any]:
    evidence = dataclasses.asdict(memory)
    evidence["route"] = memory.route.name.lower().replace("_", "-")
    return evidence


def make_source(
    layout: str,
    height: int,
    width: int,
    bands: int,
    dtype: np.dtype[Any],
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if np.issubdtype(dtype, np.integer):
        high = min(int(np.iinfo(dtype).max) + 1, 65536)
        logical = rng.integers(0, high, size=(height, width, bands), dtype=dtype)
    else:
        logical = rng.standard_normal(
            size=(height, width, bands), dtype=np.float32
        ).astype(dtype, copy=False)
    if layout == "bip":
        return logical.transpose(2, 0, 1)
    return np.ascontiguousarray(logical.transpose(2, 0, 1))


def independent_reference(source: np.ndarray, direction: str) -> np.ndarray:
    if direction == "bsq-to-bip":
        return np.ascontiguousarray(source.transpose(1, 2, 0)).transpose(2, 0, 1)
    return np.ascontiguousarray(source)


def logical_hwb(array: np.ndarray, layout: str) -> np.ndarray:
    return array.transpose(1, 2, 0)


def output_storage(layout, height, width, bands, dtype):
    if layout == "bip":
        return np.empty((height, width, bands), dtype=dtype).transpose(2, 0, 1)
    return np.empty((bands, height, width), dtype=dtype)


def array_sha256(array: np.ndarray, *, physical: bool = False) -> str:
    contiguous = np.ravel(array, order="K") if physical else np.ascontiguousarray(array)
    return hashlib.sha256(memoryview(contiguous).cast("B")).hexdigest()


def validate_receipt(
    receipt: dict[str, Any],
    *,
    source_layout: str,
    destination_layout: str,
    bands: int,
    logical_bytes: int,
    allocation_mode: str,
) -> None:
    expected_source_layout = "single-band-packed" if bands == 1 else source_layout
    expected_destination_layout = (
        "single-band-packed" if bands == 1 else destination_layout
    )
    if not str(receipt["source_layout"]).endswith(expected_source_layout):
        raise RuntimeError("receipt source layout differs from the requested layout")
    if not str(receipt["destination_layout"]).endswith(expected_destination_layout):
        raise RuntimeError(
            "receipt destination layout differs from the requested layout"
        )
    if (
        receipt["logical_bytes"] != logical_bytes
        or receipt["output_bytes"] != logical_bytes
    ):
        raise RuntimeError("receipt byte counts differ from the logical payload")
    expected_conversion_bytes = 0 if bands == 1 else logical_bytes
    if (
        receipt["conversion_bytes"] != expected_conversion_bytes
        or receipt["copy_bytes"] != logical_bytes
    ):
        raise RuntimeError("BIP/BSQ receipt does not identify copied conversion bytes")
    if receipt["backend"] != "host":
        raise RuntimeError("layout copy used an unexpected backend")
    if (
        receipt["source_residency"] != "host"
        or receipt["destination_residency"] != "host"
    ):
        raise RuntimeError("NumPy layout copy used an unexpected residency")
    expected_path = (
        "host-direct-copy"
        if bands == 1
        else f"host-{source_layout}-to-{destination_layout}-c{bands}"
        if bands in (3, 4, 8)
        else f"host-{source_layout}-to-{destination_layout}-generic"
    )
    if receipt["path"] != expected_path:
        raise RuntimeError("receipt path does not identify the requested conversion")
    if receipt["allocation_count"] != 0 or receipt["allocated_bytes"] != 0:
        raise RuntimeError("caller-owned output unexpectedly reports a native allocation")
    for name in (
        "host_to_device_transfer_bytes",
        "device_to_host_transfer_bytes",
        "device_to_device_copy_bytes",
    ):
        if receipt[name] != 0:
            raise RuntimeError(f"host layout copy unexpectedly reports {name}")
    if (
        not isinstance(receipt["execution_time_ns"], int)
        or receipt["execution_time_ns"] < 0
    ):
        raise RuntimeError(
            "receipt execution time must be nonnegative integer nanoseconds"
        )


def run_direction(
    direction: str,
    *,
    height: int,
    width: int,
    bands: int,
    dtype: np.dtype[Any],
    seed: int,
    warmup: int,
    iterations: int,
    allocation_mode: str,
    prepared_workers: int,
) -> dict[str, Any]:
    source_layout, destination_layout = direction.split("-to-")
    source = make_source(source_layout, height, width, bands, dtype, seed)
    reference = independent_reference(source, direction)
    destination = output_storage(destination_layout, height, width, bands, dtype) if allocation_mode == "reuse" else None
    destination_identity = (
        {"python_id": id(destination), "data_pointer": int(destination.ctypes.data)}
        if destination is not None
        else None
    )
    prepared = None
    prepared_memory = None
    if prepared_workers:
        if allocation_mode != "reuse":
            raise RuntimeError("prepared benchmark requires caller-owned output reuse")
        policy = "serial" if prepared_workers == 1 else "require-threaded"
        prepared_memory = cugeo.raster.lowlevel.PreparedLayoutCopy.memory_info(
            source,
            destination,


            policy=policy,
            max_workers=prepared_workers,
            parallel_threshold_bytes=0,
        )
        prepared = cugeo.raster.lowlevel.PreparedLayoutCopy(
            source,
            destination,


            policy=policy,
            max_workers=prepared_workers,
            parallel_threshold_bytes=0,
            memory_budget_bytes=prepared_memory.minimum_memory_budget_bytes,
        )

    def operation() -> Any:
        if prepared is not None:
            return prepared.execute(source, destination)
        return cugeo.raster.lowlevel.copy_layout(
            source,


            out=destination if destination is not None else output_storage(destination_layout, height, width, bands, dtype),
        )

    # This first call is recorded as cold evidence but excluded from the warm
    # sample distribution. No warm sample is accepted before exact independent-
    # reference agreement and receipt validation.
    cold_started = time.perf_counter_ns()
    correctness_result = operation()
    correctness_copy = getattr(
        correctness_result.receipt, "copy", correctness_result.receipt
    )
    correctness_receipt = receipt_evidence(correctness_copy)
    correctness_prepared_receipt = (
        prepared_receipt_evidence(correctness_result.receipt)
        if prepared is not None
        else None
    )
    cold_caller_ns = time.perf_counter_ns() - cold_started
    validate_receipt(
        correctness_receipt,
        source_layout=source_layout,
        destination_layout=destination_layout,
        bands=bands,
        logical_bytes=source.nbytes,
        allocation_mode=allocation_mode,
    )
    if correctness_result.array.shape != reference.shape or not np.array_equal(
        correctness_result.array, reference, equal_nan=True
    ):
        raise RuntimeError(f"{direction} does not exactly match the NumPy oracle")
    if destination is not None and correctness_result.array is not destination:
        raise RuntimeError(
            "copy_layout did not return caller-owned out by object identity"
        )

    for _ in range(warmup):
        result = operation()
        copy_receipt = getattr(result.receipt, "copy", result.receipt)
        validate_receipt(
            receipt_evidence(copy_receipt),
            source_layout=source_layout,
            destination_layout=destination_layout,
            bands=bands,
            logical_bytes=source.nbytes,
            allocation_mode=allocation_mode,
        )
        if not np.array_equal(result.array, reference, equal_nan=True):
            raise RuntimeError(f"{direction} warmup changed the output")

    rss_before_timing = peak_rss_bytes()
    caller_samples_ns = []
    native_samples_ns = []
    receipts = []
    prepared_receipts = []
    result = correctness_result
    for _ in range(iterations):
        started = time.perf_counter_ns()
        result = operation()
        caller_elapsed = time.perf_counter_ns() - started
        copy_receipt = getattr(result.receipt, "copy", result.receipt)
        receipt = receipt_evidence(copy_receipt)
        validate_receipt(
            receipt,
            source_layout=source_layout,
            destination_layout=destination_layout,
            bands=bands,
            logical_bytes=source.nbytes,
            allocation_mode=allocation_mode,
        )
        if receipt["execution_time_ns"] > caller_elapsed:
            raise RuntimeError("native execution time exceeds caller-visible wall time")
        caller_samples_ns.append(caller_elapsed)
        native_samples_ns.append(receipt["execution_time_ns"])
        receipts.append(receipt)
        if prepared is not None:
            prepared_receipt = prepared_receipt_evidence(result.receipt)
            if (
                prepared_receipt["worker_count"] != prepared_workers
                or prepared_receipt["execution_allocation_count"] != 0
                or prepared_receipt["execution_allocated_bytes"] != 0
            ):
                raise RuntimeError("prepared receipt differs from requested workers")
            prepared_receipts.append(prepared_receipt)
    rss_after_timing = peak_rss_bytes()

    if not np.array_equal(result.array, reference, equal_nan=True):
        raise RuntimeError(f"{direction} timed execution changed the output")
    if destination is not None and (
        result.array is not destination
        or id(destination) != destination_identity["python_id"]
        or int(destination.ctypes.data) != destination_identity["data_pointer"]
    ):
        raise RuntimeError(
            "caller-owned output object or pointer changed during timing"
        )

    median_ns = statistics.median(caller_samples_ns)
    result_evidence = {
        "direction": direction,
        "status": "measured-correct",
        "workload": {
            "height": height,
            "width": width,
            "bands": bands,
            "dtype": dtype.name,
            "source_shape": list(source.shape),
            "source_strides_bytes": list(source.strides),
            "destination_shape": list(result.array.shape),
            "destination_strides_bytes": list(result.array.strides),
            "logical_bytes": source.nbytes,
            "generated_fixture_recipe": (
                "numpy default_rng values in packed source layout"
            ),
            "seed": seed,
        },
        "correctness": {
            "oracle": "NumPy transpose plus independent contiguous materialization",
            "comparison": "exact dtype, shape, and sample equality",
            "checked_before_timing": True,
            "source_physical_sha256": array_sha256(source, physical=True),
            "reference_physical_sha256": array_sha256(reference, physical=True),
            "output_physical_sha256": array_sha256(result.array, physical=True),
            "output_logical_hwb_sha256": array_sha256(
                logical_hwb(result.array, destination_layout)
            ),
            "reference_logical_hwb_sha256": array_sha256(
                logical_hwb(reference, destination_layout)
            ),
        },
        "timing": {
            "clock": "time.perf_counter_ns (host monotonic)",
            "cold_caller_ns": cold_caller_ns,
            "warmup_iterations": warmup,
            "iterations": iterations,
            "caller_boundary": (
                "Python prepared execute call including preflight, controller, and "
                "native execution"
                if prepared is not None
                else "Python copy_layout call including binding and native execution"
            ),
            "native_receipt_boundary": (
                "native payload copy loop after descriptor validation"
            ),
            "allocation_in_caller_timing": allocation_mode == "allocate",
            "caller_samples_ns": caller_samples_ns,
            "caller_median_ns": median_ns,
            "caller_minimum_ns": min(caller_samples_ns),
            "caller_maximum_ns": max(caller_samples_ns),
            "native_execution_samples_ns": native_samples_ns,
            "native_execution_median_ns": statistics.median(native_samples_ns),
            "median_logical_gib_per_second": source.nbytes / median_ns * 1e9 / 2**30,
        },
        "memory": {
            "allocation_mode": allocation_mode,
            "source_bytes": source.nbytes,
            "destination_bytes": result.array.nbytes,
            "independent_reference_bytes": reference.nbytes,
            "planned_python_payload_live_bytes_during_timed_call": (
                source.nbytes * (3 if allocation_mode == "reuse" else 4)
            ),
            "planned_python_payload_explanation": (
                "reuse retains source, oracle, and caller destination; allocate "
                "also retains the prior result while the next output is allocated"
            ),
            "native_operation_temporary_bytes": 0,
            "prepared_plan": (
                prepared_memory_evidence(prepared_memory)
                if prepared_memory is not None
                else None
            ),
            "caller_destination_identity": destination_identity,
            "process_peak_rss_before_timing_bytes": rss_before_timing,
            "process_peak_rss_after_timing_bytes": rss_after_timing,
            "rss_limitation": (
                "ru_maxrss is a cumulative whole-process high-water mark, not an "
                "operation-local allocation measurement"
            ),
        },
        "correctness_receipt": correctness_receipt,
        "timed_receipts": receipts,
        "correctness_prepared_receipt": correctness_prepared_receipt,
        "timed_prepared_receipts": prepared_receipts,
    }
    if prepared is not None:
        prepared.close()
    return result_evidence


def repository_identity(root: pathlib.Path, cargo_features: str) -> dict[str, Any]:
    library = _core._library_path().resolve()
    status = command_output("git", "status", "--short", cwd=root)
    return {
        "repository_root": str(root),
        "revision": command_output("git", "rev-parse", "HEAD", cwd=root),
        "worktree_dirty": bool(status),
        "worktree_status": status.splitlines() if status else [],
        "source_state": source_state_identity(root),
        "cargo_lock_sha256": sha256_file(root / "Cargo.lock"),
        "cugeo_raster_version": cugeo.raster.__version__,
        "cugeo_raster_module": str(pathlib.Path(cugeo.raster.__file__).resolve()),
        "native_library": str(library),
        "native_library_sha256": sha256_file(library),
        "native_build_profile": (
            "release"
            if "release" in library.parts
            else "debug"
            if "debug" in library.parts
            else "unknown"
        ),
        "cargo_features_declared_by_caller": cargo_features,
        "cargo_feature_identity_limitation": (
            "Cargo features are not embedded in the native library; pass the exact "
            "build feature set with --cargo-features"
        ),
        "capabilities": cugeo.raster.diagnostics.capabilities(),
    }


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--direction",
        choices=("both", "bip-to-bsq", "bsq-to-bip"),
        default="both",
    )
    parser.add_argument(
        "--prepared-workers",
        type=int,
        choices=(0, 1, 2, 4, 8),
        default=0,
        help=(
            "0 benchmarks the ordinary serial API; 1 benchmarks a prepared "
            "serial owner; 2/4/8 require that many persistent-route participants"
        ),
    )
    parser.add_argument("--height", type=int, default=4096)
    parser.add_argument("--width", type=int, default=4096)
    parser.add_argument("--bands", type=int, default=3)
    parser.add_argument(
        "--dtype", choices=("uint8", "uint16", "float32"), default="uint16"
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=11)
    parser.add_argument(
        "--cargo-features",
        default="unknown-not-declared",
        help="exact Cargo feature set used to build the measured native library",
    )
    parser.add_argument(
        "--allocation-mode",
        choices=("reuse", "allocate"),
        default="reuse",
        help=(
            "reuse caller-owned out, or include library output allocation in each call"
        ),
    )
    arguments = parser.parse_args()
    if min(arguments.height, arguments.width, arguments.bands) <= 0:
        parser.error("--height, --width, and --bands must be positive")
    if arguments.warmup < 0:
        parser.error("--warmup must be nonnegative")
    if arguments.iterations < 1:
        parser.error("--iterations must be positive")
    if arguments.prepared_workers and arguments.allocation_mode != "reuse":
        parser.error("--prepared-workers requires --allocation-mode reuse")
    return arguments


def main() -> None:
    arguments = parse_arguments()
    root = pathlib.Path(__file__).resolve().parents[1]
    directions = (
        ("bip-to-bsq", "bsq-to-bip")
        if arguments.direction == "both"
        else (arguments.direction,)
    )
    workload_results = [
        run_direction(
            direction,
            height=arguments.height,
            width=arguments.width,
            bands=arguments.bands,
            dtype=np.dtype(arguments.dtype),
            seed=arguments.seed,
            warmup=arguments.warmup,
            iterations=arguments.iterations,
            allocation_mode=arguments.allocation_mode,
            prepared_workers=arguments.prepared_workers,
        )
        for direction in directions
    ]
    report = {
        "schema_version": SCHEMA_VERSION,
        "role": "cugeo-raster-host-layout-copy-performance-evidence",
        "status": "measured-correct",
        "identity": {
            "repository": repository_identity(root, arguments.cargo_features),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_model": cpu_model(),
            "logical_cpu_count": os.cpu_count(),
            "python": sys.version,
            "numpy": np.__version__,
            "rustc": tool_version("rustc"),
            "cargo": tool_version("cargo"),
            "cc": command_output("cc", "--version"),
        },
        "protocol": {
            "directions": list(directions),
            "explicit_backend": "host",
            "fallback_allowed": False,
            "prepared_workers": arguments.prepared_workers,
            "cache_policy": "not applicable; generated caller-resident arrays",
            "stream_count": 0,
            "device_transfer_bytes_expected": 0,
            "statistic": "median caller-visible nanoseconds with full sample list",
        },
        "results": workload_results,
        "qualification": {
            "performance_threshold": None,
            "claim": "descriptive same-run host layout-copy measurement only",
            "limitations": [
                (
                    "No acceptance threshold or unchanged comparator is defined by "
                    "this harness."
                ),
                (
                    "Generated packed host arrays do not qualify pitched/general "
                    "strides, BIL, identity copy, file I/O, codecs, pinned host "
                    "memory, CUDA, or pipeline routing."
                ),
                (
                    "CPU affinity, frequency, power state, NUMA placement, and "
                    "page-cache state are not controlled by the harness."
                ),
                (
                    "The independent NumPy oracle and hashes are outside the timed "
                    "boundary."
                ),
                (
                    "Prepared measurements are layout conversion only and do not "
                    "qualify planar file I/O or an end-to-end gate."
                ),
            ],
        },
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
