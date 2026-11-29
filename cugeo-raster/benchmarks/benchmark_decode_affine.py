#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DC0 prepared decode-to-affine benchmark and evidence packet writer.

The measured TIFF lanes invoke a crate-private Rust engine. JPEG2000 is
represented explicitly as unavailable until its prepared owner lands; this
keeps the evidence shape comparable without treating unlike compressed stages
as though they were the same operation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import tempfile
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.characterization.common import (  # noqa: E402
    atomic_write_json,
    environment_identity,
    repository_identity,
    sha256_file,
    timing_summary,
    utc_now,
    validate_named,
)


SCHEMA_ID = "https://cugeo-raster.local/schemas/decode-affine-packet-v1.json"
SCHEMA_NAME = "decode-affine-packet.schema.json"
FEATURES = ["cuda", "nvtiff", "nvimagecodec"]
MEASURED_BACKENDS = ("nvtiff-prepared", "nvimagecodec-tiff-prepared")
ALL_BACKENDS = (*MEASURED_BACKENDS, "nvimagecodec-jpeg2000-prepared")
TIFF_LICENSE_RECORD_PATH = "tests/data/README.md"
CUSTOM_ALLOCATOR_CAPACITY = 512 * 1024 * 1024


def _shared_checkout_root() -> pathlib.Path:
    common = subprocess.run(
        ["git", "rev-parse", "--git-common-dir"],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    ).stdout.strip()
    path = pathlib.Path(common)
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve().parent


def _python_nvidia_root(package: str, header: str) -> pathlib.Path:
    candidates = []
    for checkout in (ROOT, _shared_checkout_root()):
        candidates.extend(
            sorted((checkout / ".venv/lib").glob(f"python*/site-packages/nvidia/{package}"))
        )
    roots = [
        candidate.resolve()
        for candidate in candidates
        if (candidate / "include" / header).is_file()
    ]
    if not roots:
        raise RuntimeError(f"cannot resolve exact {package} build root")
    return roots[0]


def build_roots() -> dict[str, pathlib.Path]:
    configured_cuda = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if configured_cuda:
        cuda = pathlib.Path(configured_cuda).resolve()
    elif os.environ.get("CUDACXX"):
        cuda = pathlib.Path(os.environ["CUDACXX"]).resolve().parent.parent
    else:
        cuda = pathlib.Path("/usr/local/cuda").resolve()
    nvtiff = (
        pathlib.Path(os.environ["NVTIFF_ROOT"]).resolve()
        if os.environ.get("NVTIFF_ROOT")
        else _python_nvidia_root("nvtiff", "nvtiff.h")
    )
    nvimagecodec = (
        pathlib.Path(os.environ["NVIMGCODEC_ROOT"]).resolve()
        if os.environ.get("NVIMGCODEC_ROOT")
        else _python_nvidia_root("nvimgcodec", "nvimgcodec.h")
    )
    return {"cuda": cuda, "nvtiff": nvtiff, "nvimagecodec": nvimagecodec}


def _macro_version(path: pathlib.Path, prefix: str, include_build: bool = False) -> str:
    values: dict[str, str] = {}
    for line in path.read_text().splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[0] == "#define" and fields[1].startswith(prefix):
            values[fields[1]] = fields[2]
    version = ".".join(values[f"{prefix}{name}"] for name in ("MAJOR", "MINOR", "PATCH"))
    if include_build:
        version += f"+{values[f'{prefix}BUILD']}"
    return version


def _library_identity(path: pathlib.Path, version: str) -> dict[str, Any]:
    resolved = path.resolve(strict=True)
    return {"path": str(resolved), "sha256": sha256_file(resolved), "version": version}


def build_identity() -> dict[str, Any]:
    roots = build_roots()
    cuda_manifest = roots["cuda"] / "version.json"
    cuda_versions = json.loads(cuda_manifest.read_text())
    nvcc = (roots["cuda"] / "bin/nvcc").resolve(strict=True)
    nvcc_version = subprocess.run(
        [str(nvcc), "--version"], text=True, stdout=subprocess.PIPE, check=True
    ).stdout.strip().splitlines()[-1]
    nvtiff_header = roots["nvtiff"] / "include/nvtiff_version.h"
    nvimagecodec_header = roots["nvimagecodec"] / "include/nvimgcodec_version.h"
    return {
        "cargo_test_profile": {
            "name": "test",
            "opt_level": "0",
            "debug": "full",
            "debug_assertions": True,
            "overflow_checks": True,
        },
        "rust": {
            "cargo_version": subprocess.run(
                ["cargo", "--version"],
                text=True,
                stdout=subprocess.PIPE,
                check=True,
            ).stdout.strip(),
            "rustc_version": subprocess.run(
                ["rustc", "--version", "--verbose"],
                text=True,
                stdout=subprocess.PIPE,
                check=True,
            ).stdout.strip(),
        },
        "cuda_toolkit": {
            "status": "used",
            "root": str(roots["cuda"]),
            "version": cuda_versions["cuda"]["version"],
            "version_manifest_path": str(cuda_manifest.resolve(strict=True)),
            "version_manifest_sha256": sha256_file(cuda_manifest),
            "compiler_path": str(nvcc),
            "compiler_sha256": sha256_file(nvcc),
            "compiler_version": nvcc_version,
            "runtime": _library_identity(
                roots["cuda"] / "lib64/libcudart.so",
                cuda_versions["cuda_cudart"]["version"],
            ),
        },
        "native_libraries": {
            "nvtiff": {
                "status": "used",
                "root": str(roots["nvtiff"]),
                "header_path": str(nvtiff_header.resolve(strict=True)),
                "header_sha256": sha256_file(nvtiff_header),
                "library": _library_identity(
                    roots["nvtiff"] / "lib/libnvtiff.so.0",
                    _macro_version(nvtiff_header, "NVTIFF_VER_", include_build=True),
                ),
            },
            "nvimagecodec": {
                "status": "used",
                "root": str(roots["nvimagecodec"]),
                "header_path": str(nvimagecodec_header.resolve(strict=True)),
                "header_sha256": sha256_file(nvimagecodec_header),
                "library": _library_identity(
                    roots["nvimagecodec"] / "libnvimgcodec.so.0",
                    _macro_version(nvimagecodec_header, "NVIMGCODEC_VER_"),
                ),
            },
        },
        "optional_dependencies": {
            name: {"status": "not-applicable", "reason": "feature not enabled for DC0"}
            for name in ("cugeo_proj", "npp", "rmm")
        },
    }


def stage(
    availability: str,
    clock: str,
    boundary: str,
    samples: list[int] | None = None,
    reason: str | None = None,
) -> dict[str, Any]:
    values = samples or []
    return {
        "availability": availability,
        "clock": clock,
        "boundary": boundary,
        "reason": reason,
        "samples_ns": values,
        "summary_ns": timing_summary(values),
    }


def unavailable_stage(boundary: str, reason: str) -> dict[str, Any]:
    return stage("unavailable", "none", boundary, reason=reason)


def identity() -> dict[str, Any]:
    repository = repository_identity(FEATURES)
    compiled_sms = repository["compiled_sms"]
    if compiled_sms is None:
        for line in (ROOT / "config/production-build.txt").read_text().splitlines():
            if line.startswith("cuda.architectures.default="):
                compiled_sms = line.partition("=")[2].split(",")
                break
    status_lines = subprocess.run(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        check=False,
    ).stdout.splitlines()
    dirty_paths = sorted(
        path
        for line in status_lines
        for path in line[3:].split(" -> ")
        if path
    )
    digest = hashlib.sha256(b"cugeo.raster.decode-affine-benchmark-source-v1\0")
    for relative in (
        "benchmarks/benchmark_decode_affine.py",
        "src/decode_affine_benchmark.rs",
        "src/codec_test_support.rs",
        "src/diagnostics/host_support.rs",
        "benchmarks/characterization/schemas/decode-affine-packet.schema.json",
    ):
        digest.update(relative.encode())
        digest.update(b"\0")
        digest.update((ROOT / relative).read_bytes())
        digest.update(b"\0")
    return {
        "revision": repository["revision"],
        "dirty": repository["dirty"],
        "dirty_paths": dirty_paths,
        "dirty_source_sha256": repository["dirty_source_sha256"],
        "cargo_lock_sha256": repository["cargo_lock_sha256"],
        "benchmark_source_sha256": digest.hexdigest(),
        "build": build_identity(),
        "features": FEATURES,
        "compiled_sms": compiled_sms,
        "environment": environment_identity(ROOT / "tests/data"),
    }


def tiff_fixture_provenance(subject: str) -> dict[str, Any]:
    return {
        "subject": subject,
        "kind": "derived-third-party",
        "origin": "https://raw.githubusercontent.com/mommermi/geotiff_sample/52e65c3e5529d3c5bc51788cec60dc94ba92b80a/sample.tif",
        "upstream_revision": "52e65c3e5529d3c5bc51788cec60dc94ba92b80a",
        "retrieved_on": "2026-09-11",
        "local_modification": "renamed only; pixel and metadata content are unchanged",
        "license_record": {
            "path": TIFF_LICENSE_RECORD_PATH,
            "sha256": sha256_file(ROOT / TIFF_LICENSE_RECORD_PATH),
        },
        "redistribution": "allowed-with-notice",
        "required_notice": "Contains modified Copernicus Sentinel data 2020",
    }


def fixture(backend: str) -> dict[str, Any]:
    if backend == "nvimagecodec-jpeg2000-prepared":
        return {
            "id": "jpeg2000.geojp2-u16-c3",
            "path": "tests/data/jpeg2000/geojp2_u16_c3.jp2",
            "sha256": "75d20d072c412835e59637fbd4a30089a2002838d15ecf046b9b1b4d5fee6cb1",
            "manifest_path": "tests/data/jpeg2000/SOURCE_MANIFEST.json",
            "manifest_record_id": "jpeg2000.geojp2-u16-c3",
            "format_family": "jpeg2000",
            "container": "jp2",
            "width": 40,
            "height": 28,
            "bands": 3,
            "dtype": "uint16",
            "file_size_bytes": 3208,
            "byte_order": "not-applicable",
            "interleave": "pixel",
            "organization": "codestream",
            "block": None,
            "compression": "jpeg2000-reversible",
            "predictor": "none",
            "levels": 3,
            "overviews": [],
            "masks": [],
            "nodata": None,
            "crs": "EPSG:32631",
            "transform": [590690.0, 10.0, 0.0, 5790400.0, 0.0, -10.0],
            "oracle": {
                "producer": "gdal_translate GDAL 3.8.4",
                "driver": "JP2OpenJPEG",
                "inside_timing": False,
            },
            "provenance": tiff_fixture_provenance("source-tiff"),
        }
    return {
        "id": "sentinel2-bgr-10m-1001-square",
        "path": "tests/data/sentinel2_bgr_10m_1001x1001.tif",
        "sha256": "90e611b06752b44ddafd0259d12becd685ce10d0676bd533e4ede93bb7b655ce",
        "manifest_path": None,
        "manifest_record_id": None,
        "format_family": "tiff",
        "container": "geotiff",
        "width": 1001,
        "height": 1001,
        "bands": 3,
        "dtype": "uint16",
        "file_size_bytes": 6018396,
        "byte_order": "little",
        "interleave": "pixel",
        "organization": "striped",
        "block": {"kind": "strip", "width": 1001, "height": 1},
        "compression": "none",
        "predictor": "none",
        "levels": 1,
        "overviews": [],
        "masks": [],
        "nodata": None,
        "crs": "EPSG:32631",
        "transform": [590520.0, 10.0, 0.0, 5790630.0, 0.0, -10.0],
        "oracle": {
            "producer": "external GDAL Python binding",
            "driver": "GTiff",
            "inside_timing": False,
        },
        "provenance": tiff_fixture_provenance("fixture"),
    }


def blank_packet(
    backend: str,
    status: str,
    reason: str,
    warmups: int,
    repetitions: int,
    cold_samples: int,
    run_groups: int,
    timeout_seconds: int,
    packet_identity: dict[str, Any],
) -> dict[str, Any]:
    selected_fixture = fixture(backend)
    width = selected_fixture["width"]
    height = selected_fixture["height"]
    unavailable = {
        name: unavailable_stage(boundary, reason)
        for name, boundary in {
            "open_native_parse": "source open through owned native metadata parse",
            "codec_prepare": "prepared foreign decoder construction",
            "compressed_read_staging": "backend-specific compressed read and staging",
            "decode_submit": "host entry through decode submission return",
            "decode_device_complete": "same-stream event before decode through event after decode",
            "controller_scheduling": "API-required host controller scheduling",
            "affine_prepare": "immutable affine plan and CUDA prepared owner construction",
            "affine_submit": "host entry through affine execution-owner construction",
            "affine_device_complete": "decode-boundary event through post-affine event",
            "warm_composition": "decode host entry through affine device completion",
            "cold_full_composition": "open/parse through prepare, decode, and affine device completion",
        }.items()
    }
    packet = {
        "$schema": SCHEMA_ID,
        "schema_version": 1,
        "packet_type": "decode-affine-benchmark",
        "status": status,
        "reason": reason,
        "identity": packet_identity,
        "fixture": selected_fixture,
        "workload": {
            "backend": backend,
            "codec_family": selected_fixture["format_family"],
            "source_window": [0, 0, width, height],
            "output_extent": [width, height],
            "affine": [1.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            "interpolation": "nearest",
            "warmups": warmups,
            "repetitions": 0,
            "cold_samples_per_group": cold_samples,
            "run_group_count": run_groups,
            "timeout_seconds": timeout_seconds,
            "memory_policy": {
                "custom_allocator_device_cap_bytes": None,
                "custom_allocator_pinned_cap_bytes": None,
                "caller_capacity_bytes": None,
                "total_memory_ceiling_known": False,
                "total_memory_ceiling_bytes": None,
                "reason": reason,
            },
            "page_cache_policy": "unmeasured",
        },
        "contract": {
            "source_allocation": {
                "owner": "caller",
                "count": 1,
                "residency": "cuda-device",
                "layout": "pitched-bip",
                "pitch_bytes": None,
                "extent_bytes": None,
            },
            "decoder_reused": False,
            "affine_plan_reused": False,
            "stream": {"explicit": True, "non_default": True, "count": 0},
            "ordering": "same-caller-stream-and-completion-events",
            "host_wait_between_decode_and_affine": False,
            "pixel_round_trip": "none",
            "conversion": "unavailable",
        },
        "timings": unavailable,
        "run_groups": [],
        "throughput": {
            "decoded_bytes_per_second": timing_summary([]),
            "output_bytes_per_second": timing_summary([]),
        },
        "correctness": {
            "status": "not-run",
            "decoded_pixels_exact": None,
            "output_pixels_exact": None,
            "status_exact": None,
            "validity_exact": None,
            "source_padding_exact": None,
            "destination_padding_exact": None,
            "validity_unused_bits_exact": None,
            "fingerprints": {
                "algorithm": "fnv1a64-native-endian-v1",
                "decoded": None,
                "output": None,
                "status": None,
                "validity": None,
            },
        },
        "resources": {
            "cugeo_raster_h2d_bytes": None,
            "cugeo_raster_d2h_bytes": None,
            "cugeo_raster_d2d_bytes": None,
            "codec_conversion_bytes": None,
            "foreign_transfer_bytes": None,
            "foreign_device_bytes": {"known": False, "bytes": None, "reason": reason},
            "foreign_pinned_bytes": {"known": False, "bytes": None, "reason": reason},
            "custom_allocator": {
                "known": False,
                "device_budget_bytes": None,
                "pinned_budget_bytes": None,
                "retained_device_high_water_bytes": None,
                "retained_pinned_high_water_bytes": None,
                "transient_device_high_water_bytes": None,
                "transient_pinned_high_water_bytes": None,
                "reason": reason,
            },
            "caller_allocations": {
                "count": None,
                "source_capacity_bytes": None,
                "destination_capacity_bytes": None,
                "status_capacity_bytes": None,
                "validity_capacity_bytes": None,
                "total_capacity_bytes": None,
                "high_water_bytes": None,
            },
            "encoded_file_bytes": selected_fixture["file_size_bytes"],
            "compressed_bytes_read": {"known": False, "bytes": None, "reason": reason},
            "validation_d2h_bytes_per_iteration": None,
            "validation_iteration_count": 0,
            "validation_d2h_bytes_total": 0,
        },
        "child_receipts": {"codec": [], "affine": []},
    }
    validate_named(packet, SCHEMA_NAME)
    return packet


def gpu_available() -> tuple[bool, str | None]:
    try:
        completed = subprocess.run(
            ["nvidia-smi", "-L"],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return False, f"CUDA device probe unavailable: {error}"
    if completed.returncode != 0 or not completed.stdout.strip():
        detail = completed.stderr.strip() or "nvidia-smi reported no devices"
        return False, detail
    return True, None


def verify_fixture(backend: str) -> None:
    expected = fixture(backend)
    path = ROOT / expected["path"]
    if not path.is_file():
        raise RuntimeError(f"fixture is missing: {path}")
    observed = sha256_file(path)
    if observed != expected["sha256"]:
        raise RuntimeError(
            f"fixture hash mismatch for {path}: expected {expected['sha256']}, observed {observed}"
        )


def run_engine(
    backend: str,
    mode: str,
    warmups: int,
    repetitions: int,
    timeout_seconds: int,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="cugeo-raster-dc0-") as directory:
        raw_path = pathlib.Path(directory) / "raw.json"
        environment = os.environ.copy()
        roots = build_roots()
        environment.update(
            {
                "CUDA_HOME": str(roots["cuda"]),
                "NVTIFF_ROOT": str(roots["nvtiff"]),
                "NVIMGCODEC_ROOT": str(roots["nvimagecodec"]),
                "CARGO_PROFILE_TEST_OPT_LEVEL": "0",
                "CARGO_PROFILE_TEST_DEBUG": "2",
                "CARGO_PROFILE_TEST_DEBUG_ASSERTIONS": "true",
                "CARGO_PROFILE_TEST_OVERFLOW_CHECKS": "true",
                "CUGEO_RASTER_DECODE_AFFINE_BACKEND": backend,
                "CUGEO_RASTER_DECODE_AFFINE_MODE": mode,
                "CUGEO_RASTER_DECODE_AFFINE_WARMUPS": str(warmups),
                "CUGEO_RASTER_DECODE_AFFINE_SAMPLES": str(repetitions),
                "CUGEO_RASTER_DECODE_AFFINE_RAW_OUTPUT": str(raw_path),
            }
        )
        completed = subprocess.run(
            [
                "cargo",
                "test",
                "--locked",
                "--no-default-features",
                "--features",
                ",".join(FEATURES),
                "--lib",
                "decode_affine_benchmark::decode_to_affine_packet",
                "--",
                "--ignored",
                "--exact",
                "--nocapture",
            ],
            cwd=ROOT,
            env=environment,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=timeout_seconds,
        )
        if completed.returncode != 0 or not raw_path.is_file():
            detail = (completed.stderr or completed.stdout).strip()
            raise RuntimeError(detail[-4000:] or "benchmark engine produced no evidence")
        return json.loads(raw_path.read_text())


def run_group(
    backend: str,
    cold_samples: int,
    warmups: int,
    repetitions: int,
    timeout_seconds: int,
) -> dict[str, Any]:
    cold = [
        run_engine(backend, "cold", 0, 0, timeout_seconds)
        for _ in range(cold_samples)
    ]
    warm = run_engine(backend, "warm", warmups, repetitions, timeout_seconds)
    return {"cold": cold, "warm": warm}


def _validate_raw_common(raw: dict[str, Any], backend: str) -> None:
    if raw.get("schema") != "cugeo.raster.decode-affine-raw/v1":
        raise ValueError("benchmark engine returned an unsupported raw schema")
    if raw.get("backend") != backend:
        raise ValueError("benchmark engine changed backend identity")
    contract_checks = (
        raw["allocation"]["source_count"] == 1,
        raw["allocation"]["source_layout"] == "pitched-bip",
        raw["reuse"]["decoder"] is True,
        raw["reuse"]["affine_plan"] is True,
        raw["stream"]["explicit"] is True,
        raw["stream"]["non_default"] is True,
        raw["ordering"]["host_wait_between_decode_and_affine"] is False,
        raw["protocol"]["validation_transfer_inside_timing"] is False,
    )
    if not all(contract_checks):
        raise ValueError("benchmark engine violated the frozen DC0 ownership or ordering contract")
    correctness_fields = (
        "decoded_pixels_exact",
        "output_pixels_exact",
        "status_exact",
        "validity_exact",
        "source_padding_exact",
        "destination_padding_exact",
        "validity_unused_bits_exact",
    )
    if not all(raw["correctness"].get(name) is True for name in correctness_fields):
        raise ValueError("benchmark engine did not prove every exact correctness field")


def _group_packet(
    raw_group: dict[str, Any], backend: str, group_index: int
) -> dict[str, Any]:
    cold = raw_group["cold"]
    warm = raw_group["warm"]
    if len(cold) < 5:
        raise ValueError("each run group requires at least five fresh-process cold samples")
    for raw in [*cold, warm]:
        _validate_raw_common(raw, backend)
    if any(raw["protocol"]["mode"] != "cold" for raw in cold):
        raise ValueError("cold sample was not produced by a cold-only fresh process")
    if any(raw["protocol"]["warmups"] or raw["protocol"]["samples"] for raw in cold):
        raise ValueError("cold-only process unexpectedly ran warm iterations")
    repetitions = int(warm["protocol"]["samples"])
    warmups = int(warm["protocol"]["warmups"])
    if warm["protocol"]["mode"] != "warm" or warmups < 5 or repetitions < 30:
        raise ValueError("warm process does not satisfy the frozen 5/30 protocol")
    cold_names = ("open_native_parse", "codec_prepare", "affine_prepare", "cold_full_composition")
    warm_names = (
        "decode_submit",
        "decode_device_complete",
        "affine_submit",
        "affine_device_complete",
        "warm_composition",
    )
    stage_samples: dict[str, list[int]] = {}
    for name in cold_names:
        values = []
        for raw in cold:
            sample = raw["stages"][name]["samples_ns"]
            if len(sample) != 1:
                raise ValueError(f"fresh-owner {name} must contain one sample")
            values.append(int(sample[0]))
        stage_samples[name] = values
    for name in warm_names:
        values = [int(value) for value in warm["stages"][name]["samples_ns"]]
        if len(values) != repetitions:
            raise ValueError(f"{name} sample count does not match the warm protocol")
        stage_samples[name] = values
    logical_bytes = int(warm["shape"][0] * warm["shape"][1] * warm["shape"][2] * 2)
    decoded_rates = [
        logical_bytes * 1_000_000_000.0 / value
        for value in stage_samples["decode_device_complete"]
    ]
    output_rates = [
        logical_bytes * 1_000_000_000.0 / value
        for value in stage_samples["affine_device_complete"]
    ]
    return {
        "group_index": group_index,
        "fresh_process_count": len(cold) + 1,
        "cold_owner_samples": len(cold),
        "warmups": warmups,
        "warm_samples": repetitions,
        "stage_samples": stage_samples,
        "decoded_rates": decoded_rates,
        "output_rates": output_rates,
        "throughput": {
            "decoded_bytes_per_second": timing_summary(decoded_rates),
            "output_bytes_per_second": timing_summary(output_rates),
        },
        "raws": [*cold, warm],
        "warm": warm,
    }


def measured_packet(
    raw_groups: list[dict[str, Any]],
    packet_identity: dict[str, Any],
    timeout_seconds: int = 180,
) -> dict[str, Any]:
    if len(raw_groups) < 2:
        raise ValueError("measured evidence requires at least two complete run groups")
    backend = str(raw_groups[0]["warm"]["backend"])
    if backend != "nvtiff-prepared":
        raise ValueError("only nvTIFF has complete controller-stage observability")
    groups = [
        _group_packet(raw, backend, index)
        for index, raw in enumerate(raw_groups)
    ]
    warm = groups[0]["warm"]
    fingerprints = warm["correctness"]
    expected_fingerprints = {
        name: fingerprints[name]
        for name in (
            "decoded_fnv1a64",
            "output_fnv1a64",
            "status_fnv1a64",
            "validity_fnv1a64",
        )
    }
    for group in groups:
        for raw in group["raws"]:
            observed = {name: raw["correctness"][name] for name in expected_fingerprints}
            if observed != expected_fingerprints:
                raise ValueError("run groups produced different correctness fingerprints")
    boundaries = {
        "open_native_parse": "source open through owned native metadata parse",
        "codec_prepare": "preparsed metadata validation through prepared foreign decoder construction",
        "compressed_read_staging": warm["stages"]["compressed_read_staging"]["reason"],
        "decode_submit": "host entry through decode execution-owner construction",
        "decode_device_complete": (
            "timing event before decode submission through same-stream event recorded after "
            "codec submission"
        ),
        "affine_prepare": "immutable affine plan and CUDA prepared owner construction",
        "affine_submit": "host entry through affine execution-owner construction",
        "affine_device_complete": "post-codec same-stream event through post-affine same-stream event",
        "warm_composition": (
            "decode host entry through post-affine event synchronization; excludes caller-buffer "
            "reset, execution cleanup, D2H validation, and oracle work"
        ),
        "cold_full_composition": (
            "native open/parse through decoder and affine preparation, decode/affine submission, "
            "and affine device completion; excludes caller allocations, buffer reset, execution "
            "cleanup, D2H validation, and oracle work"
        ),
    }
    timings: dict[str, Any] = {}
    for name in (
        "open_native_parse",
        "codec_prepare",
        "decode_submit",
        "decode_device_complete",
        "affine_prepare",
        "affine_submit",
        "affine_device_complete",
        "warm_composition",
        "cold_full_composition",
    ):
        values = [value for group in groups for value in group["stage_samples"][name]]
        clock = warm["stages"][name]["clock"]
        timings[name] = stage("measured", clock, boundaries[name], values)
    compressed = warm["stages"]["compressed_read_staging"]
    timings["compressed_read_staging"] = stage(
        "included-in-other-stage",
        "none",
        "backend-owned compressed read/staging is included in decode boundaries",
        reason=compressed["reason"],
    )
    timings["controller_scheduling"] = stage(
        "unavailable",
        "none",
        "no API-required host controller scheduling",
        reason="not applicable to direct nvTIFF",
    )
    all_raws = [raw for group in groups for raw in group["raws"]]
    resource = warm["resources"]
    caller_fields = (
        "caller_allocation_count",
        "caller_source_capacity_bytes",
        "caller_destination_capacity_bytes",
        "caller_status_capacity_bytes",
        "caller_validity_capacity_bytes",
        "caller_capacity_high_water_bytes",
        "validation_d2h_bytes_per_iteration",
    )
    for name in caller_fields:
        if any(raw["resources"][name] != resource[name] for raw in all_raws):
            raise ValueError(f"caller resource identity changed across fresh processes: {name}")
    caller_total = sum(
        int(resource[name])
        for name in (
            "caller_source_capacity_bytes",
            "caller_destination_capacity_bytes",
            "caller_status_capacity_bytes",
            "caller_validity_capacity_bytes",
        )
    )
    if resource["caller_allocation_count"] != 4 or resource["caller_capacity_high_water_bytes"] != caller_total:
        raise ValueError("caller allocation count or high-water total is incoherent")
    if (
        resource["caller_source_capacity_bytes"] != warm["allocation"]["source_extent_bytes"]
        or resource["caller_destination_capacity_bytes"]
        != warm["allocation"]["destination_extent_bytes"]
    ):
        raise ValueError("caller source/destination capacities changed from allocation extents")
    allocator_receipts = [raw["child_receipts"]["codec"]["allocator"] for raw in all_raws]
    if any(
        allocator[resource_name]["hard_capacity_bytes"] != CUSTOM_ALLOCATOR_CAPACITY
        for allocator in allocator_receipts
        for resource_name in ("device", "pinned")
    ):
        raise ValueError("custom allocator caps changed from the frozen DC0 policy")
    if any(
        value is not None
        for allocator in allocator_receipts
        for value in (
            allocator["unknown_foreign_device_bytes"],
            allocator["unknown_foreign_pinned_bytes"],
        )
    ):
        raise ValueError("nvTIFF unexpectedly claimed known foreign allocation bytes")
    retained_device_high_water = max(
        int(allocator[name])
        for allocator in allocator_receipts
        for name in (
            "prepared_create_retained_device_bytes",
            "execution_start_retained_device_bytes",
            "completion_retained_device_bytes",
        )
    )
    retained_pinned_high_water = max(
        int(allocator[name])
        for allocator in allocator_receipts
        for name in (
            "prepared_create_retained_pinned_bytes",
            "execution_start_retained_pinned_bytes",
            "completion_retained_pinned_bytes",
        )
    )
    validation_iterations = sum(
        int(raw["resources"]["validation_iteration_count"]) for raw in all_raws
    )
    group_evidence = []
    for group in groups:
        group_evidence.append(
            {
                "group_index": group["group_index"],
                "fresh_process_count": group["fresh_process_count"],
                "cold_owner_samples": group["cold_owner_samples"],
                "warmups": group["warmups"],
                "warm_samples": group["warm_samples"],
                "cold_full_composition": stage(
                    "measured",
                    "host-monotonic",
                    boundaries["cold_full_composition"],
                    group["stage_samples"]["cold_full_composition"],
                ),
                "warm_composition": stage(
                    "measured",
                    "host-monotonic",
                    boundaries["warm_composition"],
                    group["stage_samples"]["warm_composition"],
                ),
                "throughput": group["throughput"],
            }
        )
    all_decoded_rates = [value for group in groups for value in group["decoded_rates"]]
    all_output_rates = [value for group in groups for value in group["output_rates"]]
    packet = {
        "$schema": SCHEMA_ID,
        "schema_version": 1,
        "packet_type": "decode-affine-benchmark",
        "status": "measured",
        "reason": None,
        "identity": packet_identity,
        "fixture": fixture(backend),
        "workload": {
            "backend": backend,
            "codec_family": "tiff",
            "source_window": warm["source_window"],
            "output_extent": warm["shape"][:2],
            "affine": warm["affine"],
            "interpolation": warm["interpolation"],
            "warmups": min(group["warmups"] for group in groups),
            "repetitions": min(group["warm_samples"] for group in groups),
            "cold_samples_per_group": min(group["cold_owner_samples"] for group in groups),
            "run_group_count": len(groups),
            "timeout_seconds": timeout_seconds,
            "memory_policy": {
                "custom_allocator_device_cap_bytes": CUSTOM_ALLOCATOR_CAPACITY,
                "custom_allocator_pinned_cap_bytes": CUSTOM_ALLOCATOR_CAPACITY,
                "caller_capacity_bytes": caller_total,
                "total_memory_ceiling_known": False,
                "total_memory_ceiling_bytes": None,
                "reason": "unknown foreign allocator bypasses prevent a total-memory ceiling",
            },
            "page_cache_policy": "hot-page-cache-preloaded-before-each-run-group",
        },
        "contract": {
            "source_allocation": {
                "owner": "caller",
                "count": warm["allocation"]["source_count"],
                "residency": "cuda-device",
                "layout": warm["allocation"]["source_layout"],
                "pitch_bytes": warm["allocation"]["source_pitch_bytes"],
                "extent_bytes": warm["allocation"]["source_extent_bytes"],
            },
            "decoder_reused": warm["reuse"]["decoder"],
            "affine_plan_reused": warm["reuse"]["affine_plan"],
            "stream": warm["stream"],
            "ordering": warm["ordering"]["mechanism"],
            "host_wait_between_decode_and_affine": warm["ordering"][
                "host_wait_between_decode_and_affine"
            ],
            "pixel_round_trip": "validation-after-timing",
            "conversion": "none",
        },
        "timings": timings,
        "run_groups": group_evidence,
        "throughput": {
            "decoded_bytes_per_second": timing_summary(all_decoded_rates),
            "output_bytes_per_second": timing_summary(all_output_rates),
        },
        "correctness": {
            "status": "passed",
            "decoded_pixels_exact": fingerprints["decoded_pixels_exact"],
            "output_pixels_exact": fingerprints["output_pixels_exact"],
            "status_exact": fingerprints["status_exact"],
            "validity_exact": fingerprints["validity_exact"],
            "source_padding_exact": fingerprints["source_padding_exact"],
            "destination_padding_exact": fingerprints["destination_padding_exact"],
            "validity_unused_bits_exact": fingerprints["validity_unused_bits_exact"],
            "fingerprints": {
                "algorithm": "fnv1a64-native-endian-v1",
                "decoded": fingerprints["decoded_fnv1a64"],
                "output": fingerprints["output_fnv1a64"],
                "status": fingerprints["status_fnv1a64"],
                "validity": fingerprints["validity_fnv1a64"],
            },
        },
        "resources": {
            "cugeo_raster_h2d_bytes": 0,
            "cugeo_raster_d2h_bytes": 0,
            "cugeo_raster_d2d_bytes": 0,
            "codec_conversion_bytes": 0,
            "foreign_transfer_bytes": None,
            "foreign_device_bytes": {
                "known": False,
                "bytes": None,
                "reason": "nvTIFF exposes callbacks but cannot enumerate allocator bypasses",
            },
            "foreign_pinned_bytes": {
                "known": False,
                "bytes": None,
                "reason": "nvTIFF exposes callbacks but cannot enumerate allocator bypasses",
            },
            "custom_allocator": {
                "known": True,
                "device_budget_bytes": max(a["device"]["hard_capacity_bytes"] for a in allocator_receipts),
                "pinned_budget_bytes": max(a["pinned"]["hard_capacity_bytes"] for a in allocator_receipts),
                "retained_device_high_water_bytes": retained_device_high_water,
                "retained_pinned_high_water_bytes": retained_pinned_high_water,
                "transient_device_high_water_bytes": max(a["execution_transient_device_peak_bytes"] for a in allocator_receipts),
                "transient_pinned_high_water_bytes": max(a["execution_transient_pinned_peak_bytes"] for a in allocator_receipts),
                "reason": "known custom hard-capped allocator observations; excludes unknown foreign bypasses",
            },
            "caller_allocations": {
                "count": resource["caller_allocation_count"],
                "source_capacity_bytes": resource["caller_source_capacity_bytes"],
                "destination_capacity_bytes": resource["caller_destination_capacity_bytes"],
                "status_capacity_bytes": resource["caller_status_capacity_bytes"],
                "validity_capacity_bytes": resource["caller_validity_capacity_bytes"],
                "total_capacity_bytes": resource["caller_capacity_high_water_bytes"],
                "high_water_bytes": resource["caller_capacity_high_water_bytes"],
            },
            "encoded_file_bytes": resource["encoded_file_bytes"],
            "compressed_bytes_read": {
                "known": False,
                "bytes": None,
                "reason": "backend does not expose compressed storage bytes read",
            },
            "validation_d2h_bytes_per_iteration": resource["validation_d2h_bytes_per_iteration"],
            "validation_iteration_count": validation_iterations,
            "validation_d2h_bytes_total": resource["validation_d2h_bytes_per_iteration"] * validation_iterations,
        },
        "child_receipts": {
            "codec": [raw["child_receipts"]["codec"] for raw in all_raws],
            "affine": [raw["child_receipts"]["affine"] for raw in all_raws],
        },
    }
    validate_named(packet, SCHEMA_NAME)
    return packet


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=(*ALL_BACKENDS, "all"), default="all")
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--cold-samples", type=int, default=5)
    parser.add_argument("--run-groups", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--output", type=pathlib.Path)
    parser.add_argument(
        "--force-no-device",
        action="store_true",
        help="emit schema-valid no-device evidence without probing or building GPU code",
    )
    arguments = parser.parse_args()
    if (
        arguments.warmups < 5
        or arguments.samples < 30
        or arguments.cold_samples < 5
        or arguments.run_groups < 2
        or arguments.timeout < 1
    ):
        parser.error(
            "measured protocol requires --warmups >= 5, --samples >= 30, "
            "--cold-samples >= 5, --run-groups >= 2, and --timeout > 0"
        )

    selected = ALL_BACKENDS if arguments.backend == "all" else (arguments.backend,)
    packet_identity = identity()
    device, device_reason = gpu_available()
    if arguments.force_no_device:
        device, device_reason = False, "forced no-device evidence mode"
    packets = []
    failures = False
    for backend in selected:
        try:
            verify_fixture(backend)
        except RuntimeError as error:
            failures = True
            packets.append(
                blank_packet(
                    backend,
                    "failed",
                    str(error),
                    arguments.warmups,
                    arguments.samples,
                    arguments.cold_samples,
                    arguments.run_groups,
                    arguments.timeout,
                    packet_identity,
                )
            )
            continue
        if backend == "nvimagecodec-jpeg2000-prepared":
            packets.append(
                blank_packet(
                    backend,
                    "unavailable",
                    "prepared JPEG2000 decoder ownership is not present at this revision; DC2 owns that implementation",
                    arguments.warmups,
                    arguments.samples,
                    arguments.cold_samples,
                    arguments.run_groups,
                    arguments.timeout,
                    packet_identity,
                )
            )
            continue
        if backend == "nvimagecodec-tiff-prepared":
            packets.append(
                blank_packet(
                    backend,
                    "unavailable",
                    "nvImageCodec future-host controller completion is API-required but not yet independently instrumented; the lane is intentionally unmeasured",
                    arguments.warmups,
                    arguments.samples,
                    arguments.cold_samples,
                    arguments.run_groups,
                    arguments.timeout,
                    packet_identity,
                )
            )
            continue
        if not device:
            packets.append(
                blank_packet(
                    backend,
                    "no-device",
                    device_reason or "no CUDA device is visible",
                    arguments.warmups,
                    arguments.samples,
                    arguments.cold_samples,
                    arguments.run_groups,
                    arguments.timeout,
                    packet_identity,
                )
            )
            continue
        try:
            groups = []
            for _ in range(arguments.run_groups):
                # DC0's default policy is a hot page cache. Preload outside every
                # process timing boundary, then launch fresh cold owners.
                (ROOT / fixture(backend)["path"]).read_bytes()
                groups.append(
                    run_group(
                        backend,
                        arguments.cold_samples,
                        arguments.warmups,
                        arguments.samples,
                        arguments.timeout,
                    )
                )
            packets.append(
                measured_packet(
                    groups,
                    packet_identity,
                    arguments.timeout,
                )
            )
        except Exception as error:
            failures = True
            packets.append(
                blank_packet(
                    backend,
                    "failed",
                    f"benchmark engine failed: {error}",
                    arguments.warmups,
                    arguments.samples,
                    arguments.cold_samples,
                    arguments.run_groups,
                    arguments.timeout,
                    packet_identity,
                )
            )

    document = {
        "generated_at": utc_now(),
        "packet_schema": SCHEMA_ID,
        "packets": packets,
    }
    if arguments.output:
        atomic_write_json(arguments.output, document)
    else:
        json.dump(document, sys.stdout, indent=2, sort_keys=True)
        sys.stdout.write("\n")
    return 2 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
