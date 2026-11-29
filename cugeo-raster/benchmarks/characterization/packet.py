# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Normalize existing benchmark reports into the common performance packet."""

from __future__ import annotations

import hashlib
import os
import pathlib
import resource
import sys
from typing import Any

from .common import sha256_file, timing_summary, utc_now, validate_named


INCLUDED_NONE = {
    "open": False,
    "parse": False,
    "allocation": False,
    "io": False,
    "decode": False,
    "conversion": False,
    "transfer": False,
    "synchronization": False,
    "finalization": False,
    "python": False,
}


def _empty_correctness(status: str = "not-run") -> dict[str, Any]:
    return {
        "status": status,
        "output_sha256": None,
        "validity_sha256": None,
        "status_sha256": None,
        "provenance_sha256": None,
        "tolerance": None,
    }


def _empty_bytes() -> dict[str, int | None]:
    return {
        "logical": None,
        "physical": None,
        "encoded": None,
        "decoded": None,
        "transferred": None,
        "scratch": None,
    }


def _empty_memory() -> dict[str, Any]:
    return {
        "peak_rss_bytes": None,
        "peak_device_bytes": None,
        "planned_live_bytes": None,
        "foreign_exclusions": [],
    }


def _empty_routes() -> dict[str, Any]:
    return {
        "storage": "none",
        "parser": "none",
        "codec": "none",
        "conversion": "none",
        "geometry": "none",
        "compute": "none",
        "fallback": False,
    }


def _configuration(**overrides: Any) -> dict[str, Any]:
    try:
        affinity = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity = None
    result = {
        "cache_policy": "not-applicable",
        "threads": 1,
        "streams": 0,
        "affinity": affinity,
        "tile_size": None,
        "memory_budget_bytes": None,
    }
    result.update(overrides)
    return result


def _ordered_receipt_sha256(values: list[str]) -> str:
    digest = hashlib.sha256(b"cugeo.raster.ordered-receipts-v1\0")
    for value in values:
        digest.update(value.encode())
        digest.update(b"\0")
    return digest.hexdigest()


def _tested_artifact_identity(
    identity: dict[str, Any], result: dict[str, Any]
) -> dict[str, Any]:
    artifact = pathlib.Path(result["invocation"]["command"][0]).resolve()
    tested = dict(identity)
    tested["native_library_path"] = str(artifact)
    tested["native_library_sha256"] = sha256_file(artifact)
    return tested


def unmeasured_packet(
    *,
    row_id: str,
    operation: str,
    semantic_variant: str,
    reason: str,
    identity: dict[str, Any],
    environment: dict[str, Any],
    status: str = "unmeasured",
) -> dict[str, Any]:
    packet = {
        "schema_version": 1,
        "packet_type": "performance-packet",
        "row_id": row_id,
        "status": status,
        "reason": reason,
        "identity": identity,
        "environment": environment,
        "fixture": {"recipe": None, "seed": None, "sha256": None, "metadata": {}},
        "workload": {
            "operation": operation,
            "semantic_variant": semantic_variant,
            "implementation": "unmeasured",
            "comparison_group": None,
            "parameters": {},
            "timing_boundary": "not measured",
        },
        "routes": _empty_routes(),
        "correctness": _empty_correctness(),
        "timing": {
            "clock": "not measured",
            "cold_wall_seconds": None,
            "warmups": 0,
            "repetitions": 0,
            "raw_samples_seconds": [],
            "summary_seconds": timing_summary([]),
            "stages": {},
            "included": dict(INCLUDED_NONE),
        },
        "bytes": _empty_bytes(),
        "memory": _empty_memory(),
        "configuration": _configuration(),
        "evidence": {
            "source": "generated placeholder",
            "raw_result": None,
            "measured_at": utc_now(),
            "qualifies_capability": False,
        },
    }
    validate_named(packet, "performance-packet.schema.json")
    return packet


def _canonical_cpu_io_backend(value: str) -> str:
    """Normalize legacy comparator identities without rewriting raw evidence."""
    if value == "gdal-python-rasterio":
        return "gdal-direct-python"
    return value


def cpu_io_packets(
    report: dict[str, Any],
    *,
    raw_path: pathlib.Path,
    identity: dict[str, Any],
    environment: dict[str, Any],
) -> list[dict[str, Any]]:
    suite_correct = report.get("correctness", {}).get("status") == "passed"
    fixture = report.get("identity", {}).get("fixtures", [])
    combined_hash = None
    if len(fixture) == 1:
        combined_hash = fixture[0].get("sha256")
    packets = []
    for result in report.get("results", []):
        status = result.get("status")
        if status != "passed":
            backend = result.get("backend") or result.get("invocation", {}).get(
                "backend_requested", "unknown"
            )
            backend = _canonical_cpu_io_backend(str(backend))
            packets.append(
                unmeasured_packet(
                    row_id="tiff.read.host.uncompressed",
                    operation="TIFF host read",
                    semantic_variant=f"{backend} comparator lane",
                    reason=result.get("reason") or f"raw runner status: {status}",
                    identity=identity,
                    environment=environment,
                    status="unsupported" if status == "unsupported" else "unmeasured",
                )
            )
            continue
        timing = result["timing"]
        workload = result["workload"]
        backend = _canonical_cpu_io_backend(result["backend"])
        samples = [float(value) for value in timing["seconds"]]
        correctness = "passed" if suite_correct else "failed"
        packet_status = "passed" if suite_correct else "failed"
        decoded = int(workload["requested_decoded_bytes"])
        packet = {
            "schema_version": 1,
            "packet_type": "performance-packet",
            "row_id": "tiff.read.host.uncompressed",
            "status": packet_status,
            "reason": None if suite_correct else "cross-backend canonical hashes disagree",
            "identity": identity,
            "environment": environment,
            "fixture": {
                "recipe": "repository TIFF input",
                "seed": workload.get("seed"),
                "sha256": combined_hash,
                "metadata": result.get("image", {}),
            },
            "workload": {
                "operation": "TIFF host read",
                "semantic_variant": workload["operation"],
                "implementation": backend,
                "comparison_group": (
                    "tiff-host-read:"
                    f"{workload['operation']}:threads={workload['threads']}:"
                    f"request={workload.get('request_size')}:count={workload.get('request_count')}:"
                    f"cache={workload['cache_state']}"
                ),
                "parameters": workload,
                "timing_boundary": timing["boundary"],
            },
            "routes": {
                "storage": "host filesystem",
                "parser": "native-tiff" if backend == "cugeo-raster-native" else backend,
                "codec": "native uncompressed" if backend == "cugeo-raster-native" else backend,
                "conversion": "none or comparator canonical layout outside timing",
                "geometry": "explicit windows",
                "compute": "host",
                "fallback": False,
            },
            "correctness": {
                "status": correctness,
                "output_sha256": result["correctness"]["canonical_sha256"],
                "validity_sha256": None,
                "status_sha256": None,
                "provenance_sha256": None,
                "tolerance": None,
            },
            "timing": {
                "clock": "time.perf_counter host monotonic",
                "cold_wall_seconds": timing.get("cold_seconds"),
                "warmups": int(timing["warmup_iterations"]),
                "repetitions": len(samples),
                "raw_samples_seconds": samples,
                "summary_seconds": timing_summary(samples),
                "stages": {"cold_complete_seconds": timing.get("cold_seconds")},
                "included": dict(INCLUDED_NONE)
                | {
                    "io": True,
                    "decode": True,
                    "python": True,
                    "allocation": bool(workload.get("allocation_in_read")),
                },
            },
            "bytes": {
                "logical": decoded,
                "physical": result.get("total_file_bytes"),
                "encoded": result.get("total_file_bytes"),
                "decoded": decoded,
                "transferred": 0,
                "scratch": None,
            },
            "memory": {
                "peak_rss_bytes": result.get("resources", {}).get("maximum_rss_bytes"),
                "peak_device_bytes": None,
                "planned_live_bytes": decoded,
                "foreign_exclusions": ["allocator-internal and filesystem page-cache memory"],
            },
            "configuration": _configuration(
                cache_policy=workload["cache_state"],
                threads=workload["threads"],
                tile_size=workload.get("request_size"),
            ),
            "evidence": {
                "source": "benchmarks/run_cpu_io_suite.py",
                "raw_result": str(raw_path),
                "measured_at": utc_now(),
                "qualifies_capability": backend == "cugeo-raster-native",
            },
        }
        validate_named(packet, "performance-packet.schema.json")
        packets.append(packet)
    return packets


def layout_packets(
    report: dict[str, Any],
    *,
    raw_path: pathlib.Path,
    identity: dict[str, Any],
    environment: dict[str, Any],
) -> list[dict[str, Any]]:
    packets = []
    for result in report.get("results", []):
        samples = [value / 1e9 for value in result["timing"]["caller_samples_ns"]]
        receipt = result["timed_receipts"][-1]
        logical = int(result["workload"]["logical_bytes"])
        packet = {
            "schema_version": 1,
            "packet_type": "performance-packet",
            "row_id": "layout.copy.host",
            "status": "passed",
            "reason": None,
            "identity": identity,
            "environment": environment,
            "fixture": {
                "recipe": result["workload"]["generated_fixture_recipe"],
                "seed": result["workload"]["seed"],
                "sha256": result["correctness"]["source_physical_sha256"],
                "metadata": result["workload"],
            },
            "workload": {
                "operation": "unchanged-dtype layout copy",
                "semantic_variant": result["direction"],
                "implementation": "cugeo-raster-host",
                "comparison_group": None,
                "parameters": result["workload"],
                "timing_boundary": result["timing"]["caller_boundary"],
            },
            "routes": {
                "storage": "caller host memory",
                "parser": "none",
                "codec": "none",
                "conversion": receipt["path"],
                "geometry": "none",
                "compute": receipt["backend"],
                "fallback": False,
            },
            "correctness": {
                "status": "passed",
                "output_sha256": result["correctness"]["output_logical_hwb_sha256"],
                "validity_sha256": None,
                "status_sha256": None,
                "provenance_sha256": None,
                "tolerance": None,
            },
            "timing": {
                "clock": result["timing"]["clock"],
                "cold_wall_seconds": (
                    result["timing"].get("cold_caller_ns") / 1e9
                    if result["timing"].get("cold_caller_ns") is not None
                    else None
                ),
                "warmups": result["timing"]["warmup_iterations"],
                "repetitions": len(samples),
                "raw_samples_seconds": samples,
                "summary_seconds": timing_summary(samples),
                "stages": {
                    "native_execution_seconds": [value / 1e9 for value in result["timing"]["native_execution_samples_ns"]]
                },
                "included": dict(INCLUDED_NONE)
                | {"conversion": True, "python": True, "allocation": result["timing"]["allocation_in_caller_timing"]},
            },
            "bytes": {
                "logical": logical,
                "physical": logical,
                "encoded": None,
                "decoded": logical,
                "transferred": 0,
                "scratch": result["memory"]["native_operation_temporary_bytes"],
            },
            "memory": {
                "peak_rss_bytes": result["memory"]["process_peak_rss_after_timing_bytes"],
                "peak_device_bytes": None,
                "planned_live_bytes": result["memory"]["planned_python_payload_live_bytes_during_timed_call"],
                "foreign_exclusions": [result["memory"]["rss_limitation"]],
            },
            "configuration": _configuration(
                tile_size=[result["workload"]["height"], result["workload"]["width"]]
            ),
            "evidence": {
                "source": "benchmarks/benchmark_layout_copy.py",
                "raw_result": str(raw_path),
                "measured_at": utc_now(),
                "qualifies_capability": True,
            },
        }
        validate_named(packet, "performance-packet.schema.json")
        packets.append(packet)
    return packets


def annual_state_packets(
    report: dict[str, Any],
    *,
    raw_path: pathlib.Path,
    identity: dict[str, Any],
    environment: dict[str, Any],
) -> list[dict[str, Any]]:
    suite_correct = report.get("correctness", {}).get("status") == "passed"
    packets = []
    for result in report.get("results", []):
        if result.get("status") != "passed":
            continue
        raw_timing = result["timing"]
        raw_fixture = result["fixture"]
        raw_memory = result["memory"]
        raw_bytes = result["bytes"]
        samples = [float(value) for value in raw_timing["total_seconds"]]
        hashes = result["correctness"]["hashes"]
        backend = result["backend"]
        geometry = raw_fixture["recipe"]["geometry"]
        packet = {
            "schema_version": 1,
            "packet_type": "performance-packet",
            "row_id": "annual-state.pipeline.python",
            "status": "passed" if suite_correct else "failed",
            "reason": None if suite_correct else "cugeo-raster and reference product hashes differ",
            "identity": identity,
            "environment": environment,
            "fixture": {
                "recipe": f"annual-state-{geometry}-v1",
                "seed": raw_fixture["recipe"]["seed"],
                "sha256": raw_fixture["manifest_sha256"],
                "metadata": raw_fixture["recipe"],
            },
            "workload": {
                "operation": "annual state mosaic",
                "semantic_variant": f"{geometry}:last-valid-explicit-qa",
                "implementation": backend,
                "comparison_group": f"annual-state:{geometry}:last-valid-explicit-qa",
                "parameters": result["workload"],
                "timing_boundary": raw_timing["boundary"],
            },
            "routes": {
                "storage": "host filesystem",
                "parser": "native-tiff" if backend == "cugeo-raster-python" else "Rasterio/GDAL",
                "codec": "uncompressed TIFF",
                "conversion": "none",
                "geometry": geometry,
                "compute": backend,
                "fallback": False,
            },
            "correctness": {
                "status": "passed" if suite_correct else "failed",
                "output_sha256": hashes["mosaic"],
                "validity_sha256": hashes["validity"],
                "status_sha256": hashes["status"],
                "provenance_sha256": hashes["provenance"],
                "tolerance": None,
            },
            "timing": {
                "clock": raw_timing["clock"],
                "cold_wall_seconds": raw_timing.get("cold_wall_seconds"),
                "warmups": raw_timing["warmups"],
                "repetitions": len(samples),
                "raw_samples_seconds": samples,
                "summary_seconds": timing_summary(samples),
                "stages": raw_timing["stage_samples_seconds"] | {"open_metadata_seconds": raw_timing["open_metadata_seconds"]},
                "included": dict(INCLUDED_NONE)
                | {"io": True, "decode": True, "geometry": True, "finalization": True, "python": True},
            },
            "bytes": {
                "logical": raw_bytes["logical_output_bytes"],
                "physical": raw_fixture["actual_bytes"],
                "encoded": raw_fixture["actual_bytes"],
                "decoded": raw_bytes["logical_input_bytes"],
                "transferred": 0,
                "scratch": None,
            },
            "memory": {
                "peak_rss_bytes": raw_memory["peak_rss_bytes"],
                "peak_device_bytes": None,
                "planned_live_bytes": raw_memory["planned_tile_live_bytes"]
                + raw_memory.get("configured_library_cache_bytes", 0),
                "foreign_exclusions": raw_memory["known_exclusions"],
            },
            "configuration": _configuration(
                cache_policy=(
                    "warm retained handles; GDAL cache "
                    f"{result['workload'].get('gdal_cache_max_bytes')} bytes; "
                    "filesystem page cache uncontrolled"
                    if backend == "rasterio-numpy-streaming"
                    else "warm retained native handles; filesystem page cache uncontrolled"
                ),
                tile_size=result["workload"]["tile_size"],
            ),
            "evidence": {
                "source": "benchmarks/run_annual_state_suite.py",
                "raw_result": str(raw_path),
                "measured_at": utc_now(),
                "qualifies_capability": backend == "cugeo-raster-python",
            },
        }
        # "geometry" is a stage, not one of the boundary flags in schema v1.
        packet["timing"]["included"].pop("geometry", None)
        validate_named(packet, "performance-packet.schema.json")
        packets.append(packet)
    return packets


def affine_host_packets(
    report: dict[str, Any],
    *,
    raw_path: pathlib.Path,
    identity: dict[str, Any],
    environment: dict[str, Any],
) -> list[dict[str, Any]]:
    packets = []
    fixture = report["fixture"]
    protocol = report["protocol"]
    logical = report["memory"]["output_bytes"]
    for result in report["results"]:
        samples = [float(value) for value in result["timing"]["samples_seconds"]]
        backend = result["backend"]
        packet = {
            "schema_version": 1,
            "packet_type": "performance-packet",
            "row_id": "affine.sample.host",
            "status": "passed",
            "reason": None,
            "identity": identity,
            "environment": environment,
            "fixture": {
                "recipe": fixture["recipe"],
                "seed": fixture["seed"],
                "sha256": fixture["sha256"],
                "metadata": {"shape": fixture["shape"], "dtype": fixture["dtype"]},
            },
            "workload": {
                "operation": "affine sampling",
                "semantic_variant": f"{result['case']}:{result['interpolation']}",
                "implementation": backend,
                "comparison_group": (
                    f"affine:{result['case']}:{result['interpolation']}:"
                    f"{fixture['shape']}:{fixture['dtype']}"
                ),
                "parameters": {
                    "coefficients": result["coefficients"],
                    "interpolation": result["interpolation"],
                    "plan_construction_seconds": result["plan_construction_seconds"],
                },
                "timing_boundary": protocol["timing_boundary"],
            },
            "routes": {
                "storage": "caller host memory",
                "parser": "none",
                "codec": "none",
                "conversion": "none",
                "geometry": "affine pixel-center mapping",
                "compute": backend,
                "fallback": False,
            },
            "correctness": {
                "status": "passed",
                "output_sha256": result["correctness"]["output_sha256"],
                "validity_sha256": result["correctness"]["validity_sha256"],
                "status_sha256": result["correctness"]["status_sha256"],
                "provenance_sha256": None,
                "tolerance": result["correctness"]["tolerance"],
            },
            "timing": {
                "clock": "time.perf_counter host monotonic",
                "cold_wall_seconds": result["timing"].get("cold_wall_seconds"),
                "warmups": protocol["warmups"],
                "repetitions": len(samples),
                "raw_samples_seconds": samples,
                "summary_seconds": timing_summary(samples),
                "stages": {"plan_construction_seconds": result["plan_construction_seconds"]},
                "included": dict(INCLUDED_NONE)
                | {"allocation": True, "geometry": True, "python": True},
            },
            "bytes": {
                "logical": logical,
                "physical": logical,
                "encoded": None,
                "decoded": logical,
                "transferred": 0,
                "scratch": None,
            },
            "memory": {
                "peak_rss_bytes": report["memory"]["peak_rss_bytes"],
                "peak_device_bytes": None,
                "planned_live_bytes": report["memory"]["source_bytes"] + logical,
                "foreign_exclusions": ["NumPy oracle temporaries and allocator retained memory"],
            },
            "configuration": _configuration(),
            "evidence": {
                "source": "benchmarks/benchmark_affine_host.py",
                "raw_result": str(raw_path),
                "measured_at": utc_now(),
                "qualifies_capability": backend == "cugeo-raster-host",
            },
        }
        packet["timing"]["included"].pop("geometry", None)
        validate_named(packet, "performance-packet.schema.json")
        packets.append(packet)
    return packets


def nvtiff_batch_packets(
    report: dict[str, Any],
    *,
    raw_path: pathlib.Path,
    identity: dict[str, Any],
    environment: dict[str, Any],
) -> list[dict[str, Any]]:
    """Normalize the independent prepared-decoder/stream nvTIFF suite."""
    status = report["status"]
    if status not in {"passed", "contaminated"}:
        packet = unmeasured_packet(
            row_id="tiff.read.device.nvtiff",
            operation="TIFF device read",
            semantic_variant="independent-prepared-streams",
            reason=report.get("reason") or f"nvTIFF suite status: {status}",
            identity=identity,
            environment=environment,
            status=status,
        )
        packet["evidence"].update(
            {
                "source": "benchmarks/run_nvtiff_batch_suite.py",
                "raw_result": str(raw_path),
            }
        )
        if status == "failed" and report.get("correctness"):
            packet["correctness"]["status"] = "failed"
            packet["correctness"]["output_sha256"] = _ordered_receipt_sha256(
                report["correctness"].get("actual", [])
            )
        validate_named(packet, "performance-packet.schema.json")
        return [packet]

    result = report["gpu_result"]
    correctness = report["correctness"]
    if report.get("identity", {}).get("revision") != identity.get("revision"):
        raise ValueError("nvTIFF benchmark revision differs from the repository")
    packet_identity = dict(identity)
    tested_executable = pathlib.Path(result["invocation"]["command"][0]).resolve()
    packet_identity["tested_executable_path"] = str(tested_executable)
    packet_identity["tested_executable_sha256"] = sha256_file(tested_executable)
    samples = [float(value) / 1000.0 for value in result["samples_ms"]]
    fixtures = report["fixtures"]
    fixture_hash = _ordered_receipt_sha256([item["sha256"] for item in fixtures])
    packet = {
        "schema_version": 1,
        "packet_type": "performance-packet",
        "row_id": "tiff.read.device.nvtiff",
        "status": status,
        "reason": report.get("reason"),
        "identity": packet_identity,
        "environment": environment,
        "fixture": {
            "recipe": "independent repository TIFF inputs",
            "seed": None,
            "sha256": fixture_hash,
            "metadata": {
                "files": fixtures,
                "width": result["width"],
                "height": result["height"],
                "bands": result["bands"],
            },
        },
        "workload": {
            "operation": "prepared nvTIFF independent-file batch decode",
            "semantic_variant": "independent-prepared-streams",
            "implementation": "cugeo-raster-nvtiff",
            "comparison_group": None,
            "parameters": {
                "lanes": result["lanes"],
                "host_handle_allocations_per_iteration": result[
                    "host_handle_allocations_per_iteration"
                ],
            },
            "timing_boundary": result["timing_boundary"],
        },
        "routes": {
            "storage": "nvTIFF internal host file path",
            "parser": "nvTIFF",
            "codec": "nvTIFF device decode",
            "conversion": "none",
            "geometry": "full image",
            "compute": "independent prepared decoders on CUDA streams",
            "fallback": False,
        },
        "correctness": {
            "status": correctness["status"],
            "output_sha256": _ordered_receipt_sha256(correctness["actual"]),
            "validity_sha256": None,
            "status_sha256": None,
            "provenance_sha256": None,
            "tolerance": None,
        },
        "timing": {
            "clock": "std::chrono::steady_clock with decode wait synchronization",
            "cold_wall_seconds": result["warmup_ms"] / 1000.0,
            "warmups": 1,
            "repetitions": len(samples),
            "raw_samples_seconds": samples,
            "summary_seconds": timing_summary(samples),
            "stages": {
                "warmup_seconds": result["warmup_ms"] / 1000.0,
                "preparation": "outside timed boundary",
                "validation_d2h": "outside timed boundary",
            },
            "included": dict(INCLUDED_NONE)
            | {
                "io": True,
                "decode": True,
                "synchronization": True,
                "finalization": True,
            },
        },
        "bytes": {
            "logical": result["aggregate_bytes"],
            "physical": sum(item["bytes"] for item in fixtures),
            "encoded": sum(item["bytes"] for item in fixtures),
            "decoded": result["aggregate_bytes"],
            "transferred": 0,
            "scratch": result["prepared_create_device_bytes"],
        },
        "memory": {
            "peak_rss_bytes": None,
            "peak_device_bytes": None,
            "planned_live_bytes": result["prepared_retained_device_bytes"],
            "foreign_exclusions": [
                "nvTIFF host allocations and CUDA allocator overhead are not attributed"
            ],
        },
        "configuration": _configuration(
            cache_policy="warm prepared decoders; filesystem cache uncontrolled",
            streams=result["lanes"],
        ),
        "evidence": {
            "source": "benchmarks/run_nvtiff_batch_suite.py",
            "raw_result": str(raw_path),
            "measured_at": utc_now(),
            "qualifies_capability": status == "passed",
        },
    }
    validate_named(packet, "performance-packet.schema.json")
    return [packet]


def temporal_packets(
    report: dict[str, Any],
    *,
    raw_path: pathlib.Path,
    identity: dict[str, Any],
    environment: dict[str, Any],
) -> list[dict[str, Any]]:
    """Normalize the isolated cugeo-raster/NumPy temporal reducer study."""
    suite_correct = report.get("correctness", {}).get("status") == "passed"
    packets = []
    for result in report.get("results", []):
        if result.get("status") != "passed":
            continue
        backend = result["backend"]
        height, width, bands = result["shape"]
        scenes = int(result["scenes"])
        reducer = result["reducer"]
        if backend == "cugeo-raster-host":
            raw = result["report"]
            if result["identity"].get("cugeo_raster_revision") != identity.get("revision"):
                raise ValueError("qualification binary revision differs from the repository")
            packet_identity = _tested_artifact_identity(identity, result)
            samples = [
                float(value) / 1e9
                for value in raw["warm"]["stages"]["library_compute_total"][
                    "nanoseconds"
                ]
            ]
            stage_samples = {
                name: [float(value) / 1e9 for value in values["nanoseconds"]]
                for name, values in raw["warm"]["stages"].items()
            }
            hashes = raw["correctness"]["hashes"]
            fixture = raw["fixture"]
            planned = raw["memory"]["known_caller_peak_live_bytes"]
            peak_rss = None
            algorithm = "bounded-streaming"
            qualifies = True
            cold_wall_seconds = (
                raw["cold"]["execution"]["library_compute_total_nanoseconds"] / 1e9
            )
        else:
            raw = result
            packet_identity = identity
            samples = [float(value) for value in raw["timing"]["library_compute_seconds"]]
            stage_samples = {
                "setup_or_materialization_seconds": raw["timing"][
                    "setup_or_materialization_seconds"
                ],
                "driver_total_seconds": raw["timing"]["driver_total_seconds"],
            }
            hashes = raw["correctness"]["hashes"]
            fixture = {
                "recipe": raw["semantic_identity"],
                "seed": "0x4355524153544552",
                "input_hash": None,
            }
            memory = raw["memory"]
            planned = memory["predicted_materialized_cube_bytes"] + memory[
                "predicted_materialized_validity_bytes"
            ]
            peak_rss = memory["process_peak_rss_bytes"]
            algorithm = raw["algorithm"]
            qualifies = False
            cold_wall_seconds = raw["timing"].get("cold_library_compute_seconds")
        output_hash = _ordered_receipt_sha256([hashes["pixels"]])
        provenance_hashes = [
            hashes.get("scene_id"),
            hashes.get("timestamp"),
            hashes.get("scene_ordinal"),
        ]
        packet = {
            "schema_version": 1,
            "packet_type": "performance-packet",
            "row_id": "temporal.reduce.host",
            "status": "passed" if suite_correct else "failed",
            "reason": None if suite_correct else "cugeo-raster and NumPy output receipts disagree",
            "identity": packet_identity,
            "environment": environment,
            "fixture": {
                "recipe": fixture["recipe"],
                "seed": int(fixture["seed"], 0),
                "sha256": (
                    _ordered_receipt_sha256([fixture["input_hash"]])
                    if fixture.get("input_hash")
                    else None
                ),
                "metadata": {
                    "shape": [height, width, bands],
                    "scenes": scenes,
                    "hash_algorithm": "fnv1a64-le-v1",
                },
            },
            "workload": {
                "operation": "already-aligned temporal reduction",
                "semantic_variant": (
                    f"{reducer}:{algorithm}:{width}x{height}x{bands}:scenes={scenes}"
                ),
                "implementation": backend if backend == "cugeo-raster-host" else f"numpy-{algorithm}",
                "comparison_group": (
                    f"temporal:{reducer}:{width}x{height}x{bands}:scenes={scenes}:"
                    f"{'streaming' if algorithm in {'bounded-streaming', 'streaming'} else algorithm}"
                ),
                "parameters": {
                    "shape": [height, width, bands],
                    "scenes": scenes,
                    "reducer": reducer,
                    "scene_cube": algorithm == "materialized",
                },
                "timing_boundary": (
                    "reducer compute over deterministic candidates; excludes candidate "
                    "generation/materialization"
                ),
            },
            "routes": {
                "storage": "caller host memory",
                "parser": "none",
                "codec": "none",
                "conversion": "none",
                "geometry": "already aligned",
                "compute": backend,
                "fallback": False,
            },
            "correctness": {
                "status": "passed" if suite_correct else "failed",
                "output_sha256": output_hash,
                "validity_sha256": _ordered_receipt_sha256([hashes["validity"]]),
                "status_sha256": _ordered_receipt_sha256([hashes["status"]]),
                "provenance_sha256": (
                    _ordered_receipt_sha256(
                        [value for value in provenance_hashes if value is not None]
                    )
                    if any(value is not None for value in provenance_hashes)
                    else None
                ),
                "tolerance": None,
            },
            "timing": {
                "clock": "host monotonic clock",
                "cold_wall_seconds": cold_wall_seconds,
                "warmups": int(report["configuration"]["warmup"]),
                "repetitions": len(samples),
                "raw_samples_seconds": samples,
                "summary_seconds": timing_summary(samples),
                "stages": stage_samples,
                "included": dict(INCLUDED_NONE) | {"finalization": True},
            },
            "bytes": {
                "logical": height * width * bands * 2,
                "physical": None,
                "encoded": None,
                "decoded": height * width * bands * 2 * scenes,
                "transferred": 0,
                "scratch": None,
            },
            "memory": {
                "peak_rss_bytes": peak_rss,
                "peak_device_bytes": None,
                "planned_live_bytes": planned,
                "foreign_exclusions": ["allocator-retained process memory"],
            },
            "configuration": _configuration(
                memory_budget_bytes=report["configuration"]["materialized_byte_limit"]
            ),
            "evidence": {
                "source": "benchmarks/run_composite_cpu_suite.py",
                "raw_result": str(raw_path),
                "measured_at": utc_now(),
                "qualifies_capability": qualifies,
            },
        }
        validate_named(packet, "performance-packet.schema.json")
        packets.append(packet)
    return packets


def orthorect_packets(
    report: dict[str, Any],
    *,
    raw_path: pathlib.Path,
    identity: dict[str, Any],
    environment: dict[str, Any],
) -> list[dict[str, Any]]:
    """Normalize the analytic host RPC/DEM qualification workload."""
    if report.get("run_status") != "passed" or len(report.get("workloads", [])) != 1:
        packet = unmeasured_packet(
            row_id="orthorectify.host",
            operation="RPC/DEM orthorectification",
            semantic_variant="analytic-rpc-dem-host",
            reason="qualification workload did not pass",
            identity=identity,
            environment=environment,
            status="failed",
        )
        packet["evidence"].update(
            {
                "source": "benchmarks/qualification/src/main.rs",
                "raw_result": str(raw_path),
            }
        )
        validate_named(packet, "performance-packet.schema.json")
        return [packet]
    if report["identity"].get("cugeo_raster_revision") != identity.get("revision"):
        raise ValueError("qualification binary revision differs from the repository")
    workload = report["workloads"][0]
    if workload["operation"] != "orthorectification":
        raise ValueError("orthorect packet received a different qualification workload")
    correctness = workload["correctness"]
    if correctness["status"] != "passed":
        raise ValueError("qualification report passed without orthorect correctness")
    invocation_result = {
        "invocation": report["characterization_invocation"],
    }
    packet_identity = _tested_artifact_identity(identity, invocation_result)
    samples = [
        float(value) / 1e9
        for value in workload["warm"]["stages"]["library_compute_total"][
            "nanoseconds"
        ]
    ]
    stages = {
        name: [float(value) / 1e9 for value in values["nanoseconds"]]
        for name, values in workload["warm"]["stages"].items()
    }
    semantic = workload["semantic_identity"]
    height, width, bands = semantic["shape"]
    hashes = correctness["hashes"]
    memory = workload["memory"]
    packet = {
        "schema_version": 1,
        "packet_type": "performance-packet",
        "row_id": "orthorectify.host",
        "status": "passed",
        "reason": None,
        "identity": packet_identity,
        "environment": environment,
        "fixture": {
            "recipe": workload["fixture"]["recipe"],
            "seed": int(workload["fixture"]["seed"], 0),
            "sha256": _ordered_receipt_sha256([workload["fixture"]["input_hash"]]),
            "metadata": semantic,
        },
        "workload": {
            "operation": "analytic RPC/DEM orthorectification",
            "semantic_variant": (
                f"{semantic['sensor']}:{semantic['image_interpolation']}:"
                f"{width}x{height}x{bands}"
            ),
            "implementation": "cugeo-raster-host",
            "comparison_group": None,
            "parameters": semantic,
            "timing_boundary": semantic["timing_boundary"],
        },
        "routes": {
            "storage": "caller host memory",
            "parser": "none",
            "codec": "none",
            "conversion": "none",
            "geometry": "cugeo-proj + RPC00B + raster DEM",
            "compute": "owned host geometry and nearest sampler",
            "fallback": False,
        },
        "correctness": {
            "status": "passed",
            "output_sha256": _ordered_receipt_sha256([hashes["pixels"]]),
            "validity_sha256": _ordered_receipt_sha256([hashes["validity"]]),
            "status_sha256": _ordered_receipt_sha256([hashes["status"]]),
            "provenance_sha256": None,
            "tolerance": None,
        },
        "timing": {
            "clock": "qualification host monotonic clock",
            "cold_wall_seconds": workload["cold"]["execution"][
                "library_compute_total_nanoseconds"
            ]
            / 1e9,
            "warmups": report["protocol"]["warmup_iterations"],
            "repetitions": len(samples),
            "raw_samples_seconds": samples,
            "summary_seconds": timing_summary(samples),
            "stages": stages
            | {
                "cold_plan_create_seconds": workload["cold"]["plan_create_nanoseconds"]
                / 1e9
            },
            "included": dict(INCLUDED_NONE) | {"finalization": True},
        },
        "bytes": {
            "logical": memory["destination_bytes"],
            "physical": memory["source_bytes"] + memory["terrain_bytes"],
            "encoded": None,
            "decoded": memory["source_bytes"] + memory["terrain_bytes"],
            "transferred": 0,
            "scratch": memory["geometry_scratch_bytes"],
        },
        "memory": {
            "peak_rss_bytes": report["protocol"]["rss_after_workloads_bytes"],
            "peak_device_bytes": None,
            "planned_live_bytes": memory["known_caller_peak_live_bytes"],
            "foreign_exclusions": ["internal plan bytes are not exposed"],
        },
        "configuration": _configuration(
            cache_policy=report["protocol"]["cache_policy"],
            tile_size=[height, width],
        ),
        "evidence": {
            "source": "benchmarks/qualification/src/main.rs",
            "raw_result": str(raw_path),
            "measured_at": utc_now(),
            "qualifies_capability": True,
        },
    }
    validate_named(packet, "performance-packet.schema.json")
    return [packet]


def current_peak_rss_bytes() -> int:
    multiplier = 1024 if sys.platform.startswith("linux") else 1
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * multiplier
