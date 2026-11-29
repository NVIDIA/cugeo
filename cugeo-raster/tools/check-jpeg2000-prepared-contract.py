#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the backend-neutral JP2 prepared-lifecycle contract offline."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import re
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "tests/abi"))
from inspect_header import clean_header, typed_records  # noqa: E402

CONTRACT_PATH = ROOT / "config/jpeg2000-prepared-contract-v1.json"
SCHEMA_PATH = ROOT / "config/jpeg2000-prepared-contract-v1.schema.json"
RUST_PATH = ROOT / "src/jpeg2000_prepared.rs"
LIB_PATH = ROOT / "src/lib.rs"
HEADER_PATH = ROOT / "include/cugeo/raster/raster.h"


class ContractError(ValueError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def object_value(value: Any, name: str) -> dict[str, Any]:
    require(isinstance(value, dict), f"{name} must be an object")
    return value


def list_value(value: Any, name: str) -> list[Any]:
    require(isinstance(value, list), f"{name} must be an array")
    return value


def unique_records(records: list[Any], key: str, name: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for index, raw in enumerate(records):
        record = object_value(raw, f"{name}[{index}]")
        value = record.get(key)
        require(isinstance(value, str) and value, f"{name}[{index}].{key} must be a string")
        require(value not in result, f"duplicate {name} {key} {value!r}")
        result[value] = record
    return result


def exact(actual: Any, expected: Any, name: str) -> None:
    require(actual == expected, f"{name} drifted: expected {expected!r}, got {actual!r}")


def assert_closed_schema(node: Any, path: str = "schema") -> None:
    if isinstance(node, dict):
        if node.get("type") == "object":
            require(node.get("additionalProperties") is False, f"{path} object must reject additional properties")
            properties = object_value(node.get("properties"), f"{path}.properties")
            required = node.get("required")
            require(isinstance(required, list), f"{path}.required must be an array")
            require(set(required) == set(properties), f"{path} must require every declared property")
        for key, value in node.items():
            assert_closed_schema(value, f"{path}.{key}")
    elif isinstance(node, list):
        for index, value in enumerate(node):
            assert_closed_schema(value, f"{path}[{index}]")


EXPECTED_OWNERSHIP = {
    "prepared_streams": "per-operation-with-preparation-convenience",
    "max_in_flight_per_prepared": 1,
    "busy_behavior": "reject-before-backend-submit",
    "concurrency": "shared-context-pool",
    "pool_authority": "one-native-context-pool",
    "preparation_slot_reservation": False,
    "shared_pressure": "success-null-execution-owned-availability",
    "state_capacity": "two-per-bank-lane-ceilings",
    "initialization_admission": "same-owner-generation-native-wait-or-successful-no-submit",
    "prepared_close_with_execution": "execution-retains-backend-state",
    "source_close_with_prepared": "prepared-retains-authoritative-compressed-snapshot",
}
EXPECTED_SOURCE_BYTES = {
    "open_behavior": "retain-opened-file-descriptor-and-advisory-native-metadata",
    "prepare_behavior": "one-bounded-descriptor-read-then-parse-immutable-owned-host-snapshot",
    "metadata_authority": "prepared-snapshot",
    "pre_prepare_mutation_detection": "complete-native-fact-reparse-on-held-descriptor",
    "post_prepare_source_changes": "do-not-affect-prepared-snapshot",
    "backend_input": "retained-host-memory-only",
    "path_reopen_allowed": False,
    "limit_field": "max_compressed_bytes",
    "zero_limit_allowed": False,
    "file_larger_than_limit": "compressed-file-too-large",
    "retained_bytes_accounting": "exact-prepared-snapshot-length",
}
EXPECTED_EXECUTION = {
    "prepare_requires_current_context": True,
    "enqueue_requires_current_context": True,
    "query_requires_current_context": True,
    "wait_requires_current_context": True,
    "query_not_ready": "success-complete-false",
    "query_error": "error-owner-retained",
    "wait_async_failure": "error-owner-retained",
    "close_after_async_failure": "report-once-exact-handle-retryable-then-clean",
    "close_activates_stored_context": True,
    "close_restores_caller_context": True,
    "restore_failure": "abort",
    "preflight_failure": "null-execution-unchanged-destination",
    "partial_submission_failure": "drain-and-clean-before-error-or-abort",
    "close_failure": "exact-handle-retryable",
    "legacy_release_failure": "abort",
}
EXPECTED_SELECTION = {
    "resolution_parameter": "discard_levels",
    "full_resolution_value": 0,
    "reference_grid_fields": "Xsiz-Ysiz-XOsiz-YOsiz",
    "reduced_bounds_rule": "ceil-coordinate-divide-by-2^discard",
    "dimension_rule": "reduced-limit-minus-reduced-origin",
    "window_coordinates": "selected-resolution-local-half-open-pixels",
    "full_window_sentinel": "has_window-zero",
    "resolution_count_authority": "prepared-snapshot-native-codestream-parser",
    "nonuniform_tile_or_component_levels": "reject",
}
EXPECTED_OUTPUT = {
    "residency": "cuda-device",
    "layout": "pitched-bip-or-bsq",
    "component_order": "one-based-selection-or-native-order",
    "conversion": "layout-and-band-selection",
    "dtype_rule": "precision-1-8-to-uint8-precision-9-16-to-uint16",
    "components": "nonzero-source-bounds-and-representable-selection",
    "component_stride": "sample-bytes-bip-or-at-least-plane-span-bsq",
    "pixel_stride": "selected-components-times-sample-bytes-bip-or-sample-bytes-bsq",
    "row_stride": "at-least-row-payload",
    "capacity": "caller-declared-addressed-extent",
}
EXPECTED_SCRATCH = {
    "caller_output_excluded": True,
    "compressed_host_bytes_known": True,
    "device_states": ["unknown", "explicit-capacity"],
    "pinned_host_states": ["unknown", "explicit-capacity"],
    "unknown_means_zero": False,
    "explicit_capacity_zero_allowed": False,
    "explicit_capacity_enforcement": "backend-callback-or-reject-before-prepare",
    "unknown_blocks_automatic_policy": True,
    "pool_reserved_bytes_reported_separately": True,
}
EXPECTED_SCALAR_MIGRATION = {
    "existing_function": "cugeo_raster_jpeg2000_source_read_device_v1",
    "status": "retained-compatibility-path",
    "execution_type": "cugeo_raster_nvimagecodec_decode",
    "implicit_backend_change_allowed": False,
    "new_resolution_or_backend_controls": False,
    "deprecation_before_jp4": False,
}
EXPECTED_POLICIES = {"nvimagecodec": 1, "direct-nvjpeg2000": 2}
EXPECTED_REJECTIONS = {
    "none": 0, "backend-unavailable": 1, "resolution-unsupported": 10,
    "window-out-of-bounds": 11, "destination-mismatch": 12,
    "layout-unsupported": 13, "compressed-file-too-large": 14,
    "scratch-bound-unavailable": 15, "backend-rejected": 16,
}


def triples(rows: list[tuple[str, str, str]]) -> dict[str, tuple[str, str]]:
    return {name: (kind, phase) for name, kind, phase in rows}


EXPECTED_RECEIPTS = triples([
    ("schema_version", "u32", "prepare"),
    ("parser", "enum:native-jpeg2000", "prepare"),
    ("container", "enum:jp2|j2k", "prepare"),
    ("metadata_authority", "enum:gmljp2|geojp2|none", "prepare"),
    ("codec", "enum:jpeg2000", "prepare"),
    ("backend_policy", "enum:jpeg2000-backend-policy", "prepare"),
    ("first_rejection", "enum:jpeg2000-rejection-reason", "prepare"),
    ("fallback", "bool", "prepare"),
    ("context", "uintptr", "prepare"), ("stream", "uintptr", "prepare"),
    ("source_x_origin", "u64", "prepare"), ("source_y_origin", "u64", "prepare"),
    ("source_x_limit", "u64", "prepare"), ("source_y_limit", "u64", "prepare"),
    ("source_width", "u64", "prepare"), ("source_height", "u64", "prepare"),
    ("source_components", "u32", "prepare"), ("source_precision", "u32", "prepare"),
    ("source_dtype", "enum:uint8|uint16", "prepare"),
    ("resolution_levels", "u32", "prepare"),
    ("requested_device_scratch_kind", "enum:unknown|explicit-capacity", "prepare"),
    ("requested_device_scratch_capacity_bytes", "optional-u64", "prepare"),
    ("requested_pinned_scratch_kind", "enum:unknown|explicit-capacity", "prepare"),
    ("requested_pinned_scratch_capacity_bytes", "optional-u64", "prepare"),
    ("source_file_bytes", "u64", "prepare"),
    ("storage_read_bytes", "known-u64", "prepare"),
    ("retained_compressed_bytes", "u64", "prepare"),
    ("compressed_host_allocation_calls", "u64", "prepare"),
    ("cugeo_raster_retained_host_bytes", "u64", "prepare"),
    ("preparation_duration_ns", "u64", "prepare"),
    ("discard_levels", "u32", "enqueue"),
    ("resolution_bounds", "u64-quad", "enqueue"),
    ("resolution_dimensions", "u64-pair", "enqueue"),
    ("source_window", "u64-quad", "enqueue"),
    ("output_residency", "enum:cuda-device", "enqueue"),
    ("output_layout", "enum:bip|bsq", "enqueue"),
    ("logical_output_bytes", "u64", "enqueue"),
    ("addressed_output_bytes", "u64", "enqueue"),
    ("caller_output_capacity_bytes", "u64", "enqueue"),
    ("cugeo_raster_output_allocation_calls", "u64", "enqueue"),
    ("intermediate_bytes", "u64", "enqueue"),
    ("band_map_upload_bytes", "u64", "enqueue"),
    ("host_submission", "duration", "enqueue"),
    ("device_scratch", "memory-measurement", "completion"),
    ("device_scratch_allocation_calls", "u64", "completion"),
    ("pinned_host_scratch", "memory-measurement", "completion"),
    ("pinned_scratch_allocation_calls", "u64", "completion"),
    ("foreign_device_memory", "memory-measurement", "completion"),
    ("foreign_pinned_memory", "memory-measurement", "completion"),
    ("compressed_h2d_bytes", "known-u64", "completion"),
    ("d2h_bytes", "known-u64", "completion"),
    ("d2d_bytes", "known-u64", "completion"),
    ("conversion_bytes", "u64", "completion"),
    ("host_controller_wait", "known-duration", "completion"),
    ("device_completion", "enum:pending|complete|failed", "completion"),
    ("raw_processing_status", "optional-u32", "completion"),
])


def negative_rows(rows: list[tuple[str, str, str, bool]]) -> dict[str, tuple[str, str, bool]]:
    return {name: (phase, reason, unchanged) for name, phase, reason, unchanged in rows}


EXPECTED_NEGATIVES = negative_rows([
    ("null-context", "prepare-preflight", "invalid-argument", True),
    ("default-stream", "prepare-preflight", "invalid-argument", True),
    ("context-mismatch-prepare", "prepare-preflight", "context-mismatch", True),
    ("zero-compressed-capacity", "prepare-preflight", "invalid-argument", True),
    ("compressed-file-over-capacity", "prepare-preflight", "compressed-file-too-large", True),
    ("backend-unavailable", "prepare-preflight", "backend-unavailable", True),
    ("snapshot-empty-or-truncated", "prepare-preflight", "io-error", True),
    ("snapshot-malformed-jp2-box", "prepare-preflight", "io-error", True),
    ("snapshot-corrupt-codestream-header", "prepare-preflight", "io-error", True),
    ("source-open-signed-components", "source-open", "unsupported-source", True),
    ("source-open-subsampled-components", "source-open", "unsupported-source", True),
    ("source-open-mixed-component-dimensions", "source-open", "unsupported-source", True),
    ("source-open-mixed-component-precision", "source-open", "unsupported-source", True),
    ("source-open-nonuniform-resolution-levels", "source-open", "unsupported-source", True),
    ("requested-scratch-bound-unavailable", "prepare-preflight", "scratch-bound-unavailable", True),
    ("partial-prepare-failure", "prepare-cleanup", "backend-rejected", True),
    ("resolution-out-of-range", "enqueue-preflight", "resolution-unsupported", True),
    ("reduced-resolution-roi-unsupported", "enqueue-preflight", "resolution-unsupported", True),
    ("window-outside-selected-resolution", "enqueue-preflight", "window-out-of-bounds", True),
    ("destination-shape-or-dtype-mismatch", "enqueue-preflight", "destination-mismatch", True),
    ("unsupported-destination-layout", "enqueue-preflight", "layout-unsupported", True),
    ("destination-one-byte-short", "enqueue-preflight", "destination-mismatch", True),
    ("prepared-busy", "enqueue-preflight", "busy", True),
    ("shared-native-busy", "enqueue-preflight", "would-block", True),
    ("context-mismatch-enqueue", "enqueue-preflight", "context-mismatch", True),
    ("execution-scratch-capacity", "enqueue-cleanup", "resource-limit", False),
    ("partial-submit-failure", "enqueue-cleanup", "backend-rejected", False),
    ("query-not-ready", "query", "incomplete-nonerror", False),
    ("query-error", "query", "async-query-error", False),
    ("context-mismatch-query", "query", "context-mismatch", False),
    ("injected-async-failure-wait", "wait", "async-device-error", False),
    ("context-mismatch-wait", "wait", "context-mismatch", False),
    ("close-before-wait", "close", "drain-owned-chain", False),
    ("injected-async-failure-close", "close", "async-error-retryable-cleanup", False),
    ("close-cleanup-failure", "close", "retryable", False),
    ("caller-context-restoration-failure", "close", "abort", False),
])


ABI_RECORD_NAMES = {
    "cugeo_raster_jpeg2000_prepare_options_v1",
    "cugeo_raster_jpeg2000_selection_v1",
    "cugeo_raster_jpeg2000_prepare_receipt_v1",
    "cugeo_raster_jpeg2000_execution_receipt_v1",
}
EXPECTED_ABI_FUNCTIONS = {
    "cugeo_raster_jpeg2000_prepare_device_v1": "cugeo_raster_error_code cugeo_raster_jpeg2000_prepare_device_v1(const cugeo_raster_jpeg2000_source *source, const cugeo_raster_jpeg2000_prepare_options_v1 *options, const cugeo_raster_memory_resource *device_resource, const cugeo_raster_memory_resource *pinned_resource, cugeo_raster_jpeg2000_prepared **output, cugeo_raster_jpeg2000_prepare_receipt_v1 *receipt, cugeo_raster_error *error);",
    "cugeo_raster_jpeg2000_prepared_receipt_v1": "cugeo_raster_error_code cugeo_raster_jpeg2000_prepared_receipt_v1(const cugeo_raster_jpeg2000_prepared *prepared, cugeo_raster_jpeg2000_prepare_receipt_v1 *receipt, cugeo_raster_error *error);",
    "cugeo_raster_jpeg2000_prepared_enqueue_v1": "cugeo_raster_error_code cugeo_raster_jpeg2000_prepared_enqueue_v1(cugeo_raster_jpeg2000_prepared *prepared, uintptr_t stream, const cugeo_raster_jpeg2000_selection_v1 *selection, const cugeo_raster_raster *destination, cugeo_raster_jpeg2000_execution **output, cugeo_raster_jpeg2000_batch_availability **availability, cugeo_raster_jpeg2000_execution_receipt_v1 *receipt, cugeo_raster_error *error);",
    "cugeo_raster_jpeg2000_prepared_close_v1": "cugeo_raster_error_code cugeo_raster_jpeg2000_prepared_close_v1(cugeo_raster_jpeg2000_prepared **prepared, cugeo_raster_error *error);",
    "cugeo_raster_jpeg2000_prepared_release": "void cugeo_raster_jpeg2000_prepared_release(cugeo_raster_jpeg2000_prepared *prepared);",
    "cugeo_raster_jpeg2000_execution_query_v1": "cugeo_raster_error_code cugeo_raster_jpeg2000_execution_query_v1(cugeo_raster_jpeg2000_execution *execution, int *complete, cugeo_raster_error *error);",
    "cugeo_raster_jpeg2000_execution_wait_v1": "cugeo_raster_error_code cugeo_raster_jpeg2000_execution_wait_v1(cugeo_raster_jpeg2000_execution *execution, cugeo_raster_error *error);",
    "cugeo_raster_jpeg2000_execution_get_receipt_v1": "cugeo_raster_error_code cugeo_raster_jpeg2000_execution_get_receipt_v1(const cugeo_raster_jpeg2000_execution *execution, cugeo_raster_jpeg2000_execution_receipt_v1 *receipt, cugeo_raster_error *error);",
    "cugeo_raster_jpeg2000_execution_close_v1": "cugeo_raster_error_code cugeo_raster_jpeg2000_execution_close_v1(cugeo_raster_jpeg2000_execution **execution, cugeo_raster_error *error);",
    "cugeo_raster_jpeg2000_execution_release": "void cugeo_raster_jpeg2000_execution_release(cugeo_raster_jpeg2000_execution *execution);",
}
EXPECTED_ABI_ENUMS = {
    "cugeo_raster_jpeg2000_backend_policy_v1": (
        "new-v1",
        [
            ("CUGEO_RASTER_JPEG2000_BACKEND_NVIMAGECODEC", 1),
            ("CUGEO_RASTER_JPEG2000_BACKEND_DIRECT_NVJPEG2000", 2),
        ],
    ),
    "cugeo_raster_jpeg2000_rejection_reason_v1": (
        "new-v1",
        [
            ("CUGEO_RASTER_JPEG2000_REJECTION_NONE", 0),
            ("CUGEO_RASTER_JPEG2000_REJECTION_BACKEND_UNAVAILABLE", 1),
            ("CUGEO_RASTER_JPEG2000_REJECTION_RESOLUTION_UNSUPPORTED", 10),
            ("CUGEO_RASTER_JPEG2000_REJECTION_WINDOW_OUT_OF_BOUNDS", 11),
            ("CUGEO_RASTER_JPEG2000_REJECTION_DESTINATION_MISMATCH", 12),
            ("CUGEO_RASTER_JPEG2000_REJECTION_LAYOUT_UNSUPPORTED", 13),
            ("CUGEO_RASTER_JPEG2000_REJECTION_COMPRESSED_FILE_TOO_LARGE", 14),
            ("CUGEO_RASTER_JPEG2000_REJECTION_SCRATCH_BOUND_UNAVAILABLE", 15),
            ("CUGEO_RASTER_JPEG2000_REJECTION_BACKEND_REJECTED", 16),
        ],
    ),
    "cugeo_raster_jpeg2000_scratch_kind_v1": (
        "new-v1",
        [
            ("CUGEO_RASTER_JPEG2000_SCRATCH_UNKNOWN", 0),
            ("CUGEO_RASTER_JPEG2000_SCRATCH_EXPLICIT_CAPACITY", 1),
        ],
    ),
    "cugeo_raster_jpeg2000_parser_v1": (
        "new-v1",
        [("CUGEO_RASTER_JPEG2000_PARSER_NATIVE", 1)],
    ),
    "cugeo_raster_jpeg2000_device_completion_v1": (
        "new-v1",
        [
            ("CUGEO_RASTER_JPEG2000_DEVICE_PENDING", 0),
            ("CUGEO_RASTER_JPEG2000_DEVICE_COMPLETE", 1),
            ("CUGEO_RASTER_JPEG2000_DEVICE_FAILED", 2),
        ],
    ),
    "cugeo_raster_jpeg2000_container_kind": (
        "existing-header-exact",
        [
            ("CUGEO_RASTER_JPEG2000_CONTAINER_JP2", 1),
            ("CUGEO_RASTER_JPEG2000_CONTAINER_J2K", 2),
        ],
    ),
    "cugeo_raster_jpeg2000_metadata_authority": (
        "existing-header-exact",
        [
            ("CUGEO_RASTER_JPEG2000_METADATA_NONE", 0),
            ("CUGEO_RASTER_JPEG2000_METADATA_GEOJP2", 1),
            ("CUGEO_RASTER_JPEG2000_METADATA_GMLJP2", 2),
        ],
    ),
    "cugeo_raster_jpeg2000_codec": (
        "existing-header-exact",
        [("CUGEO_RASTER_JPEG2000_CODEC_JPEG2000", 1)],
    ),
    "cugeo_raster_dtype": (
        "existing-header-exact",
        [
            ("CUGEO_RASTER_UINT8", 1),
            ("CUGEO_RASTER_UINT16", 2),
            ("CUGEO_RASTER_FLOAT32", 3),
            ("CUGEO_RASTER_FLOAT64", 4),
        ],
    ),
}
EXPECTED_KNOWN_FLAGS_POLICY = {
    "set_bit": "corresponding-field-value-is-known",
    "clear_bit": "stored-zero-is-placeholder-not-measurement",
    "unassigned_bits": "must-be-zero",
}
EXPECTED_KNOWN_FLAGS = {
    "cugeo_raster_jpeg2000_prepare_receipt_v1": [
        ("requested_device_scratch_capacity_bytes", 0, 1),
        ("requested_pinned_scratch_capacity_bytes", 1, 2),
        ("storage_read_bytes", 2, 4),
    ],
    "cugeo_raster_jpeg2000_execution_receipt_v1": [
        ("device_scratch_capacity_bytes", 0, 1),
        ("device_scratch_high_water_bytes", 1, 2),
        ("pinned_scratch_capacity_bytes", 2, 4),
        ("pinned_scratch_high_water_bytes", 3, 8),
        ("foreign_device_capacity_bytes", 4, 16),
        ("foreign_device_high_water_bytes", 5, 32),
        ("foreign_pinned_capacity_bytes", 6, 64),
        ("foreign_pinned_high_water_bytes", 7, 128),
        ("compressed_h2d_bytes", 8, 256),
        ("d2h_bytes", 9, 512),
        ("d2d_bytes", 10, 1024),
        ("host_controller_wait_ns", 11, 2048),
        ("raw_processing_status", 12, 4096),
    ],
}


def named_values(records: list[Any], name: str) -> dict[str, int]:
    indexed = unique_records(records, "name", name)
    result: dict[str, int] = {}
    for key, record in indexed.items():
        require(set(record) == {"name", "value"}, f"{name} {key!r} has unexpected fields")
        value = record["value"]
        require(isinstance(value, int) and not isinstance(value, bool), f"{name} {key!r} value must be an integer")
        result[key] = value
    require(len(set(result.values())) == len(result), f"{name} numeric values must be unique")
    return result


def validate_schema_envelope(contract: dict[str, Any], schema: dict[str, Any]) -> None:
    exact(schema.get("$schema"), "https://json-schema.org/draft/2020-12/schema", "schema dialect")
    assert_closed_schema(schema)
    required = schema["required"]
    exact(set(contract), set(required), "contract top-level keys")
    exact(set(schema["properties"]), set(required), "schema root properties")
    exact(contract["schema_version"], 1, "schema_version")
    exact(contract["contract_id"], "cugeo.raster.jpeg2000-prepared-v1", "contract_id")
    exact(contract["status"], "direct-nvjpeg2000-product-path", "contract status")


def validate_lifecycle(contract: dict[str, Any]) -> None:
    exact(contract["ownership"], EXPECTED_OWNERSHIP, "ownership")
    exact(contract["source_bytes"], EXPECTED_SOURCE_BYTES, "source_bytes")
    backend = object_value(contract["backend_policy"], "backend_policy")
    exact(set(backend), {"automatic_available", "fallback_allowed", "values", "first_rejection_required"}, "backend_policy fields")
    exact(backend["automatic_available"], False, "automatic policy")
    exact(backend["fallback_allowed"], False, "fallback policy")
    exact(backend["first_rejection_required"], True, "first rejection policy")
    exact(named_values(backend["values"], "backend policy"), EXPECTED_POLICIES, "backend policy values")
    exact(contract["execution"], EXPECTED_EXECUTION, "execution")
    exact(contract["selection"], EXPECTED_SELECTION, "selection")
    exact(contract["output"], EXPECTED_OUTPUT, "output")
    exact(contract["scratch"], EXPECTED_SCRATCH, "scratch")
    exact(contract["scalar_migration"], EXPECTED_SCALAR_MIGRATION, "scalar_migration")


def validate_receipts_and_negatives(contract: dict[str, Any]) -> None:
    exact(named_values(contract["rejection_reasons"], "rejection reason"), EXPECTED_REJECTIONS, "rejection values")
    fields = unique_records(contract["receipt_fields"], "name", "receipt field")
    actual_fields: dict[str, tuple[str, str]] = {}
    for name, field in fields.items():
        exact(set(field), {"name", "type", "phase"}, f"receipt field {name} keys")
        actual_fields[name] = (field["type"], field["phase"])
    exact(actual_fields, EXPECTED_RECEIPTS, "receipt type/phase map")

    negatives = unique_records(contract["negative_matrix"], "id", "negative case")
    actual_negatives: dict[str, tuple[str, str, bool]] = {}
    for name, case in negatives.items():
        exact(set(case), {"id", "phase", "reason", "destination_unchanged"}, f"negative case {name} keys")
        actual_negatives[name] = (case["phase"], case["reason"], case["destination_unchanged"])
    exact(actual_negatives, EXPECTED_NEGATIVES, "negative phase/reason/mutation map")


def validate_abi(contract: dict[str, Any]) -> None:
    abi = object_value(contract["abi_design"], "abi_design")
    exact(set(abi), {"compatibility", "integer_width_policy", "new_handles", "enums", "known_flags_policy", "known_flags", "records", "functions", "feature_absent_behavior", "implementation_gate"}, "ABI design keys")
    exact(abi["compatibility"], "abi-v1-exact-record-size", "ABI compatibility")
    exact(abi["integer_width_policy"], "fixed-width-with-size_t-band-index-count", "ABI width policy")
    exact(abi["new_handles"], ["cugeo_raster_jpeg2000_prepared", "cugeo_raster_jpeg2000_execution"], "ABI handles")
    exact(abi["feature_absent_behavior"], "symbols-present-return-unsupported", "feature-absent ABI")
    exact(abi["implementation_gate"], "product-plan-direct-nvjpeg2000", "ABI implementation gate")

    enums = unique_records(abi["enums"], "name", "ABI enum")
    actual_enums: dict[str, tuple[str, list[tuple[str, int]]]] = {}
    for name, enum in enums.items():
        exact(set(enum), {"name", "source", "values"}, f"ABI enum {name} keys")
        values = list_value(enum["values"], f"ABI enum {name}.values")
        indexed = unique_records(values, "name", f"ABI enum {name} value")
        ordered: list[tuple[str, int]] = []
        for raw in values:
            value = object_value(raw, f"ABI enum {name} value")
            exact(set(value), {"name", "value"}, f"ABI enum {name}.{value['name']} keys")
            require(isinstance(value["value"], int) and not isinstance(value["value"], bool), f"ABI enum {name}.{value['name']} must be an integer")
            ordered.append((value["name"], value["value"]))
        require(len(indexed) == len(ordered), f"ABI enum {name} values must be unique")
        require(len({value for _, value in ordered}) == len(ordered), f"ABI enum {name} numeric values must be unique")
        actual_enums[name] = (enum["source"], ordered)
    exact(actual_enums, EXPECTED_ABI_ENUMS, "ABI enum numeric tables")

    exact(abi["known_flags_policy"], EXPECTED_KNOWN_FLAGS_POLICY, "known_flags policy")
    flag_tables = unique_records(abi["known_flags"], "record", "known_flags table")
    actual_flags: dict[str, list[tuple[str, int, int]]] = {}
    for record_name, table in flag_tables.items():
        exact(set(table), {"record", "fields"}, f"known_flags table {record_name} keys")
        fields = list_value(table["fields"], f"known_flags table {record_name}.fields")
        seen: set[str] = set()
        assignments: list[tuple[str, int, int]] = []
        for index, raw in enumerate(fields):
            field = object_value(raw, f"known_flags table {record_name}.fields[{index}]")
            exact(set(field), {"name", "bit", "mask"}, f"known flag {record_name}[{index}] keys")
            require(field["name"] not in seen, f"duplicate known flag {record_name}.{field['name']}")
            seen.add(field["name"])
            require(field["mask"] == 1 << field["bit"], f"known flag {record_name}.{field['name']} mask does not match bit")
            assignments.append((field["name"], field["bit"], field["mask"]))
        actual_flags[record_name] = assignments
    exact(actual_flags, EXPECTED_KNOWN_FLAGS, "known_flags bit assignments")

    records = unique_records(abi["records"], "name", "ABI record")
    actual_records: dict[str, list[tuple[str, str]]] = {}
    for name, record in records.items():
        exact(set(record), {"name", "fields"}, f"ABI record {name} keys")
        fields = list_value(record["fields"], f"ABI record {name}.fields")
        seen: set[str] = set()
        layout: list[tuple[str, str]] = []
        for index, raw in enumerate(fields):
            field = object_value(raw, f"ABI record {name}.fields[{index}]")
            exact(set(field), {"name", "type"}, f"ABI field {name}[{index}] keys")
            require(field["name"] not in seen, f"duplicate ABI field {name}.{field['name']}")
            seen.add(field["name"])
            layout.append((field["name"], field["type"]))
        actual_records[name] = layout
    exact(set(actual_records), ABI_RECORD_NAMES, "ABI record inventory")
    native = dict(typed_records(clean_header(HEADER_PATH)))
    for name, fields in actual_records.items():
        exact(fields, native.get(name), f"ordered header fields for {name}")
    pointer_counts = {
        (record, field) for record, fields in actual_records.items()
        for field, kind in fields if kind == "size_t"
    }
    exact(pointer_counts, {("cugeo_raster_jpeg2000_prepare_options_v1", "band_index_count")},
          "ABI size_t pointer-count exception")

    functions = unique_records(abi["functions"], "name", "ABI function")
    actual_functions: dict[str, str] = {}
    for name, function in functions.items():
        exact(set(function), {"name", "signature"}, f"ABI function {name} keys")
        actual_functions[name] = function["signature"]
    exact(actual_functions, EXPECTED_ABI_FUNCTIONS, "ABI function signatures")


RUST_BACKENDS = {"NvImageCodec": 1, "DirectNvJpeg2000": 2}
RUST_REJECTIONS = {
    "None": 0, "BackendUnavailable": 1, "ResolutionUnsupported": 10,
    "WindowOutOfBounds": 11, "DestinationMismatch": 12, "LayoutUnsupported": 13,
    "CompressedFileTooLarge": 14, "ScratchBoundUnavailable": 15, "BackendRejected": 16,
}


def rust_enum(source: str, name: str) -> dict[str, int]:
    match = re.search(rf"pub enum {re.escape(name)}\s*\{{(?P<body>.*?)\n\}}", source, re.DOTALL)
    require(match is not None, f"missing Rust enum {name}")
    result = {key: int(value) for key, value in re.findall(r"^\s*([A-Za-z][A-Za-z0-9_]*)\s*=\s*([0-9]+),", match.group("body"), re.MULTILINE)}
    require(result, f"Rust enum {name} has no explicit numeric values")
    return result


def c_enum(source: str, name: str) -> list[tuple[str, int]]:
    match = re.search(
        rf"typedef enum {re.escape(name)}\s*\{{(?P<body>.*?)\}}\s*{re.escape(name)};",
        source,
        re.DOTALL,
    )
    require(match is not None, f"missing C enum {name}")
    result = [
        (symbol, int(value))
        for symbol, value in re.findall(
            r"^\s*(CUGEO_RASTER_[A-Z0-9_]+)\s*=\s*([0-9]+),?",
            match.group("body"),
            re.MULTILINE,
        )
    ]
    require(result, f"C enum {name} has no explicit numeric values")
    return result


def validate_source_alignment(contract: dict[str, Any]) -> None:
    rust = RUST_PATH.read_text(encoding="utf-8")
    require("pub const JPEG2000_PREPARED_CONTRACT_VERSION: u32 = 1;" in rust, "Rust contract version drifted")
    exact(rust_enum(rust, "Jpeg2000BackendPolicy"), RUST_BACKENDS, "Rust backend enum")
    exact(rust_enum(rust, "Jpeg2000RejectionReason"), RUST_REJECTIONS, "Rust rejection enum")
    require("pub struct Jpeg2000ReferenceGrid" in rust, "Rust reference-grid facts missing")
    require("pub struct Jpeg2000ResolutionBounds" in rust, "Rust reduced reference-grid facts missing")
    require("reduce_reference_coordinate(self.reference_grid.x_origin" in rust, "Rust origin reduction missing")
    require("pointer_free_rejections_cannot_mutate_destination_storage" in rust, "Rust sentinel mutation test missing")

    library = LIB_PATH.read_text(encoding="utf-8")
    for name in (
        "Jpeg2000BackendPolicy", "Jpeg2000DestinationSpec", "Jpeg2000ImageSpec",
        "Jpeg2000PrepareOptions", "Jpeg2000PreparedReadSpec", "Jpeg2000ReferenceGrid",
        "Jpeg2000RejectionReason", "Jpeg2000ResolutionBounds", "Jpeg2000ScratchLimit",
        "Jpeg2000Selection", "JPEG2000_PREPARED_CONTRACT_VERSION",
    ):
        require(name in library, f"Rust root does not export {name}")

    header = HEADER_PATH.read_text(encoding="utf-8")
    require("cugeo_raster_jpeg2000_source_read_device_v1" in header, "scalar compatibility symbol disappeared")
    for name, (source, values) in EXPECTED_ABI_ENUMS.items():
        if source == "existing-header-exact":
            exact(c_enum(header, name), values, f"existing header enum {name}")
    for function in contract["abi_design"]["functions"]:
        require(function["name"] in header, f"{function['name']} is missing from the selected direct product ABI")


def expect_contract_mutation_rejected(contract: dict[str, Any], mutate: Any, validate: Any, name: str) -> None:
    candidate = copy.deepcopy(contract)
    mutate(candidate)
    try:
        validate(candidate)
    except ContractError:
        return
    raise ContractError(f"checker accepted forbidden mutation: {name}")


def validate_mutation_guards(contract: dict[str, Any]) -> None:
    """Prove exact-map checks reject representative nested contract drift."""

    expect_contract_mutation_rejected(
        contract,
        lambda value: value["ownership"].__setitem__("preparation_slot_reservation", True),
        validate_lifecycle,
        "preparation reserved a shared Slot",
    )
    expect_contract_mutation_rejected(
        contract,
        lambda value: value["abi_design"]["records"][0]["fields"].pop(),
        validate_abi,
        "stale scalar and nested affine preparation layout",
    )
    expect_contract_mutation_rejected(
        contract,
        lambda value: value["source_bytes"].__setitem__("stable_file", True),
        validate_lifecycle,
        "extra source lifecycle key",
    )
    expect_contract_mutation_rejected(
        contract,
        lambda value: value["receipt_fields"][14].__setitem__("type", "u32"),
        validate_receipts_and_negatives,
        "receipt type",
    )
    expect_contract_mutation_rejected(
        contract,
        lambda value: value["negative_matrix"][24].__setitem__("reason", "async-query-error"),
        validate_receipts_and_negatives,
        "negative phase/reason tuple",
    )
    expect_contract_mutation_rejected(
        contract,
        lambda value: value["abi_design"]["records"][0]["fields"].reverse(),
        validate_abi,
        "ABI field order",
    )
    expect_contract_mutation_rejected(
        contract,
        lambda value: value["abi_design"]["functions"][0].__setitem__("signature", "void bad(void);"),
        validate_abi,
        "ABI function signature",
    )
    expect_contract_mutation_rejected(
        contract,
        lambda value: value["abi_design"]["enums"][2]["values"][0].__setitem__("value", 9),
        validate_abi,
        "ABI enum numeric value",
    )
    expect_contract_mutation_rejected(
        contract,
        lambda value: value["abi_design"]["known_flags"][1]["fields"][8].__setitem__("bit", 13),
        validate_abi,
        "known_flags bit assignment",
    )


def main() -> int:
    try:
        contract = object_value(json.loads(CONTRACT_PATH.read_text(encoding="utf-8")), "contract")
        schema = object_value(json.loads(SCHEMA_PATH.read_text(encoding="utf-8")), "schema")
        validate_schema_envelope(contract, schema)
        validate_lifecycle(contract)
        validate_receipts_and_negatives(contract)
        validate_abi(contract)
        validate_source_alignment(contract)
        validate_mutation_guards(contract)
    except (ContractError, json.JSONDecodeError, OSError) as error:
        print(f"prepared JPEG2000 contract error: {error}", file=sys.stderr)
        return 1
    print(
        "Prepared JPEG2000 contract passed: authoritative immutable snapshot, reference-grid ROI, "
        "typed receipts, rejection cases, header ABI records, enums, known flags and scalar compatibility"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
