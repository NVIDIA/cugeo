# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generated CUDA artifact manifests under artifacts/cuda.

A manifest records each source's SHA-256, a combined digest over the sources
in order, the entry points and the CUDA build contract.
"""

from __future__ import annotations

import hashlib
import json
import pathlib

from ..build.contract import load as load_cuda_build_contract
from ..paths import ROOT
from .layouts import cuda_argument_layout_outputs
from .utm_coefficients import outputs as utm_coefficient_outputs

CUDA_BUILD_CONTRACT_PATH = ROOT / "config/cuda-build-contract.json"
_CUDA_BUILD_CONTRACT_SOURCE = load_cuda_build_contract()
RUNTIME_HEADER = ROOT / "kernels/cuda/common/runtime.cuh"
EXECUTION_RELEASE_HEADER = ROOT / "kernels/cuda/common/execution_release.hpp"
LAUNCH_SAFETY_HEADER = ROOT / "kernels/cuda/common/launch_safety.cuh"
ARGUMENT_LAYOUT_HEADER = ROOT / "kernels/cuda/generated/cuda_argument_layouts.cuh"
ARGUMENT_LAYOUT_REGISTRY = ROOT / "registry/cuda_argument_layouts.json"
TELEMETRY_HEADER = ROOT / "kernels/cuda/common/qualification_telemetry.cuh"
PUBLIC_HEADER = ROOT / "include/cugeo/proj/proj.h"
HELMERT_HEADER = ROOT / "include/cugeo/proj/helmert.h"
GEOCENTRIC_HEADER = ROOT / "include/cugeo/proj/geocentric.h"
FRAME_HEADER = ROOT / "include/cugeo/proj/frame.h"
ABI_VALIDATION_HEADER = ROOT / "kernels/cuda/common/abi_validation.cuh"
NATIVE_STATUS_HEADER = ROOT / "kernels/cuda/common/native_status.cuh"
DEVICE_MEMORY_HEADER = ROOT / "kernels/cuda/resources/device_memory.cuh"
HELMERT_SOURCE = ROOT / "kernels/cuda/operations/helmert.cu"
GEOCENTRIC_SOURCE = ROOT / "kernels/cuda/operations/geocentric.cu"


def cuda_build_contract() -> dict:
    compiler = _CUDA_BUILD_CONTRACT_SOURCE["compiler"]
    architectures = _CUDA_BUILD_CONTRACT_SOURCE["architectures"]
    return {
        "compiler": {
            "name": compiler["name"],
            "executable": {
                "default": compiler["fallback"],
                "environment_override": compiler["environment_override"],
            },
            "options": list(compiler["flags"]),
        },
        "target_architectures": {
            "default_sass": list(architectures["default_sass"]),
            "default_ptx": list(architectures["default_ptx"]),
            "environment_override": architectures["environment_override"],
            "ptx_policy": architectures["ptx_policy"],
            "minimum_toolkit_versions": dict(
                architectures["minimum_toolkit_versions"]
            ),
            "unsupported_default_policy": architectures[
                "unsupported_default_policy"
            ],
        },
    }


def source_bytes(path: pathlib.Path) -> bytes:
    generated = {**cuda_argument_layout_outputs(), **utm_coefficient_outputs()}
    return generated[path].encode() if path in generated else path.read_bytes()


def digest(path: pathlib.Path) -> str:
    return hashlib.sha256(source_bytes(path)).hexdigest()


def family_headers(source: pathlib.Path) -> list[pathlib.Path]:
    """The private headers in the directory named after a CUDA source's stem."""
    return sorted((source.parent / source.stem).glob("*.cuh"))


def combined_digest(paths: list[pathlib.Path]) -> str:
    value = hashlib.sha256()
    for path in paths:
        value.update(path.relative_to(ROOT).as_posix().encode())
        value.update(b"\0")
        value.update(source_bytes(path))
        value.update(b"\0")
    return value.hexdigest()


def _argument_layout_version() -> int:
    version = json.loads(ARGUMENT_LAYOUT_REGISTRY.read_text())[
        "argument_layout_version"
    ]
    if version != _CUDA_BUILD_CONTRACT_SOURCE["argument_layout"]["version"]:
        raise ValueError("CUDA build contract and argument layout versions differ")
    return version


def _registry_rust_sources() -> list[pathlib.Path]:
    return sorted((ROOT / "src/registry").rglob("*.rs"))


def _helmert_inputs() -> list[pathlib.Path]:
    return [
        HELMERT_SOURCE,
        ROOT / "kernels/cuda/operations/helmert_plan.cu",
        ROOT / "kernels/cuda/operations/helmert_plan.cuh",
        *family_headers(HELMERT_SOURCE),
    ]


def utm_manifest() -> dict:
    cuda_sources = [
        ROOT / "kernels/cuda/utm.cu",
        ROOT / "include/cugeo/proj/convergence.h",
        ROOT / "src/convergence.rs",
        ROOT / "src/math.rs",
        ROOT / "src/cuda_arguments/utm_coefficients.rs",
        ROOT / "registry/operations.json",
        ROOT / "src/ffi/convergence.rs",
        ROOT / "src/ffi/common.rs",
        ROOT / "src/ffi/descriptors.rs",
        ROOT / "include/cugeo/proj/experimental/device/detail/utm_row.cuh",
        ROOT / "include/cugeo/proj/experimental/device/detail/utm_coefficients.cuh",
        ROOT / "include/cugeo/proj/experimental/device/detail/utm_trigonometry.cuh",
        ROOT / "include/cugeo/proj/experimental/device/detail/utm_trigonometry_table.cuh",
        ROOT / "include/cugeo/proj/experimental/device/detail/route_row.cuh",
        ROOT / "include/cugeo/proj/device_route_experimental.h",
        CUDA_BUILD_CONTRACT_PATH,
        RUNTIME_HEADER,
        ABI_VALIDATION_HEADER,
        NATIVE_STATUS_HEADER,
        DEVICE_MEMORY_HEADER,
        LAUNCH_SAFETY_HEADER,
        ARGUMENT_LAYOUT_HEADER,
        ARGUMENT_LAYOUT_REGISTRY,
        ROOT / "kernels/cuda/arrow.cu",
    ]
    manifest = {
        "schema_version": 1,
        "artifact_id": "cuda-c-poder-engsager6-v2",
        "sources": [
            {"path": str(path.relative_to(ROOT)), "sha256": digest(path)}
            for path in cuda_sources
        ],
        "combined_source_sha256": combined_digest(cuda_sources),
        "header": "include/cugeo/proj/proj.h",
        "header_sha256": digest(ROOT / "include/cugeo/proj/proj.h"),
        "entrypoints": [
            "cugeo_proj_utm_convergence_host",
            "cugeo_proj_utm_convergence_enqueue",
            "cugeo_proj_convergence_launch",
            "cugeo_proj_cuda_validate_context",
            "cugeo_proj_cuda_event_create",
            "cugeo_proj_cuda_event_query",
            "cugeo_proj_cuda_event_wait",
            "cugeo_proj_cuda_event_destroy",
            "cugeo_proj_cuda_stream_query",
            "cugeo_proj_cuda_stream_wait",
            "cugeo_proj_cuda_enqueue",
            "cugeo_proj_arrow_binding_create",
            "cugeo_proj_arrow_enqueue",
            "cugeo_proj_arrow_binding_release",
        ],
        "argument_layout_version": _argument_layout_version(),
        **cuda_build_contract(),
    }
    return manifest


def cylindrical_manifest() -> dict:
    cylindrical_sources = [
        ROOT / "kernels/cuda/projections/cylindrical.cu",
        CUDA_BUILD_CONTRACT_PATH,
        TELEMETRY_HEADER,
        RUNTIME_HEADER,
        LAUNCH_SAFETY_HEADER,
        ARGUMENT_LAYOUT_HEADER,
        ARGUMENT_LAYOUT_REGISTRY,
        ROOT / "kernels/cuda/utm.cu",
        ABI_VALIDATION_HEADER,
        NATIVE_STATUS_HEADER,
        DEVICE_MEMORY_HEADER,
    ]
    cylindrical_manifest = {
        "schema_version": 1,
        "artifact_id": "cuda-c-cylindrical-fp64-v1",
        "sources": [
            {"path": str(path.relative_to(ROOT)), "sha256": digest(path)}
            for path in cylindrical_sources
        ],
        "combined_source_sha256": combined_digest(cylindrical_sources),
        "header": "include/cugeo/proj/proj.h",
        "header_sha256": digest(ROOT / "include/cugeo/proj/proj.h"),
        "entrypoints": ["cugeo_proj_cuda_enqueue"],
        "projection_methods": ["webmerc", "merc", "eqc"],
        "directions": ["forward", "inverse"],
        "storage_dtype": "float64",
        "calculation_precision": "float64",
        "argument_layout_version": _argument_layout_version(),
        **cuda_build_contract(),
    }
    return cylindrical_manifest


def projection_manifests() -> dict[pathlib.Path, str]:
    """Return the manifest JSON of each projection-family artifact by output path."""
    projection_manifest_specs = (
        (
            "conformal",
            "cuda-c-conformal-fp64-v1",
            "cugeo_proj_launch_conformal",
            ["lcc", "stere"],
        ),
        (
            "equal_area",
            "cuda-c-equal-area-fp64-v1",
            "cugeo_proj_launch_equal_area",
            ["aea", "cea", "laea"],
        ),
        (
            "azimuthal",
            "cuda-c-azimuthal-fp64-v1",
            "cugeo_proj_launch_azimuthal",
            ["ortho", "gnom", "aeqd"],
        ),
        (
            "sinu_robin",
            "cuda-c-sinu-robin-fp64-v1",
            "cugeo_proj_launch_sinu_robin",
            ["sinu", "robin"],
        ),
        (
            "world",
            "cuda-c-world-fp64-v1",
            "cugeo_proj_launch_world",
            ["eqearth", "moll", "eck4", "eck6", "natearth"],
        ),
        (
            "specialized",
            "cuda-c-specialized-fp64-v1",
            "cugeo_proj_launch_specialized",
            ["omerc", "krovak", "geos"],
        ),
        (
            "tmerc_general",
            "cuda-c-tmerc-general-fp64-v1",
            "cugeo_proj_launch_tmerc_general",
            ["tmerc"],
        ),
        (
            "repair",
            "cuda-c-repair-fp64-v1",
            "cugeo_proj_launch_repair",
            ["sterea", "wintri"],
        ),
    )
    projection_manifests: dict[pathlib.Path, str] = {}
    for (
        source_stem,
        artifact_id,
        launch,
        methods,
    ) in projection_manifest_specs:
        source = ROOT / f"kernels/cuda/projections/{source_stem}.cu"
        artifact_sources = [
            source,
            CUDA_BUILD_CONTRACT_PATH,
            RUNTIME_HEADER,
            LAUNCH_SAFETY_HEADER,
            ARGUMENT_LAYOUT_HEADER,
            ARGUMENT_LAYOUT_REGISTRY,
            ROOT / "kernels/cuda/utm.cu",
            ABI_VALIDATION_HEADER,
            NATIVE_STATUS_HEADER,
            DEVICE_MEMORY_HEADER,
        ]
        uses_telemetry_header = source_stem in {
            "equal_area",
            "sinu_robin",
            "world",
            "specialized",
            "repair",
        }
        if uses_telemetry_header:
            artifact_sources.insert(2, TELEMETRY_HEADER)
        artifact_sources[1:1] = family_headers(source)
        projection_manifest = {
            "schema_version": 1,
            "artifact_id": artifact_id,
            "sources": [
                {"path": str(path.relative_to(ROOT)), "sha256": digest(path)}
                for path in artifact_sources
            ],
            "combined_source_sha256": combined_digest(artifact_sources),
            "header": "include/cugeo/proj/proj.h",
            "header_sha256": digest(ROOT / "include/cugeo/proj/proj.h"),
            "entrypoints": ["cugeo_proj_cuda_enqueue", launch],
            "projection_methods": methods,
            "directions": ["forward", "inverse"],
            "storage_dtype": "float64",
            "calculation_precision": "float64",
        "argument_layout_version": _argument_layout_version(),
            **cuda_build_contract(),
        }
        projection_manifests[ROOT / f"artifacts/cuda/{source_stem}_manifest.json"] = (
            json.dumps(projection_manifest, indent=2, sort_keys=True) + "\n"
        )
    return projection_manifests


def helmert_manifest() -> dict:
    helmert_sources = [
        *_helmert_inputs(),
        CUDA_BUILD_CONTRACT_PATH,
        ABI_VALIDATION_HEADER,
        LAUNCH_SAFETY_HEADER,
        PUBLIC_HEADER,
        HELMERT_HEADER,
        ROOT / "src/ffi/mod.rs",
        ROOT / "src/ffi/common.rs",
        ROOT / "src/ffi/descriptors.rs",
        ROOT / "src/ffi/helmert.rs",
        ROOT / "src/proj.rs",
        ROOT / "src/qualification_telemetry.rs",
        *_registry_rust_sources(),
        ROOT / "registry/operations.json",
    ]
    helmert_manifest = {
        "schema_version": 1,
        "artifact_id": "cuda-c-helmert-fp64-v1",
        "sources": [
            {"path": str(path.relative_to(ROOT)), "sha256": digest(path)}
            for path in helmert_sources
        ],
        "combined_source_sha256": combined_digest(helmert_sources),
        "entrypoints": [
            "cugeo_proj_helmert_plan_from_profile_v1",
            "cugeo_proj_helmert_plan_from_crs_v1",
            "cugeo_proj_helmert_selection_explain_v1",
            "cugeo_proj_helmert_enqueue_v1",
            "cugeo_proj_helmert_enqueue_fixed_q62_v1",
            "cugeo_proj_helmert_enqueue_with_event_v1",
            "cugeo_proj_helmert_completion_query_v1",
            "cugeo_proj_helmert_completion_wait_v1",
            "cugeo_proj_helmert_prepare_cuda_v1",
            "cugeo_proj_helmert_prepared_release_v1",
            "cugeo_proj_helmert_workspace_create_v1",
            "cugeo_proj_helmert_workspace_release_v1",
            "cugeo_proj_helmert_enqueue_prepared_v1",
            "cugeo_proj_helmert_execution_query_v1",
            "cugeo_proj_helmert_execution_wait_v1",
            "cugeo_proj_helmert_execution_release_v1",
        ],
        "dimensions": [3, 4],
        "directions": ["forward", "inverse"],
        "epsg_operation_codes": [1840, 8048, 7790, 8970],
        "epsg_method_codes": [9606, 9607, 1054, 1057],
        "selected_raw_epsg_method_codes": [9606, 9607, 1053, 1056],
        "selection_explain_contract": {
            "crs_promotion": "source and target promoted to 3D",
            "retained_fields": [
                "selected_operation",
                "operation_definition",
                "raw_stages[].operation_authority",
                "raw_stages[].operation_code",
                "raw_stages[].method_authority",
                "raw_stages[].method_code",
                "proj_version",
                "proj_database_version",
            ],
        },
        "storage_dtype": "float64",
        "calculation_precision": "float64",
        "argument_layout_version": _argument_layout_version(),
        "lifecycle": {
            "legacy": "caller-owned plan value and CUDA event; query and wait",
            "prepared": "copies the plan, binds one CUDA context, and preloads both selectable kernels",
            "workspace": "preallocates one completion event and remains exclusive until execution release",
            "execution": "aliases the workspace; query and wait observe completion; release is retryable",
            "capture": "prepared enqueue rejects stream capture before submission",
        },
        **cuda_build_contract(),
    }
    return helmert_manifest


def geocentric_manifest() -> dict:
    geocentric_sources = [
        GEOCENTRIC_SOURCE,
        *family_headers(GEOCENTRIC_SOURCE),
        CUDA_BUILD_CONTRACT_PATH,
        ABI_VALIDATION_HEADER,
        EXECUTION_RELEASE_HEADER,
        NATIVE_STATUS_HEADER,
        DEVICE_MEMORY_HEADER,
        RUNTIME_HEADER,
        LAUNCH_SAFETY_HEADER,
        ARGUMENT_LAYOUT_HEADER,
        ARGUMENT_LAYOUT_REGISTRY,
        PUBLIC_HEADER,
        GEOCENTRIC_HEADER,
        ROOT / "src/ffi/mod.rs",
        ROOT / "src/ffi/common.rs",
        ROOT / "src/ffi/descriptors.rs",
        ROOT / "src/ffi/geocentric.rs",
        ROOT / "src/geocentric.rs",
        ROOT / "src/cuda_arguments/mod.rs",
        ROOT / "src/cuda_arguments/cylindrical.rs",
        ROOT / "src/cuda_arguments/utm.rs",
        ROOT / "src/generated/cuda_argument_layouts.rs",
        *sorted((ROOT / "src/lowering").rglob("*.rs")),
        ROOT / "src/math.rs",
        ROOT / "src/operation.rs",
        ROOT / "src/proj.rs",
        *_registry_rust_sources(),
        ROOT / "registry/operations.json",
    ]
    geocentric_manifest = {
        "schema_version": 1,
        "artifact_id": "cuda-c-geocentric-fp64-v1",
        "sources": [
            {"path": str(path.relative_to(ROOT)), "sha256": digest(path)}
            for path in geocentric_sources
        ],
        "combined_source_sha256": combined_digest(geocentric_sources),
        "entrypoints": [
            "cugeo_proj_geocentric_plan_create_v1",
            "cugeo_proj_geocentric_plan_explain_v1",
            "cugeo_proj_geocentric_selection_explain_v1",
            "cugeo_proj_geocentric_transform_host_v1",
            "cugeo_proj_geocentric_prepare_cuda",
            "cugeo_proj_geocentric_prepared_explain_v1",
            "cugeo_proj_geocentric_prepared_release_v1",
            "cugeo_proj_geocentric_workspace_create_for_count_v1",
            "cugeo_proj_geocentric_workspace_release_v1",
            "cugeo_proj_geocentric_enqueue_v1",
            "cugeo_proj_geocentric_execution_query_v1",
            "cugeo_proj_geocentric_execution_wait_v1",
            "cugeo_proj_geocentric_execution_release_v1",
        ],
        "dimensions": [2, 3],
        "directions": ["forward", "inverse"],
        "source_epsg_codes": [3857, 4326, 4979, 32631],
        "target_epsg_codes": [4978],
        "epsg_method_codes": [1024, 9602, 9807],
        "selection_explain_contract": {
            "crs_dimension_policy": (
                "EPSG:4979 is three-dimensional; EPSG:4326, EPSG:3857, and EPSG:32631 "
                "profiles inject explicit ellipsoidal height zero"
            ),
            "retained_fields": [
                "selected_operation",
                "operation_definition",
                "raw_stages[].operation_authority",
                "raw_stages[].operation_code",
                "raw_stages[].method_authority",
                "raw_stages[].method_code",
                "proj_version",
                "proj_database_version",
            ],
        },
        "storage_dtype": "float64",
        "calculation_precision": "float64",
        "argument_layout_version": _argument_layout_version(),
        "lifecycle": {
            "plan": "caller-owned value descriptor; no release required",
            "prepared": "prepare/release",
            "workspace": "create-for-count/release",
            "execution": "enqueue/query/wait/release",
        },
        "composed_dependencies": [
            {
                "artifact_id": "cuda-c-cylindrical-fp64-v1",
                "artifact_manifest": "artifacts/cuda/cylindrical_manifest.json",
                "purpose": "exact EPSG:3857 inverse stage for the projected-surface profile",
            },
            {
                "artifact_id": "cuda-c-poder-engsager6-v2",
                "artifact_manifest": "artifacts/cuda/utm_manifest.json",
                "purpose": "exact EPSG:32631 inverse stage for the UTM 31N projected-surface profile",
            },
        ],
        **cuda_build_contract(),
    }
    return geocentric_manifest


def frame_manifest() -> dict:
    frame_sources = [
        ROOT / "kernels/cuda/operations/frame.cu",
        CUDA_BUILD_CONTRACT_PATH,
        ABI_VALIDATION_HEADER,
        EXECUTION_RELEASE_HEADER,
        *_helmert_inputs(),
        ROOT / "kernels/cuda/utm.cu",
        ROOT / "kernels/cuda/projections/tmerc_general.cu",
        NATIVE_STATUS_HEADER,
        DEVICE_MEMORY_HEADER,
        RUNTIME_HEADER,
        LAUNCH_SAFETY_HEADER,
        ARGUMENT_LAYOUT_HEADER,
        ARGUMENT_LAYOUT_REGISTRY,
        PUBLIC_HEADER,
        HELMERT_HEADER,
        FRAME_HEADER,
        ROOT / "src/ffi/mod.rs",
        ROOT / "src/ffi/common.rs",
        ROOT / "src/ffi/descriptors.rs",
        ROOT / "src/ffi/frame.rs",
        ROOT / "src/proj.rs",
        ROOT / "src/qualification_telemetry.rs",
        *_registry_rust_sources(),
        ROOT / "registry/operations.json",
    ]
    frame_manifest = {
        "schema_version": 1,
        "artifact_id": "cuda-c-frame-composition-fp64-v1",
        "sources": [
            {"path": str(path.relative_to(ROOT)), "sha256": digest(path)}
            for path in frame_sources
        ],
        "combined_source_sha256": combined_digest(frame_sources),
        "entrypoints": [
            "cugeo_proj_frame_plan_create",
            "cugeo_proj_frame_plan_release",
            "cugeo_proj_frame_plan_explain",
            "cugeo_proj_frame_selection_explain",
            "cugeo_proj_frame_prepare_cuda",
            "cugeo_proj_frame_prepared_release",
            "cugeo_proj_frame_workspace_create_for_count",
            "cugeo_proj_frame_workspace_release",
            "cugeo_proj_frame_enqueue_3d",
            "cugeo_proj_frame_execution_query",
            "cugeo_proj_frame_execution_wait",
            "cugeo_proj_frame_execution_release",
        ],
        "dimensions": [3],
        "directions": ["forward", "inverse"],
        "epsg_operation_codes": [19919, 1840, 16039],
        "epsg_method_codes": [9807, 9606, 9807],
        "selection_explain_contract": {
            "crs_promotion": "source and target promoted to 3D",
            "retained_fields": [
                "selected_operation",
                "operation_definition",
                "raw_stages[].operation_authority",
                "raw_stages[].operation_code",
                "raw_stages[].method_authority",
                "raw_stages[].method_code",
                "proj_version",
                "proj_database_version",
            ],
        },
        "storage_dtype": "float64",
        "calculation_precision": "float64",
        "lifecycle": {
            "plan": "create/release",
            "prepared": "prepare/release",
            "workspace": "create-for-count/release",
            "execution": "enqueue/query/wait/release",
        },
        **cuda_build_contract(),
    }
    return frame_manifest


def _json(value: dict) -> str:
    return json.dumps(value, indent=2, sort_keys=True) + "\n"


def cuda_manifest_outputs() -> dict[pathlib.Path, str]:
    """Return the UTM, cylindrical, Helmert, geocentric and frame manifest JSON by output path."""
    return {
        ROOT / "artifacts/cuda/utm_manifest.json": _json(utm_manifest()),
        ROOT / "artifacts/cuda/cylindrical_manifest.json": _json(cylindrical_manifest()),
        ROOT / "artifacts/cuda/helmert_manifest.json": _json(helmert_manifest()),
        ROOT / "artifacts/cuda/geocentric_manifest.json": _json(geocentric_manifest()),
        ROOT / "artifacts/cuda/frame_manifest.json": _json(frame_manifest()),
    }
