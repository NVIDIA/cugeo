# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import json
import hashlib
from pathlib import Path
import tempfile
import shutil
import sys
import unittest
from unittest.mock import patch

from tools import generate
from tools.cugeo_proj_dev.generation import layouts
from tools.cugeo_proj_dev.registry.operations import implementations


class TestCudaManifestBuildContract(unittest.TestCase):
    def test_cuda_argument_layout_is_generated_for_both_languages(self) -> None:
        source = json.loads(
            (generate.ROOT / "registry/cuda_argument_layouts.json").read_text()
        )
        layouts.validate_cuda_argument_layout(source)
        outputs = layouts.cuda_argument_layout_outputs()
        rust = outputs[generate.ROOT / "src/generated/cuda_argument_layouts.rs"]
        rust_simt = outputs[
            generate.ROOT
            / "experiments/rust-simt/src/generated/cuda_argument_layouts.rs"
        ]
        cuda = outputs[
            generate.ROOT / "kernels/cuda/generated/cuda_argument_layouts.cuh"
        ]
        self.assertIn("pub const ARGUMENT_LAYOUT_VERSION: u32 = 3;", rust)
        self.assertIn("pub const UTM: u32 = 1;", rust)
        self.assertIn("pub mod tmerc_general", rust)
        self.assertEqual(rust, rust_simt)
        self.assertIn("CUGEO_PROJ_CUDA_ARGUMENT_LAYOUT_VERSION = 3", cuda)
        self.assertIn("CUGEO_PROJ_CUDA_SLOT_TMERC_GENERAL_ORIGIN_MERIDIAN = 47", cuda)
        self.assertIn("static_assert(sizeof(cugeo_proj_cuda_plan) == 400)", cuda)

        for path, content in generate.outputs().items():
            if path.parent != generate.ROOT / "artifacts/cuda":
                continue
            manifest = json.loads(content)
            if not any(
                item["path"] == "kernels/cuda/common/runtime.cuh"
                for item in manifest["sources"]
            ):
                continue
            paths = {item["path"] for item in manifest["sources"]}
            self.assertIn("kernels/cuda/generated/cuda_argument_layouts.cuh", paths)
            self.assertIn("registry/cuda_argument_layouts.json", paths)
            if manifest["artifact_id"] not in {
                "cuda-c-geocentric-fp64-v1",
                "cuda-c-frame-composition-fp64-v1",
            }:
                self.assertEqual(3, manifest["argument_layout_version"])

    def test_cuda_argument_layout_rejects_contract_drift(self) -> None:
        source = json.loads(
            (generate.ROOT / "registry/cuda_argument_layouts.json").read_text()
        )
        duplicate_method = copy.deepcopy(source)
        duplicate_method["methods"][1]["id"] = 1
        with self.assertRaisesRegex(ValueError, "method IDs must be unique"):
            layouts.validate_cuda_argument_layout(duplicate_method)

        stale_maximum = copy.deepcopy(source)
        stale_maximum["layouts"]["utm-fixed"]["maximum_used_slot"] = 47
        with self.assertRaisesRegex(ValueError, "maximum slot is stale"):
            layouts.validate_cuda_argument_layout(stale_maximum)

        duplicate_variant = copy.deepcopy(source)
        duplicate_variant["variants"]["utm"]["general-tmerc"] = 0
        with self.assertRaisesRegex(ValueError, "duplicate IDs"):
            layouts.validate_cuda_argument_layout(duplicate_variant)

    def test_family_status_reflects_unqualified_supported_profiles(self) -> None:
        capabilities = generate.outputs()[generate.ROOT / "docs/capabilities.md"]
        self.assertIn(
            "| `lcc` | `EPSG:9801`, `EPSG:9802` | `lcc` | "
            "implemented (0/6 supported profiles qualified) |",
            capabilities,
        )
        self.assertIn(
            "| `laea` | `EPSG:9820` | `laea` | "
            "implemented (0/4 supported profiles qualified) |",
            capabilities,
        )
        self.assertIn(
            "| `stere` | `EPSG:9810`, `EPSG:9829`, `EPSG:9830` | `stere` | "
            "implemented (0/4 supported profiles qualified) |",
            capabilities,
        )

    def test_generated_manifests_match_default_cuda_build_contract(self) -> None:
        outputs = generate.outputs()
        registry = json.loads((generate.ROOT / "registry/operations.json").read_text())
        self.assertEqual([], generate.validate_native_manifest_inventory(registry, outputs))
        required = {
            (item["artifact_manifest"], item["id"])
            for item in implementations(registry) if item["backend"] == "cuda-c"
        }
        self.assertTrue(required)
        produced = {
            (path.relative_to(generate.ROOT).as_posix(), json.loads(content)["artifact_id"])
            for path, content in outputs.items()
            if path.parent == generate.ROOT / "artifacts/cuda"
        }
        self.assertEqual(required, produced)
        manifests = [
            json.loads(content)
            for path, content in outputs.items()
            if path.parent == generate.ROOT / "artifacts/cuda"
        ]

        for manifest in manifests:
            with self.subTest(artifact_id=manifest["artifact_id"]):
                self.assertEqual(
                    {
                        "name": "nvcc",
                        "executable": {
                            "default": "/usr/local/cuda/bin/nvcc",
                            "environment_override": "CUDACXX",
                        },
                        "options": [
                            "-std=c++17",
                            "-O3",
                            "--prec-div=true",
                            "--prec-sqrt=true",
                            "-Xcompiler",
                            "-fPIC",
                            "-Iinclude",
                            "-c",
                        ],
                    },
                    manifest["compiler"],
                )
                self.assertEqual(
                    {
                        "default_sass": ["sm_75", "sm_89", "sm_90", "sm_100"],
                        "default_ptx": ["compute_75"],
                        "environment_override": "CUGEO_PROJ_CUDA_ARCHS",
                        "ptx_policy": "first configured architecture",
                        "minimum_toolkit_versions": {
                            "sm_75": "10.0",
                            "sm_89": "11.8",
                            "sm_90": "11.8",
                            "sm_100": "12.8",
                        },
                        "unsupported_default_policy": (
                            "omit targets unsupported by the detected CUDA toolkit"
                        ),
                    },
                    manifest["target_architectures"],
                )

                primary = manifest["sources"][0]["path"]
                telemetry_sources = {
                    "kernels/cuda/projections/cylindrical.cu",
                    "kernels/cuda/projections/equal_area.cu",
                    "kernels/cuda/projections/sinu_robin.cu",
                    "kernels/cuda/projections/world.cu",
                    "kernels/cuda/projections/specialized.cu",
                    "kernels/cuda/projections/repair.cu",
                }
                paths = {source["path"] for source in manifest["sources"]}
                self.assertEqual(
                    primary in telemetry_sources,
                    "kernels/cuda/common/qualification_telemetry.cuh" in paths,
                )

    def test_native_manifest_inventory_rejects_missing_or_extra_artifacts(self) -> None:
        registry = json.loads((generate.ROOT / "registry/operations.json").read_text())
        outputs = generate.outputs()
        for name in ("utm", "cylindrical"):
            with self.subTest(missing=name):
                candidate = outputs.copy()
                del candidate[generate.ROOT / f"artifacts/cuda/{name}_manifest.json"]
                self.assertTrue(generate.validate_native_manifest_inventory(registry, candidate))

        native = generate.ROOT / "artifacts/cuda/utm_manifest.json"
        for artifact_id in (json.loads(outputs[native])["artifact_id"], "unregistered"):
            with self.subTest(extra=artifact_id):
                candidate = outputs.copy()
                manifest = json.loads(outputs[native])
                manifest["artifact_id"] = artifact_id
                candidate[native.with_name("unexpected_manifest.json")] = json.dumps(manifest)
                self.assertTrue(generate.validate_native_manifest_inventory(registry, candidate))

    def test_coordinate_manifests_cover_full_public_lifecycle(self) -> None:
        outputs = generate.outputs()
        helmert = json.loads(
            outputs[generate.ROOT / "artifacts/cuda/helmert_manifest.json"]
        )
        frame = json.loads(
            outputs[generate.ROOT / "artifacts/cuda/frame_manifest.json"]
        )
        self.assertTrue(
            {
                "cugeo_proj_helmert_plan_from_profile_v1",
                "cugeo_proj_helmert_plan_from_crs_v1",
                "cugeo_proj_helmert_selection_explain_v1",
                "cugeo_proj_helmert_enqueue_with_event_v1",
                "cugeo_proj_helmert_completion_query_v1",
                "cugeo_proj_helmert_completion_wait_v1",
            }.issubset(helmert["entrypoints"])
        )
        self.assertEqual(
            {
                "legacy": "caller-owned plan value and CUDA event; query and wait",
                "prepared": "copies the plan, binds one CUDA context, and preloads both selectable kernels",
                "workspace": "preallocates one completion event and remains exclusive until execution release",
                "execution": "aliases the workspace; query and wait observe completion; release is retryable",
                "capture": "prepared enqueue rejects stream capture before submission",
            },
            helmert["lifecycle"],
        )
        self.assertEqual(
            {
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
            },
            set(frame["entrypoints"]),
        )
        for manifest in (helmert, frame):
            source_paths = {item["path"] for item in manifest["sources"]}
            self.assertIn("src/ffi/mod.rs", source_paths)
            self.assertIn("src/ffi/common.rs", source_paths)
            self.assertIn("src/ffi/descriptors.rs", source_paths)
            operation_module = (
                "src/ffi/helmert.rs" if manifest is helmert else "src/ffi/frame.rs"
            )
            self.assertIn(operation_module, source_paths)
            self.assertIn("src/proj.rs", {item["path"] for item in manifest["sources"]})
            self.assertIn(
                "proj_database_version",
                manifest["selection_explain_contract"]["retained_fields"],
            )

    def test_geocentric_manifest_records_projected_composition_artifacts(self) -> None:
        manifest = json.loads(
            generate.outputs()[
                generate.ROOT / "artifacts/cuda/geocentric_manifest.json"
            ]
        )
        self.assertEqual([3857, 4326, 4979, 32631], manifest["source_epsg_codes"])
        self.assertEqual([1024, 9602, 9807], manifest["epsg_method_codes"])
        self.assertEqual(
            ["cuda-c-cylindrical-fp64-v1", "cuda-c-poder-engsager6-v2"],
            [item["artifact_id"] for item in manifest["composed_dependencies"]],
        )
        self.assertNotIn("compiled_observation", manifest)
        source_paths = {item["path"] for item in manifest["sources"]}
        self.assertTrue({"src/lowering/common.rs", "src/lowering/stage_parameters.rs"} <= source_paths)
if __name__ == "__main__":
    unittest.main()
