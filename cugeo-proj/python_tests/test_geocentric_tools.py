# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import ctypes as ct
import json
import pathlib
import tempfile
import types
import unittest
from unittest import mock

import jsonschema
import numpy as np

import cugeo.proj
from runtime_proj import PJ_FWD, runtime_proj

from tools import geocentric_workloads, qualify_geocentric
from tools.cugeo_proj_dev.qualification.identity import (
    GEOCENTRIC_GENERATOR,
    release_source_paths,
)


ROOT = pathlib.Path(__file__).resolve().parent.parent
SHA = "a" * 64
UUID = "2bf97bed-11b7-51da-2c17-94e1946f5b06"


class _ProjInfo(ct.Structure):
    _fields_ = [
        ("major", ct.c_int),
        ("minor", ct.c_int),
        ("patch", ct.c_int),
        ("release", ct.c_char_p),
        ("version", ct.c_char_p),
        ("searchpath", ct.c_char_p),
        ("paths", ct.POINTER(ct.c_char_p)),
        ("path_count", ct.c_size_t),
    ]


def _runtime_transform(source, target, *ordinates):
    proj = runtime_proj()
    context = proj.proj_context_create()
    if not context:
        raise AssertionError("PROJ context")
    operation = normalized = None
    try:
        proj.proj_log_level(context, 0)
        proj.proj_context_set_enable_network(context, 0)
        operation = proj.proj_create_crs_to_crs(
            context, f"EPSG:{source}".encode(), f"EPSG:{target}".encode(), None
        )
        if operation:
            normalized = proj.proj_normalize_for_visualization(context, operation)
        if not normalized:
            raise AssertionError(f"PROJ cannot transform {source} to {target}")
        values = tuple(
            np.array(value, dtype=np.float64, copy=True) for value in ordinates
        )
        buffers = [(value.ctypes.data, value.itemsize, value.size) for value in values]
        buffers += [(None, 0, 0)] * (4 - len(buffers))
        proj.proj_trans_generic(
            normalized,
            PJ_FWD,
            *[item for entry in buffers for item in entry],
        )
        return values
    finally:
        for handle in (normalized, operation):
            if handle:
                proj.proj_destroy(handle)
        proj.proj_context_destroy(context)


def _runtime_oracle():
    def from_crs(source, target, *, always_xy):
        assert always_xy
        return types.SimpleNamespace(
            transform=lambda *values: _runtime_transform(source, target, *values)
        )

    proj = runtime_proj()
    proj.proj_info.argtypes = []
    proj.proj_info.restype = _ProjInfo
    return types.SimpleNamespace(
        Transformer=types.SimpleNamespace(from_crs=from_crs),
        proj_version_str=proj.proj_info().version.decode(),
    )


def _case(profile, direction, dimensions, artifacts):
    return {
        "operation_id": f"geocentric:{profile}",
        "profile": profile,
        "direction": direction,
        "dimensions": dimensions,
        "implementation": "native-fp64",
        "cuda_artifacts": artifacts,
        "argument_layout_version": 1,
        "rows": 100_019,
        "comparison_rows": 100_015,
        "rows_by_status": {"0": 100_015, "1": 1, "2": 1, "3": 2, "4": 0},
        "maximum_ecef_error_metres": 1.0e-9,
        "semantic_fingerprint": f"sha256:{SHA}",
        "prepared_source_digest": SHA,
        "result": "pass",
    }


def _record():
    cases = [
        _case(
            "epsg-4979-to-epsg-4978",
            "forward",
            3,
            ["cuda-c-geocentric-fp64-v1"],
        ),
        _case(
            "epsg-4979-to-epsg-4978",
            "inverse",
            3,
            ["cuda-c-geocentric-fp64-v1"],
        ),
        _case(
            "epsg-4326-height-zero-to-epsg-4978",
            "forward",
            2,
            ["cuda-c-geocentric-fp64-v1"],
        ),
        _case(
            "epsg-3857-height-zero-to-epsg-4978",
            "forward",
            2,
            ["cuda-c-cylindrical-fp64-v1", "cuda-c-geocentric-fp64-v1"],
        ),
        _case(
            "epsg-32631-height-zero-to-epsg-4978",
            "forward",
            2,
            ["cuda-c-poder-engsager6-v2", "cuda-c-geocentric-fp64-v1"],
        ),
    ]
    cuda = {
        "device_ordinal": 0,
        "device_uuid": UUID,
        "device_name": "NVIDIA RTX 6000 Ada Generation",
        "compute_capability": "8.9",
        "multiprocessors": 142,
        "total_global_memory_bytes": 50_841_780_224,
        "driver_version": 13000,
        "runtime_version": 13010,
    }
    return {
        "schema_version": 1,
        "case": {
            "id": "public-geocentric-v1",
            "generator": "tools/qualify_geocentric.py",
            "seed": geocentric_workloads.SEED,
            "random_rows_per_case": 100_000,
            "categories": ["independent-proj-ecef-oracle"],
            "cases": cases,
        },
        "semantics": {
            "requested_crs": [
                "EPSG:4979<->EPSG:4978",
                "EPSG:4326+ellipsoidal-height-zero->EPSG:4978",
                "EPSG:3857+ellipsoidal-height-zero->EPSG:4978",
                "EPSG:32631+ellipsoidal-height-zero->EPSG:4978",
            ],
            "executed_operation": [
                f"geocentric:{profile}" for profile in qualify_geocentric.PROFILE_IDS
            ],
            "axis_policy": "always_xy",
            "direction": ["forward", "inverse"],
            "dimensions": [2, 3],
        },
        "implementation": {
            "backend": "CUDA C++ through the public cugeo-proj Python ABI",
            "artifact_id": "cuda-c-geocentric-fp64-v1",
            "source_digest": SHA,
            "artifact_source_digest": SHA,
            "argument_layout_version": 1,
        },
        "source_identity": {
            "git_head": "b" * 40,
            "git_status": "",
            "registry_sha256": SHA,
            "cuda_source_sha256": SHA,
            "embedded_registry_sha256": SHA,
            "generator_sha256": SHA,
            "source_bundle": {
                "sha256": SHA,
                "members": [{"path": "Cargo.toml", "sha256": SHA}],
            },
            "library": {"path": "/tmp/libcugeo_proj.so", "sha256": SHA, "size_bytes": 1},
        },
        "environment": {
            "cugeo_proj": "0.1.0",
            "cupy": "14.2.0",
            "pyproj": "3.7.2",
            "proj": {"version": "9.6.2", "network_enabled": False},
            "proj_database": {
                "epsg_version": "v11.041",
                "path": "/tmp/proj.db",
                "sha256": SHA,
            },
            "cuda": cuda,
        },
        "lane": {
            "backend": "cuda",
            "device_ordinal": 0,
            "device_uuid": UUID,
            "compute_capability": "8.9",
            "driver_version": 13000,
            "runtime_version": 13010,
            "library_sha256": SHA,
            "source_bundle_sha256": SHA,
        },
        "numerics": {
            "storage": "float64",
            "calculation": "float64",
            "ecef_tolerance_metres": 1.0e-6,
            "oracle": "PROJ",
            "status_comparison_precedes_coordinate_comparison": True,
        },
        "outcomes": {
            "result": "pass",
            "gpu": "executed",
            "case_count": 5,
            "rows": sum(case["rows"] for case in cases),
            "rows_by_status": {"0": 500_075, "1": 5, "2": 5, "3": 10, "4": 0},
            "maximum_ecef_error_metres": 1.0e-9,
        },
        "performance": {"measured": False},
        "provenance": {
            "implementation_source": ["kernels/cuda/operations/geocentric.cu"],
            "fixture_source": "tools/geocentric_workloads.py",
            "references": ["registry/operations.json"],
            "qualifier_sha256": SHA,
            "workloads_sha256": SHA,
            "manifest_sha256": SHA,
        },
    }


class TestGeocentricQualificationTool(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schema = json.loads(qualify_geocentric.SCHEMA.read_text())
        jsonschema.Draft202012Validator.check_schema(cls.schema)
        cls.oracle = _runtime_oracle()

    def test_reference_rejects_mismatched_runtime_before_transform(self):
        package = mock.Mock()
        transformer = package.GeocentricTransformer.from_crs.return_value
        transformer.explain.return_value = {"proj_selection": {"proj_version": "native"}}
        transformer.transform.side_effect = AssertionError(
            "version guard must precede transform"
        )
        oracle = mock.Mock(proj_version_str="different")
        oracle.Transformer.from_crs.side_effect = AssertionError(
            "version guard must precede oracle"
        )
        inputs = tuple(np.zeros(1) for _ in range(3))
        with self.assertRaisesRegex(
            qualify_geocentric.QualificationError, "PROJ versions differ"
        ):
            qualify_geocentric._reference(
                np, oracle, package, 4978, 4979, inputs, np.ones(1, dtype=np.bool_)
            )

    def test_inverse_reference_keeps_raw_polar_results_and_maps_domain(self):
        bits = np.asarray(
            [
                [0xBDFA1644C8F5914B, 0xBAACC68E6755688C, 0xC1577C74141C97D0],
                [0xBE1E2BDB9A49D1AD, 0xBAF33EEAD97E4645, 0xC1577C74141C97D0],
            ],
            dtype=np.uint64,
        )
        witnesses = bits.view(np.float64)
        radius_min = 6_156_752.314245179
        rows = np.concatenate(
            (
                witnesses,
                [
                    [0.0, -0.0, -radius_min],
                    [0.0, 0.0, np.nextafter(radius_min, -np.inf)],
                    [np.nextafter(6_578_137.0, np.inf), 0.0, 0.0],
                    [np.nan, 0.0, 0.0],
                    [np.nan, np.nan, np.nan],
                ],
            )
        )
        inputs = tuple(rows[:, i].copy() for i in range(3))
        validity = np.ones(rows.shape[0], dtype=np.bool_)
        validity[-1] = False
        raw, status = qualify_geocentric._reference(
            np, self.oracle, cugeo.proj, 4978, 4979, inputs, validity
        )
        oracle = self.oracle.Transformer.from_crs(4978, 4979, always_xy=True)
        expected_raw = oracle.transform(*inputs)
        np.testing.assert_array_equal(raw, expected_raw)
        self.assertTrue(np.isfinite(np.asarray(raw)[:, :2]).all())
        expected_witness = np.where(
            (expected_raw[2][:2] >= -200_000.0)
            & (expected_raw[2][:2] <= 200_000.0),
            0,
            3,
        )
        np.testing.assert_array_equal(
            status, np.concatenate((expected_witness, [0, 3, 3, 2, 1]))
        )

    def test_cases_grade_admitted_hard_rows_against_independent_values(self):
        def host_execution(np, cp, package, source, target, inputs, validity):
            transformer = package.GeocentricTransformer.from_crs(source, target)
            try:
                result = transformer.transform(
                    *inputs, validity=validity, return_status=True
                )
                explain = transformer.explain()
            finally:
                transformer.close()
            return result[:3], result[3], explain, {
                "artifact_id": "cuda-c-geocentric-fp64-v1",
                "source_digest": SHA,
            }

        with mock.patch.object(qualify_geocentric, "_execute", side_effect=host_execution):
            cases = qualify_geocentric.run_cases(np, None, self.oracle, cugeo.proj, 8)
        self.assertTrue(all(case["comparison_rows"] > 0 for case in cases))
        utm = cases[-1]
        self.assertEqual(utm["rows_by_status"]["3"], 0)
        self.assertEqual(utm["comparison_rows"], utm["rows_by_status"]["0"])

        def corrupt_hard_row(*args):
            coordinates, status, explain, prepared = host_execution(*args)
            if args[3] == 32631:
                coordinates[0][hard_index] += 1.0
            return coordinates, status, explain, prepared

        for hard_index in (-3, -2):
            with self.subTest(hard_index=hard_index):
                with mock.patch.object(
                    qualify_geocentric, "_execute", side_effect=corrupt_hard_row
                ):
                    with self.assertRaisesRegex(
                        qualify_geocentric.QualificationError, "maximum ECEF error"
                    ):
                        qualify_geocentric.run_cases(np, None, self.oracle, cugeo.proj, 8)

    def test_inverse_comparison_rejects_geographic_error_in_metres(self):
        inputs = tuple(np.asarray([value]) for value in (0.0, 0.0, 0.0))
        forward = self.oracle.Transformer.from_crs(4979, 4978, always_xy=True)
        ecef = tuple(np.asarray(value) for value in forward.transform(*inputs))
        actual = tuple(np.asarray([value, np.nan]) for value in (0.0, 0.0, 0.0))
        with mock.patch.object(
            qualify_geocentric, "_execute",
            return_value=(
                actual,
                np.asarray([0, 1], dtype=np.uint8),
                {"semantic_fingerprint": f"sha256:{SHA}"},
                {"artifact_id": "cuda-c-geocentric-fp64-v1", "source_digest": SHA},
            ),
        ):
            arguments = (
                np, None, self.oracle, cugeo.proj, qualify_geocentric.PROFILE_IDS[0],
                4978, 4979, "inverse", ecef, ([np.nan], [np.nan], [np.nan]),
            )
            baseline = qualify_geocentric._case(*arguments)
            self.assertLessEqual(
                baseline["maximum_ecef_error_metres"], qualify_geocentric.TOLERANCE_METRES
            )
            actual[0][0] += 1.0e-8
            with self.assertRaisesRegex(
                qualify_geocentric.QualificationError, "maximum ECEF error"
            ):
                qualify_geocentric._case(*arguments)

    def test_schema_accepts_complete_exact_lane_record(self):
        jsonschema.Draft202012Validator(self.schema).validate(_record())

    def test_manifest_source_identity_is_recomputed(self):
        manifest = json.loads(
            (ROOT / "artifacts/cuda/geocentric_manifest.json").read_text()
        )
        qualify_geocentric._validate_manifest_sources(manifest)
        changed = copy.deepcopy(manifest)
        changed["sources"][0]["sha256"] = SHA
        with self.assertRaises(qualify_geocentric.QualificationError):
            qualify_geocentric._validate_manifest_sources(changed)

    def test_schema_rejects_error_over_one_micrometre(self):
        record = _record()
        record["case"]["cases"][0]["maximum_ecef_error_metres"] = 1.000001e-6
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.Draft202012Validator(self.schema).validate(record)

    def test_schema_rejects_missing_public_profile_case(self):
        record = _record()
        record["case"]["cases"][4] = copy.deepcopy(record["case"]["cases"][3])
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.Draft202012Validator(self.schema).validate(record)

    def test_schema_rejects_dirty_source_identity(self):
        record = _record()
        record["source_identity"]["git_status"] = " M src/ffi/mod.rs"
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.Draft202012Validator(self.schema).validate(record)

    def test_defaults_are_reproducible_and_substantial(self):
        args = qualify_geocentric._parser().parse_args([])
        self.assertEqual(args.random_rows, 100_000)
        self.assertEqual(args.seed, geocentric_workloads.SEED)
        self.assertEqual(args.device, 0)
        self.assertFalse(args.preflight)

    def test_embedded_identity_is_exact_and_closes_probe_transformer(self):
        transformer = mock.Mock()
        transformer.explain.return_value = {
            "semantic_registry_digest": "b" * 64,
        }
        transformer.prepared_explain.return_value = {"source_digest": SHA}
        package = mock.Mock()
        package.Transformer.from_crs.return_value = transformer
        self.assertEqual(
            qualify_geocentric._embedded_runtime_identity(package),
            {"cuda_source_sha256": SHA, "registry_sha256": "b" * 64},
        )
        package.Transformer.from_crs.assert_called_once_with(4326, 3857)
        transformer.close.assert_called_once_with()

    def test_dirty_tree_is_refused_before_runtime_or_output(self):
        with tempfile.TemporaryDirectory() as directory:
            output = pathlib.Path(directory) / "qualification.json"
            with (
                mock.patch.object(qualify_geocentric, "_git", return_value="?? dirty"),
                mock.patch.object(qualify_geocentric, "_runtime") as runtime,
            ):
                self.assertEqual(
                    qualify_geocentric.main(["--output", str(output)]),
                    2,
                )
            runtime.assert_not_called()
            self.assertFalse(output.exists())

    def test_main_builds_a_schema_valid_record_from_exact_runtime_identities(self):
        cases = _record()["case"]["cases"]
        registry_sha256 = qualify_geocentric._sha256(ROOT / "registry/operations.json")
        real_sha256 = qualify_geocentric._sha256

        def sha256(path):
            path = pathlib.Path(path)
            return SHA if path.name == "proj.db" else real_sha256(path)

        cuda_lane = {
            "device_uuid": UUID,
            "device_name": "NVIDIA RTX 6000 Ada Generation",
            "compute_capability": "8.9",
            "multiprocessors": 142,
            "total_global_memory_bytes": 50_841_780_224,
            "driver_version": 13000,
            "runtime_version": 13010,
        }
        cp = types.SimpleNamespace(
            __version__="14.2.0",
            cuda=types.SimpleNamespace(
                driver=types.SimpleNamespace(ctxGetCurrent=lambda: 1)
            ),
        )
        pyproj = types.SimpleNamespace(
            __version__="3.7.2",
            proj_version_str="9.6.2",
            database=types.SimpleNamespace(
                get_database_metadata=lambda _key: "v11.041"
            ),
            datadir=types.SimpleNamespace(get_data_dir=lambda: "/tmp"),
        )
        package = types.SimpleNamespace(__version__="0.1.0")

        def git(arguments):
            return "b" * 40 if arguments == ["rev-parse", "HEAD"] else ""

        with tempfile.TemporaryDirectory() as directory:
            output = pathlib.Path(directory) / "qualification.json"
            with (
                mock.patch.object(qualify_geocentric, "_git", side_effect=git),
                mock.patch.object(
                    qualify_geocentric,
                    "_runtime",
                    return_value=(object(), cp, pyproj, package),
                ),
                mock.patch.object(qualify_geocentric, "run_cases", return_value=cases),
                mock.patch.object(
                    qualify_geocentric,
                    "loaded_library_identity",
                    return_value={
                        "path": "/tmp/libcugeo_proj.so",
                        "sha256": SHA,
                        "size_bytes": 1,
                    },
                ),
                mock.patch.object(
                    qualify_geocentric,
                    "_embedded_runtime_identity",
                    return_value={
                        "cuda_source_sha256": SHA,
                        "registry_sha256": registry_sha256,
                    },
                ),
                mock.patch.object(
                    qualify_geocentric,
                    "source_bundle_identity",
                    return_value={
                        "sha256": SHA,
                        "members": [{"path": "Cargo.toml", "sha256": SHA}],
                    },
                ),
                mock.patch.object(qualify_geocentric, "_sha256", side_effect=sha256),
                mock.patch.object(
                    qualify_geocentric,
                    "cuda_runtime_lane",
                    return_value=cuda_lane,
                ),
            ):
                self.assertEqual(qualify_geocentric.main(["--output", str(output)]), 0)
            jsonschema.Draft202012Validator(self.schema).validate(
                json.loads(output.read_text())
            )

    def test_source_bundle_contains_qualifier_contract_and_cuda_source(self):
        relative = set(release_source_paths(GEOCENTRIC_GENERATOR))
        self.assertTrue(
            {
                "tools/qualify_geocentric.py",
                "tools/geocentric_workloads.py",
                "schemas/geocentric-qualification.schema.json",
                "kernels/cuda/operations/geocentric.cu",
                "artifacts/cuda/geocentric_manifest.json",
                "registry/operations.json",
            }.issubset(relative)
        )


if __name__ == "__main__":
    unittest.main()
