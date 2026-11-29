# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import importlib.util
import unittest

from benchmarks import benchmark_affine_baseline as af1
from benchmarks.characterization.common import load_schema, validate_named


JSONSCHEMA_AVAILABLE = importlib.util.find_spec("jsonschema") is not None


def raw_lane(spec):
    samples = list(range(100, 130))
    pixels = spec["width"] * spec["height"]
    logical = pixels * spec["bands"] * 2
    backend = 2 if spec["backend"] == "cuda-generic" else 5
    route = 4 if backend == 2 else 2
    row_stride = 1024
    layout_detail = af1._expected_layout_detail(spec, row_stride)
    capacity = 131072 + pixels + (pixels + 7) // 8
    groups = []
    for number in (1, 2):
        groups.append(
            {
                "group": number,
                "submission_ns": samples,
                "sampling_status_validity_device_ns": samples,
                "device_completion_wait_ns": samples,
                "caller_wall_ns": samples,
            }
        )
    return {
        "schema": af1.RAW_SCHEMA,
        "warmups": 5,
        "stream": "explicit-non-default",
        "runtime": {
            "ordinal": 0,
            "uuid": "1" * 32,
            "model": "test GPU",
            "driver_version": 13010,
            "runtime_version": 13010,
        },
        "workload": {
            **spec,
            "source_row_stride_bytes": row_stride,
            "destination_row_stride_bytes": row_stride,
            "source_extent_bytes": 65536,
            "destination_extent_bytes": 65536,
            "launch_count": 1 if backend == 2 else 2,
        },
        "cold_plan_ns": [10, 11, 12, 13, 14],
        "cold_prepare_ns": [20, 21, 22, 23, 24],
        "run_groups": groups,
        "correctness": {
            "pixels_exact": True,
            "status_exact": True,
            "validity_exact": True,
            "padding_exact": True,
            "unused_validity_bits_exact": True,
            "route_exact": True,
            "fingerprints": {
                "algorithm": "fnv1a64-logical-order-v1",
                "source": "1" * 16,
                "pixels": "1" * 16,
                "status": "2" * 16,
                "validity": "3" * 16,
            },
        },
        "resources": {
            "caller_allocation_count": 4,
            "caller_capacity_bytes": capacity,
            "planned_live_bytes": capacity,
            "measured_peak_live_bytes": capacity,
            "cugeo_raster_allocation_count": 0,
            "cugeo_raster_owned_bytes": 0,
            "setup_h2d_bytes_excluded": 131072,
            "validation_d2h_bytes_excluded": capacity,
            "h2d_bytes_inside_timing": 0,
            "d2h_bytes_inside_timing": 0,
            "d2d_bytes_inside_timing": 0,
            "known_foreign_bytes": 0,
            "unknown_foreign_scope": "CUDA runtime event and context allocator metadata",
            "memory_budget_bytes": None,
            "capacity_one_byte_below_test": "not-applicable-caller-owned",
        },
        "route_receipt": {
            "route": route,
            "backend": backend,
            "source_layout": layout_detail,
            "destination_layout": layout_detail,
            "logical_bytes": logical,
            "output_bytes": logical,
            "layout_conversion_bytes": 0,
            "allocation_count": 0,
            "allocated_bytes": 0,
            "host_to_device_transfer_bytes": 0,
            "device_to_host_transfer_bytes": 0,
            "device_to_device_transfer_bytes": 0,
            "fallback": False,
        },
    }


class AffineBaselineTest(unittest.TestCase):
    def measured_packet(self):
        packet = af1.build_packet(None, force_no_device=True)
        device = raw_lane(af1.lane_specs()[0])["runtime"]
        packet["status"] = "measured"
        packet["reason"] = None
        packet["identity"]["dirty"] = False
        packet["identity"]["dirty_paths"] = []
        packet["identity"]["runtime"] = {
            "status": "selected",
            "reason": None,
            "selected_device": device,
        }
        packet["identity"]["benchmark_executable"] = {
            "status": "used",
            "path": "/tmp/test-engine",
            "sha256": "e" * 64,
            "version": af1.RAW_SCHEMA,
        }
        packet["lanes"] = [
            af1.measured_lane(spec, raw_lane(spec)) for spec in af1.lane_specs()
        ]
        packet["conclusion"]["promotion_decision"] = "none-baseline-only"
        return packet

    def test_frozen_matrix_has_all_sizes_and_c1_c3_c4_routes(self):
        specs = af1.lane_specs()
        self.assertEqual(len(specs), 25)
        self.assertEqual({spec["width"] for spec in specs}, set(af1.OUTPUT_SQUARES))
        self.assertEqual({spec["bands"] for spec in specs}, {1, 3, 4})
        for size in af1.OUTPUT_SQUARES:
            for bands in af1.BANDS:
                selected = [
                    spec
                    for spec in specs
                    if spec["width"] == size and spec["bands"] == bands
                ]
                expected = {"cuda-generic"}
                if bands in (3, 4):
                    expected.add("cuda-u16-bip-pixel-double")
                self.assertEqual({spec["backend"] for spec in selected}, expected)
        packet = af1.build_packet(None, force_no_device=True)
        self.assertNotIn("reconcile", packet["conclusion"]["remaining_gate"])

    def test_measured_lane_keeps_stages_separate_and_qualifies_samples(self):
        spec = af1.lane_specs()[1]
        lane = af1.measured_lane(spec, raw_lane(spec))
        self.assertEqual(lane["status"], "measured")
        self.assertEqual(lane["stages"]["plan"]["summary_ns"]["count"], 5)
        self.assertEqual(lane["stages"]["caller_wall"]["summary_ns"]["count"], 60)
        self.assertEqual(lane["stages"]["grid_generation"]["availability"], "fused")
        self.assertEqual(
            lane["stages"]["sampling_status_validity"]["clock"],
            "cuda-event-caller-stream",
        )

    def test_raw_timing_is_rejected_on_route_correctness_or_sample_drift(self):
        spec = af1.lane_specs()[0]
        mutations = []
        value = raw_lane(spec)
        value["correctness"]["padding_exact"] = False
        mutations.append(value)
        value = raw_lane(spec)
        value["route_receipt"]["layout_conversion_bytes"] = 1
        mutations.append(value)
        value = raw_lane(spec)
        value["run_groups"][0]["caller_wall_ns"].pop()
        mutations.append(value)
        value = raw_lane(spec)
        value["stream"] = "default"
        mutations.append(value)
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                with self.assertRaises(ValueError):
                    af1.validate_raw(mutation, spec)

    def test_no_device_lane_is_explicit_and_contains_no_samples(self):
        spec = af1.lane_specs()[0]
        lane = af1.unavailable_lane(spec, "no-device", "sandbox hides GPU")
        self.assertEqual(lane["status"], "no-device")
        self.assertEqual(lane["correctness"]["status"], "not-run")
        for value in lane["stages"].values():
            self.assertEqual(value["samples_ns"], [])

    def test_schema_is_valid_and_accepts_no_device_packet_shape(self):
        if not JSONSCHEMA_AVAILABLE:
            self.skipTest("jsonschema is not installed")
        import jsonschema

        schema = load_schema(af1.SCHEMA_NAME)
        jsonschema.Draft202012Validator.check_schema(schema)
        agreement_schema = load_schema(af1.AGREEMENT_SCHEMA_NAME)
        jsonschema.Draft202012Validator.check_schema(agreement_schema)
        packet = af1.build_packet(None, force_no_device=True)
        validate_named(packet, af1.SCHEMA_NAME)
        jsonschema.validate(packet, schema)

    def test_schema_and_semantics_reject_false_measured_packets(self):
        if not JSONSCHEMA_AVAILABLE:
            self.skipTest("jsonschema is not installed")
        import jsonschema

        packet = self.measured_packet()
        af1.validate_packet_semantics(packet)
        jsonschema.validate(packet, load_schema(af1.SCHEMA_NAME))
        mutations = []
        bad = copy.deepcopy(packet)
        bad["lanes"].pop()
        mutations.append((bad, True))
        bad = copy.deepcopy(packet)
        bad["lanes"][1] = copy.deepcopy(bad["lanes"][0])
        mutations.append((bad, False))
        bad = copy.deepcopy(packet)
        bad["lanes"][0] = af1.unavailable_lane(
            af1.lane_specs()[0], "no-device", "mutated"
        )
        mutations.append((bad, True))
        bad = copy.deepcopy(packet)
        bad["lanes"][0]["run_groups"][0]["caller_wall_ns"].pop()
        mutations.append((bad, True))
        bad = copy.deepcopy(packet)
        bad["lanes"][0]["stages"]["plan"]["samples_ns"].pop()
        mutations.append((bad, True))
        bad = copy.deepcopy(packet)
        bad["lanes"][0]["correctness"]["pixels_exact"] = False
        mutations.append((bad, True))
        bad = copy.deepcopy(packet)
        bad["lanes"][0]["route_receipt"] = None
        mutations.append((bad, True))
        bad = copy.deepcopy(packet)
        bad["lanes"][0]["stages"]["caller_wall"]["boundary"] = "mutated"
        mutations.append((bad, False))
        bad = copy.deepcopy(packet)
        bad["lanes"][0]["stages"]["submission"]["clock"] = "cuda-event-caller-stream"
        mutations.append((bad, False))
        bad = copy.deepcopy(packet)
        bad["lanes"][0]["stages"]["grid_generation"]["fusion"] = "mutated"
        mutations.append((bad, False))
        bad = copy.deepcopy(packet)
        bad["lanes"][0]["stages"]["caller_wall"]["samples_ns"][0] += 1
        mutations.append((bad, False))
        bad = copy.deepcopy(packet)
        bad["lanes"][0]["run_groups"][0]["submission_ns"][0] += 1
        mutations.append((bad, False))
        bad = copy.deepcopy(packet)
        bad["lanes"][0]["run_groups"][0]["group"] = 2
        bad["lanes"][0]["run_groups"][1]["group"] = 1
        mutations.append((bad, False))
        bad = copy.deepcopy(packet)
        bad["identity"]["environment"]["host"] = "mutated-with-stale-hashes"
        full_hash, _ = af1._environment_hashes(bad["identity"]["environment"])
        bad["identity"]["environment"]["sha256"] = full_hash
        mutations.append((bad, False))
        bad = copy.deepcopy(packet)
        bad["lanes"][0]["route_receipt"]["route"] = 2
        mutations.append((bad, False))
        bad = copy.deepcopy(packet)
        bad["lanes"][0]["resources"]["setup_h2d_bytes_excluded"] += 1
        mutations.append((bad, False))
        bad = copy.deepcopy(packet)
        bad["status"] = "unavailable"
        bad["reason"] = "mutated"
        mutations.append((bad, True))
        for bad, schema_must_reject in mutations:
            with self.subTest():
                semantic_rejected = False
                schema_rejected = False
                try:
                    af1.validate_packet_semantics(bad)
                except ValueError:
                    semantic_rejected = True
                try:
                    jsonschema.validate(bad, load_schema(af1.SCHEMA_NAME))
                except jsonschema.ValidationError:
                    schema_rejected = True
                self.assertTrue(semantic_rejected)
                if schema_must_reject:
                    self.assertTrue(schema_rejected)

    def test_repeat_checker_requires_matched_identity_and_stage_agreement(self):
        first = self.measured_packet()
        second = copy.deepcopy(first)
        receipt = af1.compare_packets(first, second)
        self.assertEqual(receipt["status"], "passed")
        self.assertEqual(receipt["maximum_median_relative_delta"]["caller_wall"], 0)
        af1.validate_agreement_receipt(receipt)
        if JSONSCHEMA_AVAILABLE:
            import jsonschema

            jsonschema.validate(receipt, load_schema(af1.AGREEMENT_SCHEMA_NAME))

        missing = copy.deepcopy(receipt)
        missing.pop("status")
        with self.assertRaises(ValueError):
            af1.validate_agreement_receipt(missing)
        extra = copy.deepcopy(receipt)
        extra["unexpected"] = True
        with self.assertRaises(ValueError):
            af1.validate_agreement_receipt(extra)
        incoherent = copy.deepcopy(receipt)
        incoherent["maximum_median_relative_delta"]["caller_wall"] = 0.01
        with self.assertRaisesRegex(ValueError, "maximums"):
            af1.validate_agreement_receipt(incoherent)
        stale_schema = copy.deepcopy(receipt)
        stale_schema["identity"]["agreement_schema_sha256"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "schema digest"):
            af1.validate_agreement_receipt(stale_schema)

        bad = copy.deepcopy(second)
        bad["identity"]["benchmark_executable"]["sha256"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "benchmark_executable.sha256"):
            af1.compare_packets(first, bad)

        bad = copy.deepcopy(second)
        bad["identity"]["environment"]["host"] = "different-stable-host"
        full_hash, stable_hash = af1._environment_hashes(bad["identity"]["environment"])
        bad["identity"]["environment"]["sha256"] = full_hash
        bad["identity"]["environment"]["comparison_sha256"] = stable_hash
        with self.assertRaisesRegex(ValueError, "stable environment identity"):
            af1.compare_packets(first, bad)

        bad = copy.deepcopy(second)
        lane = bad["lanes"][0]
        for group in lane["run_groups"]:
            group["caller_wall_ns"] = [value * 2 for value in group["caller_wall_ns"]]
        samples = [
            value for group in lane["run_groups"] for value in group["caller_wall_ns"]
        ]
        lane["stages"]["caller_wall"]["samples_ns"] = samples
        lane["stages"]["caller_wall"]["summary_ns"] = af1.timing_summary(samples)
        with self.assertRaisesRegex(ValueError, "stage-median disagreement"):
            af1.compare_packets(first, bad)


if __name__ == "__main__":
    unittest.main()
